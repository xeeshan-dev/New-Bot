"""Reproducible video trade matching service.

Matches human-verified trade events against deterministic strategy signals
using pre-declared, versioned tolerances. Each reference trade is classified
as matched, missed, or unmatchable. Unmatched signals are classified as extra.
One-to-one matching: no duplicates allowed.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime

from trader_replication.schemas.events import TradeEvent
from trader_replication.schemas.matching import (
    ExtraSignalResult,
    MatchDetail,
    MatchingConfig,
    MatchingReport,
    TradeMatchResult,
)
from trader_replication.schemas.strategy import StrategySignal


class TradeMatchingError(RuntimeError):
    """Raised when matching inputs or invariants are violated."""


def _det_id(prefix: str, seed: str) -> str:
    return f"{prefix}_" + hashlib.sha1(
        seed.encode("utf-8")
    ).hexdigest()[:12]


def _event_timestamp_as_dt(
    event: TradeEvent,
) -> datetime:
    """Convert event timestamp_seconds to a UTC datetime."""
    return datetime.fromtimestamp(
        event.timestamp_seconds, tz=UTC,
    )


def _pct_error(
    expected: float | None, actual: float | None,
) -> float | None:
    if expected is None or actual is None:
        return None
    if expected == 0.0:
        return None
    return abs(expected - actual) / expected * 100.0


class TradeMatchingService:
    """One-to-one matching between verified trade events and signals."""

    @staticmethod
    def _is_unmatchable(
        event: TradeEvent,
        *,
        direction_must_agree: bool = True,
        require_price_for_match: bool = False,
    ) -> tuple[bool, str]:
        """Return (True, reason) if the event lacks sufficient info."""
        if event.review_status not in {"accepted", "corrected"}:
            return True, (
                f"Event review_status='{event.review_status}' "
                "is not accepted or corrected."
            )
        if event.context_kind in {
            "hypothetical_example",
            "chart_replay",
            "backtest_discussion",
        }:
            return True, (
                f"Event context_kind='{event.context_kind}' "
                "is not a live or uncertain trade."
            )
        if event.event_type in {
            "watching", "post_trade_review", "uncertain",
        }:
            return True, (
                f"Event type '{event.event_type}' cannot be "
                "meaningfully matched to a signal."
            )
        if direction_must_agree and event.side == "unknown":
            return True, (
                "Event side is 'unknown' and direction_must_agree=True; "
                "cannot force a directional match."
            )
        if require_price_for_match and event.price is None:
            return True, (
                "Event price is missing and require_price_for_match=True."
            )
        return False, ""

    @staticmethod
    def _is_matchable_signal(sig: StrategySignal) -> bool:
        return sig.action in {
            "enter_long", "enter_short", "exit",
        }

    @staticmethod
    def _directions_agree(
        event: TradeEvent, signal: StrategySignal,
    ) -> bool | None:
        if event.side == "unknown":
            return None
        if signal.action == "enter_long":
            return event.side == "long"
        if signal.action == "enter_short":
            return event.side == "short"
        return None

    def match(
        self,
        *,
        reference_events: list[TradeEvent],
        strategy_signals: list[StrategySignal],
        config: MatchingConfig,
    ) -> MatchingReport:
        """Run deterministic, input-order-independent one-to-one matching.

        Matching objective and tie-breaking:
        1. Only accepted/corrected non-hypothetical events are eligible.
        2. All valid (event, signal) pairs within timestamp, price, and
           direction tolerances are scored by (time_err, price_err_or_0,
           event_ts, event_id, signal_ts, signal_id).
        3. Pairs are assigned greedily in ascending score order so each event
           and each signal is matched at most once, independent of input order.
        """
        tol = config.tolerances
        results: list[TradeMatchResult] = []
        extra_signals: list[ExtraSignalResult] = []
        warnings: list[str] = []

        sorted_events = sorted(
            reference_events,
            key=lambda e: (e.timestamp_seconds, e.event_id),
        )
        matchable_signals = sorted(
            (s for s in strategy_signals if self._is_matchable_signal(s)),
            key=lambda s: (s.timestamp, s.signal_id),
        )

        all_rule_versions: dict[str, str] = {}
        for sig in sorted(strategy_signals, key=lambda s: s.signal_id):
            all_rule_versions.update(sig.rule_versions)

        eligible_events: list[TradeEvent] = []
        for event in sorted_events:
            is_unm, reason = self._is_unmatchable(
                event,
                direction_must_agree=tol.direction_must_agree,
                require_price_for_match=tol.require_price_for_match,
            )
            if is_unm:
                results.append(
                    TradeMatchResult(
                        event_id=event.event_id,
                        signal_id=None,
                        classification="unmatchable",
                        reason=reason,
                        event_video_id=event.video_id,
                        event_timestamp_seconds=(
                            event.timestamp_seconds
                        ),
                        evidence_ids=list(event.evidence_ids),
                    )
                )
            else:
                eligible_events.append(event)

        # Score all valid (event, signal) pairs within tolerances
        candidates: list[
            tuple[float, float, float, str, datetime, str, TradeEvent, StrategySignal]
        ] = []
        for event in eligible_events:
            event_dt = _event_timestamp_as_dt(event)
            for sig in matchable_signals:
                time_err = abs((sig.timestamp - event_dt).total_seconds())
                if time_err > tol.timestamp_tolerance_seconds:
                    continue

                if tol.direction_must_agree:
                    dir_ok = self._directions_agree(event, sig)
                    if dir_ok is False:
                        continue

                if tol.require_price_for_match and sig.price is None:
                    continue

                price_err = _pct_error(event.price, sig.price)
                if (
                    price_err is not None
                    and price_err > tol.price_tolerance_pct
                ):
                    continue

                candidates.append(
                    (
                        time_err,
                        price_err if price_err is not None else 0.0,
                        event.timestamp_seconds,
                        event.event_id,
                        sig.timestamp,
                        sig.signal_id,
                        event,
                        sig,
                    )
                )

        candidates.sort(key=lambda item: item[:6])

        matched_by_event: dict[str, StrategySignal] = {}
        used_signal_ids: set[str] = set()
        for _, _, _, eid, _, sid, _ev, sig in candidates:
            if eid in matched_by_event or sid in used_signal_ids:
                continue
            matched_by_event[eid] = sig
            used_signal_ids.add(sid)

        for event in eligible_events:
            matched_sig = matched_by_event.get(event.event_id)
            if matched_sig is not None:
                detail = self._compute_detail(event, matched_sig)
                results.append(
                    TradeMatchResult(
                        event_id=event.event_id,
                        signal_id=matched_sig.signal_id,
                        classification="matched",
                        detail=detail,
                        reason="Within declared tolerances.",
                        event_video_id=event.video_id,
                        event_timestamp_seconds=(
                            event.timestamp_seconds
                        ),
                        signal_timestamp_iso=(
                            matched_sig.timestamp.isoformat()
                        ),
                        evidence_ids=list(event.evidence_ids),
                        rule_versions=dict(matched_sig.rule_versions),
                    )
                )
            else:
                results.append(
                    TradeMatchResult(
                        event_id=event.event_id,
                        signal_id=None,
                        classification="missed",
                        reason=(
                            "No strategy signal matched within "
                            "declared tolerances."
                        ),
                        event_video_id=event.video_id,
                        event_timestamp_seconds=(
                            event.timestamp_seconds
                        ),
                        evidence_ids=list(event.evidence_ids),
                    )
                )

        results.sort(
            key=lambda r: (
                r.event_timestamp_seconds or 0.0,
                r.event_id,
            )
        )

        for sig in matchable_signals:
            if sig.signal_id not in used_signal_ids:
                extra_signals.append(
                    ExtraSignalResult(
                        signal_id=sig.signal_id,
                        signal_timestamp=sig.timestamp,
                        action=sig.action,
                    )
                )

        matched = sum(
            1 for r in results
            if r.classification == "matched"
        )
        missed = sum(
            1 for r in results
            if r.classification == "missed"
        )
        unmatchable = sum(
            1 for r in results
            if r.classification == "unmatchable"
        )

        report_id = _det_id(
            "mrpt",
            (
                f"{config.matching_id}:"
                f"{len(reference_events)}:"
                f"{len(strategy_signals)}"
            ),
        )

        return MatchingReport(
            report_id=report_id,
            matching_config=config,
            strategy_version=config.strategy_version,
            rule_versions=all_rule_versions,
            total_reference_events=len(reference_events),
            total_strategy_signals=len(strategy_signals),
            matched_count=matched,
            missed_count=missed,
            extra_count=len(extra_signals),
            unmatchable_count=unmatchable,
            match_results=results,
            extra_signals=extra_signals,
            warnings=warnings,
        )

    @staticmethod
    def _compute_detail(
        event: TradeEvent, signal: StrategySignal,
    ) -> MatchDetail:
        event_dt = _event_timestamp_as_dt(event)
        ts_err = (
            signal.timestamp - event_dt
        ).total_seconds()
        price_err = _pct_error(event.price, signal.price)
        dir_agrees = TradeMatchingService._directions_agree(
            event, signal,
        )
        sl_agrees: bool | None = None
        if (
            event.stop_loss is not None
            and signal.stop_loss_price is not None
        ):
            sl_err = _pct_error(
                event.stop_loss, signal.stop_loss_price,
            )
            sl_agrees = (
                sl_err is not None and sl_err < 2.0
            )
        tp_agrees: bool | None = None
        if (
            event.take_profit is not None
            and signal.take_profit_price is not None
        ):
            tp_err = _pct_error(
                event.take_profit, signal.take_profit_price,
            )
            tp_agrees = (
                tp_err is not None and tp_err < 2.0
            )

        return MatchDetail(
            entry_timestamp_error_seconds=ts_err,
            entry_price_error_pct=price_err,
            direction_agrees=dir_agrees,
            stop_loss_agrees=sl_agrees,
            take_profit_agrees=tp_agrees,
        )
