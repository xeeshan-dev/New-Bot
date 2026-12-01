"""Reproducible video trade matching service.

Matches human-verified trade events against deterministic strategy signals
using an explicit video-to-market time anchor and pre-declared, versioned
tolerances. Uses exact maximum-cardinality, minimum-cost bipartite matching
so assignments are globally optimal and independent of input ordering.
"""

from __future__ import annotations

import hashlib
import json
from collections import deque
from datetime import UTC, datetime, timedelta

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
    return f"{prefix}_" + hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16]


def _event_timestamp_as_dt(
    event: TradeEvent,
    anchor: datetime,
) -> datetime:
    """Convert video-relative timestamp_seconds to UTC market datetime via anchor."""
    anchor_utc = anchor.astimezone(UTC) if anchor.tzinfo else anchor.replace(tzinfo=UTC)
    return anchor_utc + timedelta(seconds=event.timestamp_seconds)


def _pct_error(expected: float | None, actual: float | None) -> float | None:
    if expected is None or actual is None or expected == 0.0:
        return None
    return abs(expected - actual) / expected * 100.0


def _solve_max_card_min_cost_matching(
    num_left: int,
    num_right: int,
    edges: list[tuple[int, int, float]],
) -> dict[int, int]:
    """Exact maximum-cardinality, minimum-cost bipartite matching via SPFA min-cost max-flow."""
    if num_left == 0 or num_right == 0 or not edges:
        return {}

    source = 0
    left_offset = 1
    right_offset = 1 + num_left
    sink = 1 + num_left + num_right
    n_nodes = sink + 1

    # [to, rev_idx, cap, cost]
    graph: list[list[list[float | int]]] = [[] for _ in range(n_nodes)]

    def _add_edge(u: int, v: int, cap: int, cost: float) -> int:
        fwd_idx = len(graph[u])
        rev_idx = len(graph[v])
        graph[u].append([v, rev_idx, cap, cost])
        graph[v].append([u, fwd_idx, 0, -cost])
        return fwd_idx

    for i in range(num_left):
        _add_edge(source, left_offset + i, 1, 0.0)
    for j in range(num_right):
        _add_edge(right_offset + j, sink, 1, 0.0)

    edge_records: list[tuple[int, int, int, int]] = []
    for i, j, cost in edges:
        idx = _add_edge(left_offset + i, right_offset + j, 1, cost)
        edge_records.append((i, j, left_offset + i, idx))

    inf = float("inf")
    while True:
        dist = [inf] * n_nodes
        parent_node = [-1] * n_nodes
        parent_edge = [-1] * n_nodes
        in_queue = [False] * n_nodes

        dist[source] = 0.0
        q: deque[int] = deque([source])
        in_queue[source] = True

        while q:
            u = q.popleft()
            in_queue[u] = False
            for e_idx, e in enumerate(graph[u]):
                v = int(e[0])
                cap = int(e[2])
                cost = float(e[3])
                if cap > 0 and dist[u] + cost + 1e-12 < dist[v]:
                    dist[v] = dist[u] + cost
                    parent_node[v] = u
                    parent_edge[v] = e_idx
                    if not in_queue[v]:
                        q.append(v)
                        in_queue[v] = True

        if dist[sink] == inf:
            break

        # Augment 1 unit of flow along shortest path
        v = sink
        while v != source:
            u = parent_node[v]
            e_idx = parent_edge[v]
            rev_idx = int(graph[u][e_idx][1])
            graph[u][e_idx][2] = int(graph[u][e_idx][2]) - 1
            graph[v][rev_idx][2] = int(graph[v][rev_idx][2]) + 1
            v = u

    assignment: dict[int, int] = {}
    for i, j, u, e_idx in edge_records:
        if int(graph[u][e_idx][2]) == 0:
            assignment[i] = j
    return assignment


class TradeMatchingService:
    """One-to-one matching between verified trade events and entry signals."""

    @staticmethod
    def _is_unmatchable(
        event: TradeEvent,
        *,
        config: MatchingConfig,
    ) -> tuple[bool, str]:
        """Return (True, reason) if the event is ineligible or lacks sufficient info."""
        tol = config.tolerances
        if config.video_start_market_timestamp is None:
            return True, (
                "No video_start_market_timestamp anchor configured; "
                "cannot convert video-relative timestamps to market time."
            )
        if event.review_status not in {"accepted", "corrected"}:
            return True, (
                f"Event review_status='{event.review_status}' "
                "is not accepted or corrected."
            )
        if event.event_type not in set(config.eligible_event_types):
            return True, (
                f"Event type '{event.event_type}' is not in "
                f"eligible_event_types={config.eligible_event_types}."
            )
        if event.context_kind != "live_trade":
            return True, (
                f"Event context_kind='{event.context_kind}' "
                "is not 'live_trade'."
            )
        if event.is_live_trade != "yes":
            return True, (
                f"Event is_live_trade='{event.is_live_trade}' "
                "is not 'yes'."
            )
        if event.asset == "unknown" or not event.asset.strip():
            return True, "Event asset is 'unknown'; cannot match across instruments."
        if config.target_asset is not None and event.asset != config.target_asset:
            return True, (
                f"Event asset '{event.asset}' does not match "
                f"target_asset '{config.target_asset}'."
            )
        if tol.direction_must_agree and event.side == "unknown":
            return True, (
                "Event side is 'unknown' and direction_must_agree=True; "
                "cannot force a directional match."
            )
        if tol.require_price_for_match and event.price is None:
            return True, (
                "Event price is missing and require_price_for_match=True."
            )
        return False, ""

    @staticmethod
    def _is_matchable_entry_signal(
        sig: StrategySignal,
        *,
        target_asset: str | None = None,
    ) -> bool:
        if sig.action not in {"enter_long", "enter_short"}:
            return False
        return not (target_asset is not None and sig.asset != target_asset)

    @staticmethod
    def _directions_agree(event: TradeEvent, signal: StrategySignal) -> bool | None:
        if event.side == "unknown":
            return None
        if signal.action == "enter_long":
            return event.side == "long"
        if signal.action == "enter_short":
            return event.side == "short"
        return False

    def match(
        self,
        *,
        reference_events: list[TradeEvent],
        strategy_signals: list[StrategySignal],
        config: MatchingConfig,
    ) -> MatchingReport:
        """Run deterministic, maximum-cardinality min-cost one-to-one matching."""
        tol = config.tolerances
        results: list[TradeMatchResult] = []
        extra_signals: list[ExtraSignalResult] = []
        warnings: list[str] = []

        if config.video_start_market_timestamp is None:
            warnings.append(
                "No video_start_market_timestamp anchor configured: "
                "all reference events classified as unmatchable."
            )

        sorted_events = sorted(
            reference_events,
            key=lambda e: (e.timestamp_seconds, e.event_id),
        )
        matchable_signals = sorted(
            (
                s
                for s in strategy_signals
                if self._is_matchable_entry_signal(s, target_asset=config.target_asset)
            ),
            key=lambda s: (s.timestamp, s.signal_id),
        )

        all_rule_versions: dict[str, str] = {}
        for sig in sorted(strategy_signals, key=lambda s: s.signal_id):
            all_rule_versions.update(sig.rule_versions)

        eligible_events: list[TradeEvent] = []
        for event in sorted_events:
            is_unm, reason = self._is_unmatchable(event, config=config)
            if is_unm:
                results.append(
                    TradeMatchResult(
                        event_id=event.event_id,
                        signal_id=None,
                        classification="unmatchable",
                        reason=reason,
                        event_video_id=event.video_id,
                        event_timestamp_seconds=event.timestamp_seconds,
                        evidence_ids=list(event.evidence_ids),
                    )
                )
            else:
                eligible_events.append(event)

        edges: list[tuple[int, int, float]] = []
        anchor = config.video_start_market_timestamp
        if anchor is not None:
            for i, event in enumerate(eligible_events):
                event_dt = _event_timestamp_as_dt(event, anchor)
                for j, sig in enumerate(matchable_signals):
                    if sig.asset != event.asset:
                        continue

                    time_err = abs((sig.timestamp - event_dt).total_seconds())
                    if time_err > tol.timestamp_tolerance_seconds:
                        continue

                    if tol.direction_must_agree:
                        dir_ok = self._directions_agree(event, sig)
                        if dir_ok is not True:
                            continue

                    if tol.require_price_for_match and sig.price is None:
                        continue

                    price_err = _pct_error(event.price, sig.price)
                    if price_err is not None and price_err > tol.price_tolerance_pct:
                        continue

                    # Cost: primary time_err, secondary price_err, deterministic tie-breaker
                    cost = (
                        time_err
                        + (price_err if price_err is not None else 0.0) * 1e-3
                        + (i * 1e-9)
                        + (j * 1e-12)
                    )
                    edges.append((i, j, cost))

        assignment = _solve_max_card_min_cost_matching(
            len(eligible_events),
            len(matchable_signals),
            edges,
        )

        used_signal_indices = set(assignment.values())
        for i, event in enumerate(eligible_events):
            if i in assignment and anchor is not None:
                matched_sig = matchable_signals[assignment[i]]
                detail = self._compute_detail(event, matched_sig, anchor)
                results.append(
                    TradeMatchResult(
                        event_id=event.event_id,
                        signal_id=matched_sig.signal_id,
                        classification="matched",
                        detail=detail,
                        reason="Within declared tolerances.",
                        event_video_id=event.video_id,
                        event_timestamp_seconds=event.timestamp_seconds,
                        signal_timestamp_iso=matched_sig.timestamp.isoformat(),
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
                        reason="No strategy signal matched within declared tolerances.",
                        event_video_id=event.video_id,
                        event_timestamp_seconds=event.timestamp_seconds,
                        evidence_ids=list(event.evidence_ids),
                    )
                )

        results.sort(key=lambda r: (r.event_timestamp_seconds or 0.0, r.event_id))

        for j, sig in enumerate(matchable_signals):
            if j not in used_signal_indices:
                extra_signals.append(
                    ExtraSignalResult(
                        signal_id=sig.signal_id,
                        signal_timestamp=sig.timestamp,
                        action=sig.action,
                    )
                )

        matched = sum(1 for r in results if r.classification == "matched")
        missed = sum(1 for r in results if r.classification == "missed")
        unmatchable = sum(1 for r in results if r.classification == "unmatchable")

        sorted_sigs_for_hash = sorted(
            strategy_signals,
            key=lambda s: (s.timestamp, s.signal_id),
        )
        fingerprint_payload = {
            "config": config.model_dump(mode="json"),
            "anchor": anchor.isoformat() if anchor is not None else None,
            "events": [
                {
                    "event_id": e.event_id,
                    "video_id": e.video_id,
                    "timestamp_seconds": e.timestamp_seconds,
                    "event_type": e.event_type,
                    "asset": e.asset,
                    "side": e.side,
                    "price": e.price,
                    "stop_loss": e.stop_loss,
                    "take_profit": e.take_profit,
                    "context_kind": e.context_kind,
                    "is_live_trade": e.is_live_trade,
                    "review_status": e.review_status,
                    "evidence_ids": sorted(e.evidence_ids),
                }
                for e in sorted_events
            ],
            "signals": [
                {
                    "signal_id": s.signal_id,
                    "timestamp": s.timestamp.isoformat(),
                    "asset": s.asset,
                    "timeframe": s.timeframe,
                    "action": s.action,
                    "signal_timing": s.signal_timing,
                    "price": s.price,
                    "stop_loss_price": s.stop_loss_price,
                    "take_profit_price": s.take_profit_price,
                    "rule_versions": s.rule_versions,
                }
                for s in sorted_sigs_for_hash
            ],
        }
        canonical = json.dumps(
            fingerprint_payload, sort_keys=True, separators=(",", ":")
        )
        report_id = _det_id("mrpt", canonical)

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
        event: TradeEvent,
        signal: StrategySignal,
        anchor: datetime,
    ) -> MatchDetail:
        event_dt = _event_timestamp_as_dt(event, anchor)
        ts_err = (signal.timestamp - event_dt).total_seconds()
        price_err = _pct_error(event.price, signal.price)
        dir_agrees = TradeMatchingService._directions_agree(event, signal)
        sl_agrees: bool | None = None
        if event.stop_loss is not None and signal.stop_loss_price is not None:
            sl_err = _pct_error(event.stop_loss, signal.stop_loss_price)
            sl_agrees = sl_err is not None and sl_err < 2.0
        tp_agrees: bool | None = None
        if event.take_profit is not None and signal.take_profit_price is not None:
            tp_err = _pct_error(event.take_profit, signal.take_profit_price)
            tp_agrees = tp_err is not None and tp_err < 2.0

        return MatchDetail(
            entry_timestamp_error_seconds=ts_err,
            entry_price_error_pct=price_err,
            direction_agrees=dir_agrees,
            exit_comparison_status="unavailable",
            stop_loss_agrees=sl_agrees,
            take_profit_agrees=tp_agrees,
        )
