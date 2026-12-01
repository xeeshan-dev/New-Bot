"""Consolidated discrepancy reporter.

Compares video trade matching results, backtest outputs, and paper-trading
outputs to surface differences in execution, unsupported rules, evidence
quality, and safety invariants.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime

from trader_replication.schemas.backtest import BacktestReport
from trader_replication.schemas.matching import (
    Discrepancy,
    DiscrepancyReport,
    MatchingReport,
    PaperTradingReport,
)


def _det_id(prefix: str, seed: str) -> str:
    return f"{prefix}_" + hashlib.sha1(
        seed.encode("utf-8")
    ).hexdigest()[:12]


class DiscrepancyReporter:
    """Generate a consolidated discrepancy report."""

    def generate(
        self,
        *,
        matching_report: MatchingReport | None = None,
        paper_report: PaperTradingReport | None = None,
        backtest_report: BacktestReport | None = None,
        strategy_version: str = "unknown",
    ) -> DiscrepancyReport:
        """Build a discrepancy report from available inputs."""
        items: list[Discrepancy] = []
        seq = 0

        def _add(
            category: str,
            severity: str,
            description: str,
            *,
            expected: str = "",
            actual: str = "",
            evidence_refs: list[str] | None = None,
            recommendation: str = "",
        ) -> None:
            nonlocal seq
            seq += 1
            items.append(Discrepancy(
                discrepancy_id=_det_id(
                    "disc", f"{seq}:{description[:40]}",
                ),
                category=category,  # type: ignore[arg-type]
                severity=severity,  # type: ignore[arg-type]
                description=description,
                expected=expected,
                actual=actual,
                evidence_refs=evidence_refs or [],
                recommendation=recommendation,
            ))

        # --- Video vs Strategy ---
        if matching_report is not None:
            if matching_report.missed_count > 0:
                _add(
                    "video_vs_strategy",
                    "warning",
                    (
                        f"{matching_report.missed_count} verified "
                        "trade event(s) had no matching strategy "
                        "signal."
                    ),
                    recommendation=(
                        "Review strategy rules and "
                        "matching tolerances."
                    ),
                )
            if matching_report.extra_count > 0:
                _add(
                    "video_vs_strategy",
                    "info",
                    (
                        f"{matching_report.extra_count} strategy "
                        "signal(s) had no matching video trade."
                    ),
                    recommendation=(
                        "Extra signals may indicate strategy "
                        "rules not visible in source video."
                    ),
                )
            if matching_report.unmatchable_count > 0:
                _add(
                    "video_vs_strategy",
                    "info",
                    (
                        f"{matching_report.unmatchable_count} "
                        "reference event(s) are unmatchable "
                        "(hypothetical, unreviewed, etc)."
                    ),
                )
            for mr in matching_report.match_results:
                if (
                    mr.classification == "matched"
                    and mr.detail is not None
                    and mr.detail.direction_agrees is False
                ):
                    _add(
                        "video_vs_strategy",
                        "error",
                        (
                            f"Direction disagreement on "
                            f"event {mr.event_id}."
                        ),
                        evidence_refs=[mr.event_id],
                    )
                if (
                    mr.classification == "matched"
                    and mr.detail is not None
                    and mr.detail.exit_comparison_status == "unavailable"
                ):
                    _add(
                        "video_vs_strategy",
                        "info",
                        (
                            f"Exit comparison unavailable for matched event "
                            f"{mr.event_id}: {mr.detail.exit_unavailable_reason}"
                        ),
                        evidence_refs=[mr.event_id],
                    )

        # --- Backtest vs Paper ---
        if (
            backtest_report is not None
            and paper_report is not None
        ):
            bt_cfg = backtest_report.backtest_config
            pt_cfg = paper_report.config
            non_equiv: list[str] = []
            if bt_cfg.sizing != pt_cfg.sizing:
                non_equiv.append("sizing")
            if bt_cfg.market_type != pt_cfg.market_type:
                non_equiv.append("market_type")
            if bt_cfg.costs.fee_bps != pt_cfg.fee_bps:
                non_equiv.append("fee_bps")
            if bt_cfg.costs.slippage_bps != pt_cfg.slippage_bps:
                non_equiv.append("slippage_bps")
            if bt_cfg.costs.spread_bps != pt_cfg.spread_bps:
                non_equiv.append("spread_bps")
            if bt_cfg.initial_capital != pt_cfg.initial_capital:
                non_equiv.append("initial_capital")
            if bt_cfg.partial_exit_fraction != pt_cfg.partial_exit_fraction:
                non_equiv.append("partial_exit_fraction")
            if bt_cfg.execution_timing != "next_candle_open":
                non_equiv.append(f"execution_timing={bt_cfg.execution_timing}")
            if non_equiv:
                _add(
                    "backtest_vs_paper",
                    "warning",
                    (
                        "Backtest and paper-trading configurations are "
                        f"non-equivalent ({', '.join(non_equiv)})."
                    ),
                    recommendation=(
                        "Align PositionSizingConfig, market_type, costs, and "
                        "execution_timing before comparing results."
                    ),
                )
            bt_trades = backtest_report.metrics.num_trades
            pt_trades = (
                paper_report.num_closed_trades
                + paper_report.num_open_trades
            )
            if bt_trades != pt_trades:
                _add(
                    "backtest_vs_paper",
                    "warning",
                    (
                        f"Trade count differs: backtest="
                        f"{bt_trades}, paper={pt_trades}."
                    ),
                    expected=str(bt_trades),
                    actual=str(pt_trades),
                    recommendation=(
                        "Differences may arise from "
                        "duplicate signal handling, "
                        "position rejection, or "
                        "execution differences."
                    ),
                )
            bt_ret = backtest_report.metrics.net_return_pct
            pt_ret = paper_report.total_return_pct
            if abs(bt_ret - pt_ret) > 1.0:
                _add(
                    "backtest_vs_paper",
                    "warning",
                    (
                        f"Return divergence: backtest="
                        f"{bt_ret:.2f}%, paper="
                        f"{pt_ret:.2f}%."
                    ),
                    expected=f"{bt_ret:.2f}%",
                    actual=f"{pt_ret:.2f}%",
                )

        # --- Execution mismatches ---
        if paper_report is not None:
            if paper_report.total_orders_rejected > 0:
                _add(
                    "execution_mismatch",
                    "warning",
                    (
                        f"{paper_report.total_orders_rejected} "
                        "simulated order(s) were rejected."
                    ),
                )
            if paper_report.duplicate_signals_skipped > 0:
                _add(
                    "execution_mismatch",
                    "info",
                    (
                        f"{paper_report.duplicate_signals_skipped}"
                        " duplicate signal(s) skipped."
                    ),
                )
            for disc in paper_report.operational_discrepancies:
                _add(
                    "execution_mismatch",
                    "info",
                    disc,
                )

        # --- Unsupported rules ---
        if backtest_report is not None:
            for ur in backtest_report.unsupported_rules:
                _add(
                    "unsupported_rule",
                    "warning",
                    (
                        f"Rule {ur.rule_id} v{ur.rule_version} "
                        f"is unsupported: {ur.reason}"
                    ),
                    evidence_refs=[ur.rule_id],
                )
            for up in backtest_report.unresolved_parameters:
                _add(
                    "unsupported_rule",
                    "warning",
                    f"Unresolved parameter: {up}",
                )
            for w in backtest_report.warnings:
                _add(
                    "data_quality",
                    "info",
                    w,
                )

        # --- Safety invariants ---
        if (
            backtest_report is not None
            and backtest_report.backtest_config.live_trading_enabled
        ):
            _add(
                "safety_invariant",
                "error",
                "Backtest config has live_trading_enabled=True!",
            )
        if (
            paper_report is not None
            and paper_report.config.live_trading_enabled
        ):
            _add(
                "safety_invariant",
                "error",
                (
                    "Paper trading config has "
                    "live_trading_enabled=True!"
                ),
            )

        infos = sum(
            1 for d in items if d.severity == "info"
        )
        warns = sum(
            1 for d in items if d.severity == "warning"
        )
        errors = sum(
            1 for d in items if d.severity == "error"
        )

        summary_parts = []
        if errors:
            summary_parts.append(f"{errors} error(s)")
        if warns:
            summary_parts.append(f"{warns} warning(s)")
        if infos:
            summary_parts.append(f"{infos} info(s)")
        summary = (
            ", ".join(summary_parts) if summary_parts
            else "No discrepancies found."
        )

        report_id = _det_id(
            "drpt",
            (
                f"{strategy_version}:"
                f"{len(items)}:"
                f"{datetime.now(tz=UTC).isoformat()}"
            ),
        )

        return DiscrepancyReport(
            report_id=report_id,
            matching_report_id=(
                matching_report.report_id
                if matching_report else None
            ),
            paper_trading_session_id=(
                paper_report.session_id
                if paper_report else None
            ),
            backtest_run_id=(
                backtest_report.run_id
                if backtest_report else None
            ),
            strategy_version=strategy_version,
            discrepancies=items,
            total_info=infos,
            total_warnings=warns,
            total_errors=errors,
            summary=summary,
        )
