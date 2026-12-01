"""Typed schemas for Milestone 8: Video Trade Matching and Paper Trading.

Design principles:
- Match verified video trade events against strategy signals reproducibly.
- Classify reference trades as matched, missed, or unmatchable; unmatched
  signals as extra.
- Do not force a match when evidence is ambiguous or incomplete.
- Paper trading simulates execution without exchange connections.
- Live trading is strictly forbidden.
- Do not claim profitability from matching or paper-trading results.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from trader_replication.schemas.backtest import PositionSizingConfig
from trader_replication.schemas.strategy import StrategySignal


def _utc_now() -> datetime:
    return datetime.now(tz=UTC)


# ---------------------------------------------------------------------------
# Matching tolerances and configuration
# ---------------------------------------------------------------------------

MatchClassification = Literal["matched", "missed", "extra", "unmatchable"]


class MatchingTolerances(BaseModel):
    """Pre-declared, versioned matching tolerances (not tuned post-hoc)."""

    timestamp_tolerance_seconds: float = Field(
        default=300.0, ge=0.0,
        description="Maximum seconds between event and signal timestamps.",
    )
    price_tolerance_pct: float = Field(
        default=1.0, ge=0.0, le=100.0,
        description="Maximum % deviation between event and signal prices.",
    )
    direction_must_agree: bool = True
    require_price_for_match: bool = False


class MatchingConfig(BaseModel):
    """Validated configuration for one matching run."""

    matching_id: str
    strategy_version: str
    video_start_market_timestamp: datetime | None = Field(
        default=None,
        description=(
            "Explicit market UTC timestamp corresponding to video t=0.0s. "
            "Required to convert video-relative timestamps to market time."
        ),
    )
    target_asset: str | None = Field(
        default=None,
        description="Optional expected asset/symbol for matching.",
    )
    eligible_event_types: list[str] = Field(
        default_factory=lambda: ["entry_executed"],
        description="Event types eligible for entry signal matching.",
    )
    tolerances: MatchingTolerances = Field(
        default_factory=MatchingTolerances,
    )
    live_trading_enabled: bool = False

    @field_validator("live_trading_enabled")
    @classmethod
    def _forbid_live(cls, value: bool) -> bool:
        if value:
            raise ValueError(
                "Live trading is strictly forbidden."
            )
        return value


# ---------------------------------------------------------------------------
# Match results
# ---------------------------------------------------------------------------


class MatchDetail(BaseModel):
    """Quantitative agreement detail for one matched pair."""

    entry_timestamp_error_seconds: float | None = None
    entry_price_error_pct: float | None = None
    direction_agrees: bool | None = None
    exit_comparison_status: Literal["available", "unavailable"] = "unavailable"
    exit_unavailable_reason: str = (
        "Exit timing/price comparison unavailable; only entry alignment evaluated."
    )
    exit_timestamp_error_seconds: float | None = None
    exit_price_error_pct: float | None = None
    stop_loss_agrees: bool | None = None
    take_profit_agrees: bool | None = None


class TradeMatchResult(BaseModel):
    """Classification of a single reference trade event."""

    event_id: str
    signal_id: str | None = None
    classification: MatchClassification
    detail: MatchDetail | None = None
    reason: str = ""
    event_video_id: str | None = None
    event_timestamp_seconds: float | None = None
    signal_timestamp_iso: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    rule_versions: dict[str, str] = Field(default_factory=dict)


class ExtraSignalResult(BaseModel):
    """An unmatched strategy signal classified as 'extra'."""

    signal_id: str
    signal_timestamp: datetime
    action: str
    reason: str = "No matching reference trade event."


class MatchingReport(BaseModel):
    """Complete reproducible matching run output."""

    report_id: str
    matching_config: MatchingConfig
    strategy_version: str
    rule_versions: dict[str, str] = Field(default_factory=dict)
    total_reference_events: int = Field(ge=0)
    total_strategy_signals: int = Field(ge=0)
    matched_count: int = Field(ge=0)
    missed_count: int = Field(ge=0)
    extra_count: int = Field(ge=0)
    unmatchable_count: int = Field(ge=0)
    match_results: list[TradeMatchResult] = Field(
        default_factory=list,
    )
    extra_signals: list[ExtraSignalResult] = Field(
        default_factory=list,
    )
    warnings: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=_utc_now)


# ---------------------------------------------------------------------------
# Paper trading schemas
# ---------------------------------------------------------------------------

PaperOrderStatus = Literal[
    "pending", "filled", "rejected", "cancelled",
]
PaperEventKind = Literal[
    "signal_received",
    "order_submitted",
    "order_filled",
    "order_rejected",
    "position_opened",
    "position_closed",
    "sl_triggered",
    "tp_triggered",
    "partial_exit",
    "funding_charged",
    "data_gap",
]


class PaperTradingConfig(BaseModel):
    """Validated configuration for one paper-trading session."""

    session_id: str
    initial_capital: float = Field(default=10000.0, gt=0.0)
    fee_bps: float = Field(default=10.0, ge=0.0, le=1000.0)
    slippage_bps: float = Field(default=5.0, ge=0.0, le=1000.0)
    spread_bps: float = Field(default=0.0, ge=0.0, le=1000.0)
    funding_rate_bps: float = Field(
        default=0.0, ge=-500.0, le=500.0,
    )
    funding_interval_hours: float = Field(default=8.0, gt=0.0)
    market_type: Literal[
        "spot", "perpetual_futures", "unknown"
    ] = "unknown"
    sizing: PositionSizingConfig = Field(
        default_factory=PositionSizingConfig,
    )
    partial_exit_fraction: float | None = Field(default=None, gt=0.0, lt=1.0)
    allow_duplicate_signals: bool = False
    live_trading_enabled: bool = False
    strategy_version: str = "unknown"

    @field_validator("live_trading_enabled")
    @classmethod
    def _forbid_live(cls, value: bool) -> bool:
        if value:
            raise ValueError(
                "Live trading is strictly forbidden in paper trading."
            )
        return value

    @model_validator(mode="after")
    def _validate_leverage(self) -> PaperTradingConfig:
        if (
            self.sizing.leverage > 1.0
            and self.market_type != "perpetual_futures"
        ):
            raise ValueError(
                "Leverage > 1.0 is only permitted when "
                "market_type='perpetual_futures'."
            )
        return self


class PaperOrder(BaseModel):
    """Simulated order record."""

    order_id: str
    signal_id: str
    side: Literal["long", "short"]
    action: str
    submitted_at: datetime
    filled_at: datetime | None = None
    fill_price: float | None = Field(default=None, gt=0.0)
    quantity: float | None = Field(default=None, gt=0.0)
    status: PaperOrderStatus = "pending"
    rejection_reason: str = ""
    fees: float = Field(default=0.0, ge=0.0)
    slippage_cost: float = Field(default=0.0, ge=0.0)


class PaperPosition(BaseModel):
    """Simulated open position snapshot."""

    position_id: str
    side: Literal["long", "short"]
    raw_entry_price: float | None = Field(default=None, gt=0.0)
    entry_price: float = Field(gt=0.0)
    entry_fee: float = Field(default=0.0, ge=0.0)
    quantity: float = Field(gt=0.0)
    initial_quantity: float = Field(gt=0.0)
    stop_loss: float | None = Field(default=None, gt=0.0)
    take_profit: float | None = Field(default=None, gt=0.0)
    opened_at: datetime
    unrealized_pnl: float = 0.0
    funding_cost: float = 0.0
    triggered_rule_ids: list[str] = Field(
        default_factory=list,
    )
    rule_versions: dict[str, str] = Field(
        default_factory=dict,
    )


class PaperTradeRecord(BaseModel):
    """Closed paper trade with full accounting."""

    trade_id: str
    asset: str
    side: Literal["long", "short"]
    entry_timestamp: datetime
    exit_timestamp: datetime | None = None
    entry_price: float = Field(gt=0.0)
    exit_price: float | None = Field(default=None, gt=0.0)
    quantity: float = Field(gt=0.0)
    gross_pnl: float = 0.0
    fees: float = Field(default=0.0, ge=0.0)
    slippage_cost: float = Field(default=0.0, ge=0.0)
    funding_cost: float = 0.0
    net_pnl: float = 0.0
    exit_reason: str = ""
    is_open: bool = False
    triggered_rule_ids: list[str] = Field(
        default_factory=list,
    )
    rule_versions: dict[str, str] = Field(
        default_factory=dict,
    )


class PaperEvent(BaseModel):
    """Timestamped event log for paper-trading session audit trail."""

    event_kind: PaperEventKind
    timestamp: datetime
    description: str = ""
    details: dict[str, Any] = Field(default_factory=dict)


class PaperPortfolioSnapshot(BaseModel):
    """Point-in-time portfolio state."""

    timestamp: datetime
    cash: float
    equity: float
    unrealized_pnl: float
    open_position_count: int = Field(ge=0)
    drawdown: float = Field(ge=0.0)
    drawdown_pct: float = Field(ge=0.0)


class PaperSessionState(BaseModel):
    """Serializable checkpoint for paper-trading restart/resume."""

    session_id: str
    asset: str
    timeframe: str
    exchange: str | None = None
    strategy_version: str = "unknown"
    config_fingerprint: str | None = None
    market_type: Literal["spot", "perpetual_futures", "unknown"] = "unknown"
    sizing: PositionSizingConfig = Field(default_factory=PositionSizingConfig)
    partial_exit_fraction: float | None = None
    last_processed_timestamp: datetime | None = None
    cash: float
    peak_equity: float
    open_position: PaperPosition | None = None
    pending_signal: StrategySignal | None = None
    seen_signal_ids: list[str] = Field(default_factory=list)
    order_seq: int = Field(default=0, ge=0)
    trade_seq: int = Field(default=0, ge=0)
    funding_hours: float = Field(default=0.0, ge=0.0)
    orders: list[PaperOrder] = Field(default_factory=list)
    trades: list[PaperTradeRecord] = Field(default_factory=list)
    events: list[PaperEvent] = Field(default_factory=list)
    portfolio_snapshots: list[PaperPortfolioSnapshot] = Field(
        default_factory=list,
    )
    total_signals_received: int = Field(default=0, ge=0)
    total_orders_filled: int = Field(default=0, ge=0)
    total_orders_rejected: int = Field(default=0, ge=0)
    duplicate_signals_skipped: int = Field(default=0, ge=0)
    warnings: list[str] = Field(default_factory=list)
    operational_discrepancies: list[str] = Field(default_factory=list)
    updated_at: datetime = Field(default_factory=_utc_now)


class PaperTradingReport(BaseModel):
    """Complete paper-trading session output."""

    session_id: str
    config: PaperTradingConfig
    strategy_version: str
    asset: str
    timeframe: str
    total_signals_received: int = Field(ge=0)
    total_orders_submitted: int = Field(ge=0)
    total_orders_filled: int = Field(ge=0)
    total_orders_rejected: int = Field(ge=0)
    duplicate_signals_skipped: int = Field(ge=0)
    trades: list[PaperTradeRecord] = Field(
        default_factory=list,
    )
    orders: list[PaperOrder] = Field(default_factory=list)
    events: list[PaperEvent] = Field(default_factory=list)
    portfolio_snapshots: list[PaperPortfolioSnapshot] = Field(
        default_factory=list,
    )
    final_equity: float = 0.0
    total_return_pct: float = 0.0
    num_closed_trades: int = Field(ge=0, default=0)
    num_open_trades: int = Field(ge=0, default=0)
    win_rate: float | None = None
    max_drawdown_pct: float = Field(ge=0.0, default=0.0)
    warnings: list[str] = Field(default_factory=list)
    operational_discrepancies: list[str] = Field(
        default_factory=list,
    )
    created_at: datetime = Field(default_factory=_utc_now)


# ---------------------------------------------------------------------------
# Discrepancy reporting
# ---------------------------------------------------------------------------

DiscrepancyCategory = Literal[
    "video_vs_strategy",
    "backtest_vs_paper",
    "execution_mismatch",
    "unsupported_rule",
    "unresolved_evidence",
    "data_quality",
    "safety_invariant",
]

DiscrepancySeverity = Literal["info", "warning", "error"]


class Discrepancy(BaseModel):
    """Single identified discrepancy between expected and actual behavior."""

    discrepancy_id: str
    category: DiscrepancyCategory
    severity: DiscrepancySeverity
    description: str
    expected: str = ""
    actual: str = ""
    evidence_refs: list[str] = Field(default_factory=list)
    recommendation: str = ""


class DiscrepancyReport(BaseModel):
    """Consolidated discrepancy report across all comparison surfaces."""

    report_id: str
    matching_report_id: str | None = None
    paper_trading_session_id: str | None = None
    backtest_run_id: str | None = None
    strategy_version: str = "unknown"
    discrepancies: list[Discrepancy] = Field(
        default_factory=list,
    )
    total_info: int = Field(ge=0, default=0)
    total_warnings: int = Field(ge=0, default=0)
    total_errors: int = Field(ge=0, default=0)
    summary: str = ""
    created_at: datetime = Field(default_factory=_utc_now)
