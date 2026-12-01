"""Typed schemas for Milestone 7: Backtesting and Performance Evaluation.

Design principles:
- Live trading is strictly forbidden.
- Signals generated on candle close fill at next candle open by default.
- Conservative intrabar ordering: when both SL and TP are reachable in one bar,
  stop-loss is assumed to trigger first.
- Do not assume spot or perpetual futures until verified from source videos.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from trader_replication.config.settings import SplitConfig
from trader_replication.schemas.strategy import RuleCodeMapping

MarketType = Literal["spot", "perpetual_futures", "unknown"]
OrderType = Literal["market", "limit"]
ExecutionTiming = Literal["next_candle_open", "explicit_same_close"]
IntrabarConflictPolicy = Literal["conservative_stop_first"]
PositionSizingMode = Literal["fixed_fraction", "fixed_quantity", "risk_per_trade"]
ExitReason = Literal[
    "stop_loss",
    "take_profit",
    "signal_exit",
    "partial_exit",
    "end_of_data_open",
]


def _utc_now() -> datetime:
    return datetime.now(tz=UTC)


class CostModelConfig(BaseModel):
    """Configurable trading cost parameters."""

    fee_bps: float = Field(default=10.0, ge=0.0, le=1000.0)
    slippage_bps: float = Field(default=5.0, ge=0.0, le=1000.0)
    spread_bps: float = Field(default=0.0, ge=0.0, le=1000.0)
    funding_rate_bps_per_interval: float = Field(default=0.0, ge=-500.0, le=500.0)
    funding_interval_hours: float = Field(default=8.0, gt=0.0)


class PositionSizingConfig(BaseModel):
    """Configurable position sizing (no hardcoded leverage without futures verification)."""

    mode: PositionSizingMode = "fixed_fraction"
    fraction_of_equity: float = Field(default=0.1, gt=0.0, le=1.0)
    fixed_quantity: float = Field(default=1.0, gt=0.0)
    risk_fraction: float = Field(default=0.01, gt=0.0, le=0.25)
    leverage: float = Field(default=1.0, ge=1.0, le=100.0)


class BacktestRunConfig(BaseModel):
    """Validated configuration for a reproducible backtest run."""

    backtest_id: str
    initial_capital: float = Field(default=10000.0, gt=0.0)
    market_type: MarketType = "unknown"
    exchange: str = "unknown"
    execution_timing: ExecutionTiming = "next_candle_open"
    order_type: OrderType = "market"
    intrabar_policy: IntrabarConflictPolicy = "conservative_stop_first"
    allow_same_bar_close_fill: bool = False
    partial_exit_fraction: float | None = Field(default=None, gt=0.0, lt=1.0)
    costs: CostModelConfig = Field(default_factory=CostModelConfig)
    sizing: PositionSizingConfig = Field(default_factory=PositionSizingConfig)
    splits: SplitConfig = Field(default_factory=SplitConfig)
    live_trading_enabled: bool = False
    require_approved_strategy_only: bool = True
    prevent_lookahead: bool = True

    @field_validator("live_trading_enabled")
    @classmethod
    def _forbid_live_trading(cls, value: bool) -> bool:
        if value:
            raise ValueError("Live trading is strictly forbidden in backtesting.")
        return value

    @field_validator("require_approved_strategy_only", "prevent_lookahead")
    @classmethod
    def _enforce_safety_gates(cls, value: bool) -> bool:
        if not value:
            raise ValueError(
                "Approved-only strategy gating and look-ahead prevention are mandatory."
            )
        return value

    @model_validator(mode="after")
    def _validate_execution_and_leverage(self) -> BacktestRunConfig:
        if (
            self.execution_timing == "explicit_same_close"
            and not self.allow_same_bar_close_fill
        ):
            raise ValueError(
                "execution_timing='explicit_same_close' requires allow_same_bar_close_fill=True."
            )
        if self.sizing.leverage > 1.0 and self.market_type != "perpetual_futures":
            raise ValueError(
                "Leverage > 1.0 is only permitted when market_type='perpetual_futures'."
            )
        return self


class TradeRecord(BaseModel):
    """Accounting record for one closed, partial, or still-open trade."""

    trade_id: str
    asset: str
    side: Literal["long", "short"]
    entry_timestamp: datetime
    exit_timestamp: datetime | None = None
    entry_price: float = Field(gt=0.0)
    exit_price: float | None = Field(default=None, gt=0.0)
    quantity: float = Field(gt=0.0)
    initial_quantity: float = Field(gt=0.0)
    gross_pnl: float = 0.0
    fees: float = Field(default=0.0, ge=0.0)
    slippage_cost: float = Field(default=0.0, ge=0.0)
    funding_cost: float = 0.0
    net_pnl: float = 0.0
    return_on_capital: float = 0.0
    exit_reason: ExitReason
    is_open: bool = False
    triggered_rule_ids: list[str] = Field(default_factory=list)
    rule_versions: dict[str, str] = Field(default_factory=dict)


class EquityPoint(BaseModel):
    """Mark-to-market portfolio snapshot at one candle close."""

    timestamp: datetime
    equity: float
    cash: float
    unrealized_pnl: float
    drawdown: float = Field(ge=0.0)
    drawdown_pct: float = Field(ge=0.0)
    open_position_qty: float = Field(ge=0.0)


class PerformanceMetrics(BaseModel):
    """Performance summary with explicit None for undefined metrics."""

    initial_capital: float = Field(gt=0.0)
    final_equity: float
    total_return: float
    net_return_pct: float
    total_pnl: float
    total_fees: float = Field(ge=0.0)
    total_slippage: float = Field(ge=0.0)
    total_funding: float = 0.0
    num_trades: int = Field(ge=0)
    num_closed_trades: int = Field(ge=0)
    num_open_trades: int = Field(ge=0)
    win_rate: float | None = None
    profit_factor: float | None = None
    max_drawdown: float = Field(ge=0.0)
    max_drawdown_pct: float = Field(ge=0.0)
    average_win: float | None = None
    average_loss: float | None = None
    expectancy_per_trade: float | None = None
    exposure_pct: float = Field(ge=0.0, le=100.0)
    average_holding_seconds: float | None = None
    sharpe_ratio: float | None = None
    sharpe_assumptions: str = (
        "Per-candle equity return mean/std (unannualized, risk_free_rate=0.0); "
        "None when < 2 returns or zero std."
    )


class SplitSliceSummary(BaseModel):
    """Performance summary over one chronological dataset split."""

    split_name: Literal["development", "validation", "test"]
    start_timestamp: datetime
    end_timestamp: datetime
    candle_count: int = Field(ge=0)
    metrics: PerformanceMetrics


class BacktestReport(BaseModel):
    """Complete reproducible backtest output artifact."""

    run_id: str
    backtest_config: BacktestRunConfig
    strategy_id: str
    strategy_version: str
    rule_versions: dict[str, str] = Field(default_factory=dict)
    market_metadata: dict[str, Any] = Field(default_factory=dict)
    unsupported_rules: list[RuleCodeMapping] = Field(default_factory=list)
    unresolved_parameters: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    trades: list[TradeRecord] = Field(default_factory=list)
    equity_curve: list[EquityPoint] = Field(default_factory=list)
    metrics: PerformanceMetrics
    split_summaries: list[SplitSliceSummary] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=_utc_now)
