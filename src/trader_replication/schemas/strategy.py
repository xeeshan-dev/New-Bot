"""Typed schemas for deterministic strategy configuration, market data, and signals.

Design principles:
- Only approved or corrected strategy rules may be loaded by the strategy engine.
- Never silently fill missing strategy parameters with conventional defaults.
- Unsupported or subjective rules are explicitly reported, never approximated.
- Strict look-ahead prevention: signals at candle close use only current and past data.
- Live trading is strictly forbidden.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

SignalAction = Literal["enter_long", "enter_short", "exit", "no_trade", "hold", "rejected"]
SignalTiming = Literal["candle_close", "candle_open"]
MappingStatus = Literal["supported", "unsupported", "missing_parameters"]


def _utc_now() -> datetime:
    return datetime.now(tz=UTC)


class MarketCandle(BaseModel):
    """Single validated OHLCV market candle."""

    timestamp: datetime
    open: float = Field(gt=0.0)
    high: float = Field(gt=0.0)
    low: float = Field(gt=0.0)
    close: float = Field(gt=0.0)
    volume: float = Field(ge=0.0)

    @model_validator(mode="after")
    def _validate_ohlc_bounds(self) -> MarketCandle:
        if self.high < self.low:
            raise ValueError(f"Candle high ({self.high}) cannot be less than low ({self.low}).")
        if self.high < max(self.open, self.close):
            raise ValueError("Candle high must be >= max(open, close).")
        if self.low > min(self.open, self.close):
            raise ValueError("Candle low must be <= min(open, close).")
        return self


class MarketDataSeries(BaseModel):
    """Validated chronological OHLCV series with explicit source metadata."""

    asset: str
    timeframe: str
    exchange: str = "unknown"
    source: str = "configurable"
    candles: list[MarketCandle] = Field(default_factory=list)


class IndicatorValue(BaseModel):
    """Causal indicator value computed at a specific candle timestamp."""

    name: str
    params: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime
    value: float | None = None


class RuleCodeMapping(BaseModel):
    """Mapping status between an approved StrategyRule and deterministic code."""

    rule_id: str
    rule_version: str
    category: str
    mapping_status: MappingStatus
    condition_kind: str | None = None
    required_parameters: list[str] = Field(default_factory=list)
    missing_parameters: list[str] = Field(default_factory=list)
    reason: str = ""


class StrategyConfig(BaseModel):
    """Validated configuration for a deterministic strategy run."""

    strategy_id: str
    strategy_version: str = "0.1.0"
    asset: str = "unknown"
    timeframe: str = "unknown"
    exchange: str = "unknown"
    signal_timing: SignalTiming = "candle_close"
    live_trading_enabled: bool = False
    require_approved_only: bool = True
    prevent_lookahead: bool = True
    parameters: dict[str, Any] = Field(default_factory=dict)

    @field_validator("live_trading_enabled")
    @classmethod
    def _forbid_live_trading(cls, value: bool) -> bool:
        if value:
            raise ValueError("Live trading is strictly forbidden in the strategy engine.")
        return value

    @field_validator("require_approved_only", "prevent_lookahead")
    @classmethod
    def _require_safety_gates(cls, value: bool) -> bool:
        if not value:
            raise ValueError(
                "Approved-only rule gating and look-ahead prevention are mandatory."
            )
        return value


class SignalExplanation(BaseModel):
    """Audit record explaining how one approved rule evaluated at a candle."""

    rule_id: str
    rule_version: str
    category: str
    condition_text: str
    evaluated_values: dict[str, Any] = Field(default_factory=dict)
    passed: bool
    reason: str


class StrategySignal(BaseModel):
    """Deterministic strategy signal with full rule provenance and explanations."""

    signal_id: str
    timestamp: datetime
    asset: str
    timeframe: str
    action: SignalAction
    signal_timing: SignalTiming = "candle_close"
    price: float | None = Field(default=None, gt=0.0)
    stop_loss_price: float | None = Field(default=None, gt=0.0)
    take_profit_price: float | None = Field(default=None, gt=0.0)
    triggered_by_rule_ids: list[str] = Field(default_factory=list)
    rule_versions: dict[str, str] = Field(default_factory=dict)
    explanations: list[SignalExplanation] = Field(default_factory=list)
    rejected_reasons: list[str] = Field(default_factory=list)
    indicator_snapshot: dict[str, float | None] = Field(default_factory=dict)


class StrategyRunResult(BaseModel):
    """Complete reproducible output of one deterministic strategy engine run."""

    run_id: str
    strategy_id: str
    strategy_version: str
    asset: str
    timeframe: str
    exchange: str
    candle_count: int = Field(ge=0)
    rule_mappings: list[RuleCodeMapping] = Field(default_factory=list)
    unsupported_rules: list[RuleCodeMapping] = Field(default_factory=list)
    unresolved_parameters: list[str] = Field(default_factory=list)
    signals: list[StrategySignal] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=_utc_now)
