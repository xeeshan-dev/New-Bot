"""Deterministic strategy engine, indicators, and rule-to-code mapping."""

from trader_replication.strategy.engine import DeterministicStrategyEngine
from trader_replication.strategy.indicators import (
    compute_atr,
    compute_ema,
    compute_prior_rolling_high,
    compute_prior_rolling_low,
    compute_rsi,
    compute_sma,
)
from trader_replication.strategy.mapper import (
    SUPPORTED_CONDITION_PARAMS,
    MappedRuleSpec,
    StrategyEngineError,
    map_rule,
)

__all__ = [
    "DeterministicStrategyEngine",
    "MappedRuleSpec",
    "SUPPORTED_CONDITION_PARAMS",
    "StrategyEngineError",
    "compute_atr",
    "compute_ema",
    "compute_prior_rolling_high",
    "compute_prior_rolling_low",
    "compute_rsi",
    "compute_sma",
    "map_rule",
]
