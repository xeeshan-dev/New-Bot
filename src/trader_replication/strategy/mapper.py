"""Rule-to-code mapping for approved StrategyRules.

Design principles:
- Only approved or corrected rules may be mapped.
- Never invent or silently fill missing strategy parameters with defaults.
- Subjective or unrepresented rules are reported as 'unsupported' rather than approximated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from trader_replication.schemas.rules import StrategyRule
from trader_replication.schemas.strategy import MappingStatus, RuleCodeMapping, StrategyConfig


class StrategyEngineError(RuntimeError):
    """Raised when strategy loading, mapping, or execution violates safety gates."""


@dataclass(frozen=True)
class MappedRuleSpec:
    """Resolved deterministic evaluation specification for one approved rule."""

    rule: StrategyRule
    mapping: RuleCodeMapping
    condition_kind: str | None
    resolved_params: dict[str, Any]


# Supported deterministic condition kinds and their required parameter names.
SUPPORTED_CONDITION_PARAMS: dict[str, tuple[str, ...]] = {
    "breakout_above_n_high": ("lookback_period",),
    "breakdown_below_n_low": ("lookback_period",),
    "ema_crossover_long": ("fast_period", "slow_period"),
    "ema_crossover_short": ("fast_period", "slow_period"),
    "price_above_sma": ("sma_period",),
    "price_below_sma": ("sma_period",),
    "rsi_below": ("rsi_period", "rsi_threshold"),
    "rsi_above": ("rsi_period", "rsi_threshold"),
    "stop_loss_pct": ("stop_loss_pct",),
    "take_profit_pct": ("take_profit_pct",),
    "risk_reward_ratio": ("risk_reward_ratio",),
    "min_volume": ("min_volume",),
    "max_atr_pct": ("atr_period", "max_atr_pct"),
    "exit_on_rsi_above": ("rsi_period", "rsi_exit_threshold"),
    "exit_on_rsi_below": ("rsi_period", "rsi_exit_threshold"),
}


def _extract_rule_params(rule: StrategyRule, config: StrategyConfig) -> dict[str, Any]:
    """Collect explicit parameters from rule conditions and StrategyConfig.parameters."""
    params: dict[str, Any] = dict(config.parameters)
    for cond in rule.conditions:
        if cond.parameter_name and cond.parameter_value is not None:
            params[cond.parameter_name] = cond.parameter_value
    return params


def _coerce_positive_float(raw: Any, name: str) -> float:
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise StrategyEngineError(f"Parameter '{name}' must be numeric (got {raw!r}).") from exc
    if val <= 0.0:
        raise StrategyEngineError(f"Parameter '{name}' must be > 0 (got {val}).")
    return val


def _coerce_positive_int(raw: Any, name: str) -> int:
    try:
        val = int(float(raw))
    except (TypeError, ValueError) as exc:
        raise StrategyEngineError(f"Parameter '{name}' must be an integer (got {raw!r}).") from exc
    if val <= 0:
        raise StrategyEngineError(f"Parameter '{name}' must be > 0 (got {val}).")
    return val


def _infer_condition_kind(rule: StrategyRule, params: dict[str, Any]) -> str | None:
    """Identify an explicit deterministic condition kind without approximating."""
    explicit_kind = params.get("condition_kind")
    if isinstance(explicit_kind, str) and explicit_kind in SUPPORTED_CONDITION_PARAMS:
        return explicit_kind

    for cond in rule.conditions:
        if (
            cond.parameter_name == "condition_kind"
            and cond.parameter_value
            and cond.parameter_value in SUPPORTED_CONDITION_PARAMS
        ):
            return cond.parameter_value

    # Only match unambiguous deterministic parameter declarations on conditions.
    param_names = {c.parameter_name for c in rule.conditions if c.parameter_name}
    if rule.category in {"setup", "entry"}:
        if "lookback_period" in param_names:
            text_l = rule.rule_text.lower()
            if "breakdown" in text_l or "short" in text_l:
                return "breakdown_below_n_low"
            return "breakout_above_n_high"
        if {"fast_period", "slow_period"}.issubset(param_names):
            text_l = rule.rule_text.lower()
            if "short" in text_l or "bearish" in text_l:
                return "ema_crossover_short"
            return "ema_crossover_long"
        if "sma_period" in param_names:
            text_l = rule.rule_text.lower()
            return "price_below_sma" if "below" in text_l else "price_above_sma"
        if {"rsi_period", "rsi_threshold"}.issubset(param_names):
            text_l = rule.rule_text.lower()
            return "rsi_above" if "above" in text_l else "rsi_below"
    if rule.category == "stop_loss" and "stop_loss_pct" in param_names:
        return "stop_loss_pct"
    if rule.category == "take_profit":
        if "take_profit_pct" in param_names:
            return "take_profit_pct"
        if "risk_reward_ratio" in param_names:
            return "risk_reward_ratio"
    if rule.category in {"no_trade", "filter"}:
        if "min_volume" in param_names:
            return "min_volume"
        if {"atr_period", "max_atr_pct"}.issubset(param_names):
            return "max_atr_pct"
    if rule.category == "trade_management" and {"rsi_period", "rsi_exit_threshold"}.issubset(
        param_names
    ):
        text_l = rule.rule_text.lower()
        return "exit_on_rsi_below" if "below" in text_l else "exit_on_rsi_above"

    return None


def map_rule(rule: StrategyRule, config: StrategyConfig) -> MappedRuleSpec:
    """Map one approved StrategyRule to a deterministic spec or report unsupported/missing."""
    if config.require_approved_only and rule.review_status not in {"approved", "corrected"}:
        raise StrategyEngineError(
            f"Unapproved rule '{rule.rule_id}' (status={rule.review_status}) cannot enter "
            "the strategy engine."
        )

    params = _extract_rule_params(rule, config)
    kind = _infer_condition_kind(rule, params)

    if kind is None:
        mapping = RuleCodeMapping(
            rule_id=rule.rule_id,
            rule_version=rule.version,
            category=rule.category,
            mapping_status="unsupported",
            condition_kind=None,
            required_parameters=[],
            missing_parameters=[],
            reason=(
                "Rule cannot be represented deterministically without subjective "
                "interpretation or an explicit condition_kind mapping."
            ),
        )
        return MappedRuleSpec(
            rule=rule, mapping=mapping, condition_kind=None, resolved_params={}
        )

    required = list(SUPPORTED_CONDITION_PARAMS[kind])
    missing = [p for p in required if p not in params or params[p] is None or params[p] == ""]
    if missing:
        mapping = RuleCodeMapping(
            rule_id=rule.rule_id,
            rule_version=rule.version,
            category=rule.category,
            mapping_status="missing_parameters",
            condition_kind=kind,
            required_parameters=required,
            missing_parameters=missing,
            reason=f"Missing required strategy parameter(s): {missing}",
        )
        return MappedRuleSpec(
            rule=rule, mapping=mapping, condition_kind=kind, resolved_params={}
        )

    resolved: dict[str, Any] = {}
    int_params = {
        "lookback_period",
        "fast_period",
        "slow_period",
        "sma_period",
        "rsi_period",
        "atr_period",
    }
    for name in required:
        if name in int_params:
            resolved[name] = _coerce_positive_int(params[name], name)
        else:
            resolved[name] = _coerce_positive_float(params[name], name)

    status: MappingStatus = "supported"
    mapping = RuleCodeMapping(
        rule_id=rule.rule_id,
        rule_version=rule.version,
        category=rule.category,
        mapping_status=status,
        condition_kind=kind,
        required_parameters=required,
        missing_parameters=[],
        reason=f"Mapped to deterministic condition '{kind}'.",
    )
    return MappedRuleSpec(
        rule=rule, mapping=mapping, condition_kind=kind, resolved_params=resolved
    )
