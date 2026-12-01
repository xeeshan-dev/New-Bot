"""Deterministic, zero-look-ahead strategy engine."""

from __future__ import annotations

import hashlib
from typing import Any

from trader_replication.schemas.rules import RuleKnowledgeBase, StrategyRule
from trader_replication.schemas.strategy import (
    MarketCandle,
    MarketDataSeries,
    SignalAction,
    SignalExplanation,
    StrategyConfig,
    StrategyRunResult,
    StrategySignal,
)
from trader_replication.strategy.indicators import (
    compute_atr,
    compute_ema,
    compute_prior_rolling_high,
    compute_prior_rolling_low,
    compute_rsi,
    compute_sma,
)
from trader_replication.strategy.mapper import MappedRuleSpec, StrategyEngineError, map_rule


def _det_id(prefix: str, seed: str) -> str:
    return f"{prefix}_" + hashlib.sha1(seed.encode("utf-8")).hexdigest()[:12]


class DeterministicStrategyEngine:
    """Evaluates approved strategy rules over validated candles with zero look-ahead."""

    @staticmethod
    def load_approved_rules(kb: RuleKnowledgeBase) -> list[StrategyRule]:
        """Return only approved or corrected rules from a RuleKnowledgeBase."""
        return [
            r for r in kb.rules if r.review_status in {"approved", "corrected"}
        ]

    @staticmethod
    def _compute_required_indicators(
        visible_candles: list[MarketCandle],
        supported_specs: list[MappedRuleSpec],
    ) -> dict[str, float | None]:
        """Compute only indicators explicitly required by supported approved rules."""
        closes = [c.close for c in visible_candles]
        snapshot: dict[str, float | None] = {}

        for spec in supported_specs:
            kind = spec.condition_kind
            p = spec.resolved_params
            if kind in {"breakout_above_n_high"}:
                lb = p["lookback_period"]
                key = f"prior_high_{lb}"
                if key not in snapshot:
                    snapshot[key] = compute_prior_rolling_high(visible_candles, lb)
            elif kind in {"breakdown_below_n_low"}:
                lb = p["lookback_period"]
                key = f"prior_low_{lb}"
                if key not in snapshot:
                    snapshot[key] = compute_prior_rolling_low(visible_candles, lb)
            elif kind in {"ema_crossover_long", "ema_crossover_short"}:
                fast = p["fast_period"]
                slow = p["slow_period"]
                for period in (fast, slow):
                    key = f"ema_{period}"
                    if key not in snapshot:
                        snapshot[key] = compute_ema(closes, period)
            elif kind in {"price_above_sma", "price_below_sma"}:
                period = p["sma_period"]
                key = f"sma_{period}"
                if key not in snapshot:
                    snapshot[key] = compute_sma(closes, period)
            elif kind in {"rsi_below", "rsi_above", "exit_on_rsi_above", "exit_on_rsi_below"}:
                period = p["rsi_period"]
                key = f"rsi_{period}"
                if key not in snapshot:
                    snapshot[key] = compute_rsi(closes, period)
            elif kind == "max_atr_pct":
                period = p["atr_period"]
                key = f"atr_{period}"
                if key not in snapshot:
                    snapshot[key] = compute_atr(visible_candles, period)

        return snapshot

    @staticmethod
    def _evaluate_condition(
        spec: MappedRuleSpec,
        candle: MarketCandle,
        indicators: dict[str, float | None],
    ) -> tuple[bool, SignalExplanation]:
        kind = spec.condition_kind
        p = spec.resolved_params
        rule = spec.rule

        passed = False
        evaluated: dict[str, Any] = {"close": candle.close, "volume": candle.volume}
        reason = ""

        if kind == "breakout_above_n_high":
            key = f"prior_high_{p['lookback_period']}"
            prior_high = indicators.get(key)
            evaluated[key] = prior_high
            if prior_high is None:
                reason = f"Insufficient history for {key}."
            else:
                passed = candle.close > prior_high
                reason = f"close ({candle.close}) {'>' if passed else '<='} {key} ({prior_high})"
        elif kind == "breakdown_below_n_low":
            key = f"prior_low_{p['lookback_period']}"
            prior_low = indicators.get(key)
            evaluated[key] = prior_low
            if prior_low is None:
                reason = f"Insufficient history for {key}."
            else:
                passed = candle.close < prior_low
                reason = f"close ({candle.close}) {'<' if passed else '>='} {key} ({prior_low})"
        elif kind == "ema_crossover_long":
            fk, sk = f"ema_{p['fast_period']}", f"ema_{p['slow_period']}"
            fv, sv = indicators.get(fk), indicators.get(sk)
            evaluated.update({fk: fv, sk: sv})
            if fv is None or sv is None:
                reason = f"Insufficient history for {fk}/{sk}."
            else:
                passed = fv > sv
                reason = f"{fk} ({fv:.4f}) {'>' if passed else '<='} {sk} ({sv:.4f})"
        elif kind == "ema_crossover_short":
            fk, sk = f"ema_{p['fast_period']}", f"ema_{p['slow_period']}"
            fv, sv = indicators.get(fk), indicators.get(sk)
            evaluated.update({fk: fv, sk: sv})
            if fv is None or sv is None:
                reason = f"Insufficient history for {fk}/{sk}."
            else:
                passed = fv < sv
                reason = f"{fk} ({fv:.4f}) {'<' if passed else '>='} {sk} ({sv:.4f})"
        elif kind == "price_above_sma":
            sk = f"sma_{p['sma_period']}"
            sv = indicators.get(sk)
            evaluated[sk] = sv
            if sv is None:
                reason = f"Insufficient history for {sk}."
            else:
                passed = candle.close > sv
                reason = f"close ({candle.close}) {'>' if passed else '<='} {sk} ({sv:.4f})"
        elif kind == "price_below_sma":
            sk = f"sma_{p['sma_period']}"
            sv = indicators.get(sk)
            evaluated[sk] = sv
            if sv is None:
                reason = f"Insufficient history for {sk}."
            else:
                passed = candle.close < sv
                reason = f"close ({candle.close}) {'<' if passed else '>='} {sk} ({sv:.4f})"
        elif kind == "rsi_below":
            rk = f"rsi_{p['rsi_period']}"
            rv = indicators.get(rk)
            thresh = p["rsi_threshold"]
            evaluated.update({rk: rv, "rsi_threshold": thresh})
            if rv is None:
                reason = f"Insufficient history for {rk}."
            else:
                passed = rv < thresh
                reason = f"{rk} ({rv:.2f}) {'<' if passed else '>='} {thresh}"
        elif kind == "rsi_above":
            rk = f"rsi_{p['rsi_period']}"
            rv = indicators.get(rk)
            thresh = p["rsi_threshold"]
            evaluated.update({rk: rv, "rsi_threshold": thresh})
            if rv is None:
                reason = f"Insufficient history for {rk}."
            else:
                passed = rv > thresh
                reason = f"{rk} ({rv:.2f}) {'>' if passed else '<='} {thresh}"
        elif kind == "min_volume":
            mv = p["min_volume"]
            evaluated["min_volume"] = mv
            passed = candle.volume >= mv
            reason = f"volume ({candle.volume}) {'>=' if passed else '<'} min_volume ({mv})"
        elif kind == "max_atr_pct":
            ak = f"atr_{p['atr_period']}"
            av = indicators.get(ak)
            max_pct = p["max_atr_pct"]
            evaluated.update({ak: av, "max_atr_pct": max_pct})
            if av is None:
                reason = f"Insufficient history for {ak}."
            else:
                atr_pct = (av / candle.close) * 100.0
                evaluated["atr_pct"] = atr_pct
                passed = atr_pct <= max_pct
                reason = f"atr_pct ({atr_pct:.2f}%) {'<=' if passed else '>'} {max_pct:.2f}%"
        elif kind == "exit_on_rsi_above":
            rk = f"rsi_{p['rsi_period']}"
            rv = indicators.get(rk)
            thresh = p["rsi_exit_threshold"]
            evaluated.update({rk: rv, "rsi_exit_threshold": thresh})
            if rv is None:
                reason = f"Insufficient history for {rk}."
            else:
                passed = rv > thresh
                reason = f"{rk} ({rv:.2f}) {'>' if passed else '<='} exit {thresh}"
        elif kind == "exit_on_rsi_below":
            rk = f"rsi_{p['rsi_period']}"
            rv = indicators.get(rk)
            thresh = p["rsi_exit_threshold"]
            evaluated.update({rk: rv, "rsi_exit_threshold": thresh})
            if rv is None:
                reason = f"Insufficient history for {rk}."
            else:
                passed = rv < thresh
                reason = f"{rk} ({rv:.2f}) {'<' if passed else '>='} exit {thresh}"

        return passed, SignalExplanation(
            rule_id=rule.rule_id,
            rule_version=rule.version,
            category=rule.category,
            condition_text=rule.rule_text,
            evaluated_values=evaluated,
            passed=passed,
            reason=reason,
        )

    def evaluate(
        self,
        *,
        rules: list[StrategyRule],
        market_data: MarketDataSeries,
        config: StrategyConfig,
    ) -> StrategyRunResult:
        """Evaluate approved rules chronologically over validated market data."""
        if not rules:
            raise StrategyEngineError("Cannot run strategy engine with zero rules.")

        mapped_specs = [map_rule(rule, config) for rule in rules]
        rule_mappings = [s.mapping for s in mapped_specs]
        unsupported = [m for m in rule_mappings if m.mapping_status == "unsupported"]
        unresolved_params = sorted(
            {p for m in rule_mappings for p in m.missing_parameters}
        )
        supported_specs = [s for s in mapped_specs if s.mapping.mapping_status == "supported"]

        filter_specs = [
            s for s in supported_specs if s.rule.category in {"no_trade", "filter"}
        ]
        entry_specs = [
            s for s in supported_specs if s.rule.category in {"setup", "entry"}
        ]
        exit_specs = [
            s for s in supported_specs if s.rule.category == "trade_management"
        ]
        sl_specs = [s for s in supported_specs if s.rule.category == "stop_loss"]
        tp_specs = [s for s in supported_specs if s.rule.category == "take_profit"]

        signals: list[StrategySignal] = []
        candles = market_data.candles

        for idx in range(len(candles)):
            # Strict look-ahead prevention: only pass candles[:idx + 1].
            visible = candles[: idx + 1]
            candle = visible[-1]
            indicators = self._compute_required_indicators(visible, supported_specs)

            explanations: list[SignalExplanation] = []
            rejected_reasons: list[str] = []
            triggered_ids: list[str] = []

            # 1. Evaluate no_trade / filter gates first
            blocked = False
            for spec in filter_specs:
                passed, exp = self._evaluate_condition(spec, candle, indicators)
                explanations.append(exp)
                if not passed:
                    blocked = True
                    rejected_reasons.append(f"{spec.rule.rule_id}: {exp.reason}")

            # 2. Evaluate exit rules
            exit_triggered = False
            for spec in exit_specs:
                passed, exp = self._evaluate_condition(spec, candle, indicators)
                explanations.append(exp)
                if passed:
                    exit_triggered = True
                    triggered_ids.append(spec.rule.rule_id)

            # 3. Evaluate entry/setup rules
            entry_long_hits: list[str] = []
            entry_short_hits: list[str] = []
            entry_all_passed = bool(entry_specs)
            for spec in entry_specs:
                passed, exp = self._evaluate_condition(spec, candle, indicators)
                explanations.append(exp)
                if passed:
                    if spec.condition_kind in {"breakdown_below_n_low", "ema_crossover_short"}:
                        entry_short_hits.append(spec.rule.rule_id)
                    else:
                        entry_long_hits.append(spec.rule.rule_id)
                else:
                    entry_all_passed = False
                    rejected_reasons.append(f"{spec.rule.rule_id}: {exp.reason}")

            action: SignalAction = "hold"
            if blocked:
                action = "no_trade"
            elif exit_triggered:
                action = "exit"
            elif entry_all_passed and entry_long_hits and entry_short_hits:
                action = "rejected"
                rejected_reasons.append("Conflicting long and short entry rules triggered.")
            elif entry_all_passed and entry_long_hits:
                action = "enter_long"
                triggered_ids.extend(entry_long_hits)
            elif entry_all_passed and entry_short_hits:
                action = "enter_short"
                triggered_ids.extend(entry_short_hits)

            # 4. Compute SL/TP prices only from approved SL/TP rules
            sl_price: float | None = None
            tp_price: float | None = None
            entry_price = candle.close if config.signal_timing == "candle_close" else candle.open

            if action in {"enter_long", "enter_short"}:
                for spec in sl_specs:
                    if spec.condition_kind == "stop_loss_pct":
                        pct = spec.resolved_params["stop_loss_pct"] / 100.0
                        sl_price = (
                            entry_price * (1.0 - pct)
                            if action == "enter_long"
                            else entry_price * (1.0 + pct)
                        )
                        triggered_ids.append(spec.rule.rule_id)
                        explanations.append(
                            SignalExplanation(
                                rule_id=spec.rule.rule_id,
                                rule_version=spec.rule.version,
                                category=spec.rule.category,
                                condition_text=spec.rule.rule_text,
                                evaluated_values={
                                    "stop_loss_pct": spec.resolved_params["stop_loss_pct"]
                                },
                                passed=True,
                                reason=f"Computed SL={sl_price:.4f}",
                            )
                        )
                        break

                for spec in tp_specs:
                    if spec.condition_kind == "take_profit_pct":
                        pct = spec.resolved_params["take_profit_pct"] / 100.0
                        tp_price = (
                            entry_price * (1.0 + pct)
                            if action == "enter_long"
                            else entry_price * (1.0 - pct)
                        )
                        triggered_ids.append(spec.rule.rule_id)
                        explanations.append(
                            SignalExplanation(
                                rule_id=spec.rule.rule_id,
                                rule_version=spec.rule.version,
                                category=spec.rule.category,
                                condition_text=spec.rule.rule_text,
                                evaluated_values={
                                    "take_profit_pct": spec.resolved_params["take_profit_pct"]
                                },
                                passed=True,
                                reason=f"Computed TP={tp_price:.4f}",
                            )
                        )
                        break
                    if spec.condition_kind == "risk_reward_ratio" and sl_price is not None:
                        rr = spec.resolved_params["risk_reward_ratio"]
                        risk = abs(entry_price - sl_price)
                        tp_price = (
                            entry_price + risk * rr
                            if action == "enter_long"
                            else entry_price - risk * rr
                        )
                        triggered_ids.append(spec.rule.rule_id)
                        explanations.append(
                            SignalExplanation(
                                rule_id=spec.rule.rule_id,
                                rule_version=spec.rule.version,
                                category=spec.rule.category,
                                condition_text=spec.rule.rule_text,
                                evaluated_values={"risk_reward_ratio": rr},
                                passed=True,
                                reason=f"Computed R:R TP={tp_price:.4f}",
                            )
                        )
                        break

            rule_versions = {
                s.rule.rule_id: s.rule.version
                for s in supported_specs
                if s.rule.rule_id in triggered_ids
            }
            sig_seed = (
                f"{config.strategy_id}:{config.strategy_version}:{candle.timestamp.isoformat()}:"
                f"{action}:{','.join(sorted(triggered_ids))}"
            )
            signals.append(
                StrategySignal(
                    signal_id=_det_id("sig", sig_seed),
                    timestamp=candle.timestamp,
                    asset=market_data.asset,
                    timeframe=market_data.timeframe,
                    action=action,
                    signal_timing=config.signal_timing,
                    price=entry_price if action != "hold" else None,
                    stop_loss_price=sl_price,
                    take_profit_price=tp_price,
                    triggered_by_rule_ids=triggered_ids,
                    rule_versions=rule_versions,
                    explanations=explanations,
                    rejected_reasons=rejected_reasons,
                    indicator_snapshot=indicators,
                )
            )

        run_seed = (
            f"{config.strategy_id}:{config.strategy_version}:{market_data.asset}:"
            f"{market_data.timeframe}:{len(candles)}:{len(supported_specs)}"
        )
        return StrategyRunResult(
            run_id=_det_id("srun", run_seed),
            strategy_id=config.strategy_id,
            strategy_version=config.strategy_version,
            asset=market_data.asset,
            timeframe=market_data.timeframe,
            exchange=market_data.exchange,
            candle_count=len(candles),
            rule_mappings=rule_mappings,
            unsupported_rules=unsupported,
            unresolved_parameters=unresolved_params,
            signals=signals,
        )
