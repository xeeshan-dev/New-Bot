"""Deterministic, zero-look-ahead strategy engine."""

from __future__ import annotations

import hashlib
import json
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
    return f"{prefix}_" + hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16]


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
        prev_candles = visible_candles[:-1] if len(visible_candles) >= 2 else []
        prev_closes = closes[:-1] if len(closes) >= 2 else []
        snapshot: dict[str, float | None] = {
            "prev_close": prev_closes[-1] if prev_closes else None,
        }

        for spec in supported_specs:
            kind = spec.condition_kind
            p = spec.resolved_params
            if kind in {"breakout_above_n_high"}:
                lb = p["lookback_period"]
                key = f"prior_high_{lb}"
                if key not in snapshot:
                    snapshot[key] = compute_prior_rolling_high(visible_candles, lb)
                    snapshot[f"prev_{key}"] = (
                        compute_prior_rolling_high(prev_candles, lb)
                        if prev_candles
                        else None
                    )
            elif kind in {"breakdown_below_n_low"}:
                lb = p["lookback_period"]
                key = f"prior_low_{lb}"
                if key not in snapshot:
                    snapshot[key] = compute_prior_rolling_low(visible_candles, lb)
                    snapshot[f"prev_{key}"] = (
                        compute_prior_rolling_low(prev_candles, lb)
                        if prev_candles
                        else None
                    )
            elif kind in {"ema_crossover_long", "ema_crossover_short"}:
                fast = p["fast_period"]
                slow = p["slow_period"]
                for period in (fast, slow):
                    key = f"ema_{period}"
                    if key not in snapshot:
                        snapshot[key] = compute_ema(closes, period)
                        snapshot[f"prev_{key}"] = (
                            compute_ema(prev_closes, period)
                            if prev_closes
                            else None
                        )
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
            prev_prior_high = indicators.get(f"prev_{key}")
            prev_close = indicators.get("prev_close")
            evaluated[key] = prior_high
            if prior_high is None:
                reason = f"Insufficient history for {key}."
            else:
                crossed = (
                    prev_prior_high is None
                    or prev_close is None
                    or prev_close <= prev_prior_high
                )
                passed = (candle.close > prior_high) and crossed
                reason = (
                    f"close ({candle.close}) > {key} ({prior_high}) "
                    f"with transition={crossed}"
                )
        elif kind == "breakdown_below_n_low":
            key = f"prior_low_{p['lookback_period']}"
            prior_low = indicators.get(key)
            prev_prior_low = indicators.get(f"prev_{key}")
            prev_close = indicators.get("prev_close")
            evaluated[key] = prior_low
            if prior_low is None:
                reason = f"Insufficient history for {key}."
            else:
                crossed = (
                    prev_prior_low is None
                    or prev_close is None
                    or prev_close >= prev_prior_low
                )
                passed = (candle.close < prior_low) and crossed
                reason = (
                    f"close ({candle.close}) < {key} ({prior_low}) "
                    f"with transition={crossed}"
                )
        elif kind == "ema_crossover_long":
            fk, sk = f"ema_{p['fast_period']}", f"ema_{p['slow_period']}"
            fv, sv = indicators.get(fk), indicators.get(sk)
            prev_fv, prev_sv = indicators.get(f"prev_{fk}"), indicators.get(f"prev_{sk}")
            evaluated.update({fk: fv, sk: sv, f"prev_{fk}": prev_fv, f"prev_{sk}": prev_sv})
            if fv is None or sv is None or prev_fv is None or prev_sv is None:
                reason = f"Insufficient history for {fk}/{sk} crossover."
            else:
                passed = (prev_fv <= prev_sv) and (fv > sv)
                reason = (
                    f"{fk}/{sk} crossover up: prev=({prev_fv:.4f}<={prev_sv:.4f}), "
                    f"curr=({fv:.4f}>{sv:.4f}) -> {passed}"
                )
        elif kind == "ema_crossover_short":
            fk, sk = f"ema_{p['fast_period']}", f"ema_{p['slow_period']}"
            fv, sv = indicators.get(fk), indicators.get(sk)
            prev_fv, prev_sv = indicators.get(f"prev_{fk}"), indicators.get(f"prev_{sk}")
            evaluated.update({fk: fv, sk: sv, f"prev_{fk}": prev_fv, f"prev_{sk}": prev_sv})
            if fv is None or sv is None or prev_fv is None or prev_sv is None:
                reason = f"Insufficient history for {fk}/{sk} crossover."
            else:
                passed = (prev_fv >= prev_sv) and (fv < sv)
                reason = (
                    f"{fk}/{sk} crossover down: prev=({prev_fv:.4f}>={prev_sv:.4f}), "
                    f"curr=({fv:.4f}<{sv:.4f}) -> {passed}"
                )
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

    @staticmethod
    def _evaluate_entry_groups(
        entry_specs: list[MappedRuleSpec],
        eval_candle: MarketCandle,
        indicators: dict[str, float | None],
    ) -> tuple[bool, list[str], list[str], list[SignalExplanation], list[str]]:
        """Evaluate entry/setup specs respecting condition_group and group_operator."""
        if not entry_specs:
            return False, [], [], [], []

        groups: dict[str, list[MappedRuleSpec]] = {}
        for spec in entry_specs:
            groups.setdefault(spec.rule.condition_group, []).append(spec)

        explanations: list[SignalExplanation] = []
        rejected_reasons: list[str] = []
        long_hits: list[str] = []
        short_hits: list[str] = []
        all_groups_passed = True

        for _group_name in sorted(groups.keys()):
            g_specs = groups[_group_name]
            operators = {s.rule.group_operator for s in g_specs}
            if len(operators) > 1:
                raise StrategyEngineError(
                    f"Conflicting group_operator values in condition_group "
                    f"'{_group_name}': {sorted(operators)}."
                )
            op = next(iter(operators))

            g_long: list[str] = []
            g_short: list[str] = []
            g_failed_reasons: list[str] = []
            pass_count = 0

            for spec in g_specs:
                passed, exp = DeterministicStrategyEngine._evaluate_condition(
                    spec, eval_candle, indicators
                )
                explanations.append(exp)
                if passed:
                    pass_count += 1
                    if spec.condition_kind in {"breakdown_below_n_low", "ema_crossover_short"}:
                        g_short.append(spec.rule.rule_id)
                    else:
                        g_long.append(spec.rule.rule_id)
                else:
                    g_failed_reasons.append(f"{spec.rule.rule_id}: {exp.reason}")

            group_passed = (pass_count > 0) if op == "OR" else (pass_count == len(g_specs))
            if group_passed:
                long_hits.extend(g_long)
                short_hits.extend(g_short)
            else:
                all_groups_passed = False
                rejected_reasons.extend(g_failed_reasons)

        return all_groups_passed, long_hits, short_hits, explanations, rejected_reasons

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

        if config.asset != "unknown" and config.asset != market_data.asset:
            raise StrategyEngineError(
                f"StrategyConfig asset '{config.asset}' does not match "
                f"market_data asset '{market_data.asset}'."
            )
        if config.timeframe != "unknown" and config.timeframe != market_data.timeframe:
            raise StrategyEngineError(
                f"StrategyConfig timeframe '{config.timeframe}' does not match "
                f"market_data timeframe '{market_data.timeframe}'."
            )
        if (
            config.exchange != "unknown"
            and market_data.exchange != "unknown"
            and config.exchange != market_data.exchange
        ):
            raise StrategyEngineError(
                f"StrategyConfig exchange '{config.exchange}' does not match "
                f"market_data exchange '{market_data.exchange}'."
            )

        # Validate rule-group operator consistency upfront (even for empty candles)
        entry_groups_check: dict[str, set[str]] = {}
        for r in rules:
            if r.category in {"setup", "entry"}:
                entry_groups_check.setdefault(r.condition_group, set()).add(r.group_operator)
        for grp_name, ops in sorted(entry_groups_check.items()):
            if len(ops) > 1:
                raise StrategyEngineError(
                    f"Conflicting group_operator values in condition_group "
                    f"'{grp_name}': {sorted(ops)}."
                )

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
            current_candle = candles[idx]
            if config.signal_timing == "candle_open":
                if idx == 0:
                    sig_seed = (
                        f"{config.strategy_id}:{config.strategy_version}:"
                        f"{current_candle.timestamp.isoformat()}:hold:no_prior"
                    )
                    signals.append(
                        StrategySignal(
                            signal_id=_det_id("sig", sig_seed),
                            timestamp=current_candle.timestamp,
                            asset=market_data.asset,
                            timeframe=market_data.timeframe,
                            action="hold",
                            signal_timing=config.signal_timing,
                            rejected_reasons=["No prior closed candle available at candle_open."],
                        )
                    )
                    continue
                # Strict causality at candle_open: only prior closed candles candles[:idx]
                visible = candles[:idx]
                eval_candle = visible[-1]
                entry_price = current_candle.open
            else:
                # Strict causality at candle_close: candles[:idx + 1]
                visible = candles[: idx + 1]
                eval_candle = visible[-1]
                entry_price = current_candle.close

            indicators = self._compute_required_indicators(visible, supported_specs)

            explanations: list[SignalExplanation] = []
            rejected_reasons: list[str] = []
            triggered_ids: list[str] = []

            # 1. Evaluate no_trade / filter gates first
            blocked = False
            for spec in filter_specs:
                passed, exp = self._evaluate_condition(spec, eval_candle, indicators)
                explanations.append(exp)
                if not passed:
                    blocked = True
                    rejected_reasons.append(f"{spec.rule.rule_id}: {exp.reason}")

            # 2. Evaluate exit rules
            exit_triggered = False
            for spec in exit_specs:
                passed, exp = self._evaluate_condition(spec, eval_candle, indicators)
                explanations.append(exp)
                if passed:
                    exit_triggered = True
                    triggered_ids.append(spec.rule.rule_id)

            # 3. Evaluate entry/setup rules with explicit group AND/OR semantics
            (
                entry_all_passed,
                entry_long_hits,
                entry_short_hits,
                entry_exps,
                entry_rej,
            ) = self._evaluate_entry_groups(entry_specs, eval_candle, indicators)
            explanations.extend(entry_exps)
            rejected_reasons.extend(entry_rej)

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
            sig_payload = {
                "strategy_id": config.strategy_id,
                "strategy_version": config.strategy_version,
                "asset": market_data.asset,
                "timeframe": market_data.timeframe,
                "exchange": market_data.exchange,
                "signal_timing": config.signal_timing,
                "timestamp": current_candle.timestamp.isoformat(),
                "action": action,
                "price": entry_price if action != "hold" else None,
                "stop_loss_price": sl_price,
                "take_profit_price": tp_price,
                "rule_versions": rule_versions,
                "triggered_by_rule_ids": sorted(triggered_ids),
            }
            sig_seed = json.dumps(sig_payload, sort_keys=True, separators=(",", ":"))
            signals.append(
                StrategySignal(
                    signal_id=_det_id("sig", sig_seed),
                    timestamp=current_candle.timestamp,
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

        run_payload = {
            "market_metadata": {
                "asset": market_data.asset,
                "timeframe": market_data.timeframe,
                "exchange": market_data.exchange,
                "source": market_data.source,
            },
            "candles": [c.model_dump(mode="json") for c in candles],
            "rules": [r.model_dump(mode="json") for r in rules],
            "config": config.model_dump(mode="json"),
        }
        run_seed = json.dumps(run_payload, sort_keys=True, separators=(",", ":"))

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
