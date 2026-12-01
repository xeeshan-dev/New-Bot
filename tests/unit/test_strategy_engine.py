"""Unit tests for Milestone 6: Deterministic Strategy Engine."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from trader_replication.market_data import MarketDataValidator
from trader_replication.schemas.rules import (
    RuleCategory,
    RuleCondition,
    RuleKnowledgeBase,
    RuleReviewStatus,
    StrategyRule,
)
from trader_replication.schemas.strategy import MarketDataSeries, StrategyConfig
from trader_replication.strategy import (
    DeterministicStrategyEngine,
    StrategyEngineError,
    compute_ema,
    compute_rsi,
    compute_sma,
)


def _make_series(closes: list[float], volumes: list[float] | None = None) -> MarketDataSeries:
    start = datetime(2025, 1, 1, 0, 0, tzinfo=UTC)
    rows = []
    for idx, c in enumerate(closes):
        vol = volumes[idx] if volumes is not None else 1000.0
        rows.append(
            {
                "timestamp": (start + timedelta(hours=idx)).isoformat(),
                "open": c - 0.5,
                "high": c + 1.0,
                "low": c - 1.0,
                "close": c,
                "volume": vol,
            }
        )
    return MarketDataValidator.validate_rows(
        rows, asset="BTCUSDT", timeframe="1h", exchange="configurable_ex"
    )


def _approved_rule(
    rule_id: str,
    category: RuleCategory,
    text: str,
    *,
    conditions: list[RuleCondition] | None = None,
    review_status: RuleReviewStatus = "approved",
    version: str = "0.1.0",
) -> StrategyRule:
    return StrategyRule(
        rule_id=rule_id,
        version=version,
        category=category,
        rule_text=text,
        conditions=conditions or [],
        review_status=review_status,
    )


def _config(**params: object) -> StrategyConfig:
    return StrategyConfig(
        strategy_id="strat_test",
        strategy_version="0.1.0",
        asset="BTCUSDT",
        timeframe="1h",
        exchange="configurable_ex",
        parameters=dict(params),
    )


class TestSafetyInvariants:
    def test_live_trading_forbidden(self) -> None:
        with pytest.raises(ValidationError, match="Live trading"):
            StrategyConfig(strategy_id="s1", live_trading_enabled=True)

    def test_require_approved_only_cannot_be_disabled(self) -> None:
        with pytest.raises(ValidationError, match="Approved-only"):
            StrategyConfig(strategy_id="s1", require_approved_only=False)

    def test_prevent_lookahead_cannot_be_disabled(self) -> None:
        with pytest.raises(ValidationError, match="look-ahead"):
            StrategyConfig(strategy_id="s1", prevent_lookahead=False)

    def test_unapproved_rule_rejected_by_engine(self) -> None:
        rule = _approved_rule(
            "entry.001",
            "entry",
            "Breakout",
            conditions=[
                RuleCondition(
                    condition_text="lookback",
                    parameter_name="lookback_period",
                    parameter_value="3",
                )
            ],
            review_status="unreviewed",
        )
        series = _make_series([100, 101, 102, 105])
        with pytest.raises(StrategyEngineError, match="Unapproved rule"):
            DeterministicStrategyEngine().evaluate(
                rules=[rule], market_data=series, config=_config()
            )

    def test_load_approved_rules_filters_kb(self) -> None:
        r_ok = _approved_rule("entry.001", "entry", "ok", review_status="approved")
        r_corr = _approved_rule("sl.001", "stop_loss", "corr", review_status="corrected")
        r_rej = _approved_rule("tp.001", "take_profit", "rej", review_status="rejected")
        kb = RuleKnowledgeBase(video_id="v1", rules=[r_ok, r_corr, r_rej])
        loaded = DeterministicStrategyEngine.load_approved_rules(kb)
        assert [r.rule_id for r in loaded] == ["entry.001", "sl.001"]


class TestRuleMappingAndParameters:
    def test_missing_parameters_reported_not_defaulted(self) -> None:
        rule = _approved_rule(
            "entry.ema.001",
            "entry",
            "EMA crossover long",
            conditions=[
                RuleCondition(
                    condition_text="ema crossover",
                    parameter_name="condition_kind",
                    parameter_value="ema_crossover_long",
                )
            ],
        )
        series = _make_series([100, 101, 102, 103])
        result = DeterministicStrategyEngine().evaluate(
            rules=[rule], market_data=series, config=_config()
        )
        assert result.unresolved_parameters == ["fast_period", "slow_period"]
        assert result.rule_mappings[0].mapping_status == "missing_parameters"

    def test_subjective_rule_reported_as_unsupported(self) -> None:
        rule = _approved_rule(
            "setup.subj.001",
            "setup",
            "Enter when the market feels strong and momentum looks clean",
        )
        series = _make_series([100, 101, 102])
        result = DeterministicStrategyEngine().evaluate(
            rules=[rule], market_data=series, config=_config()
        )
        assert len(result.unsupported_rules) == 1
        assert result.unsupported_rules[0].rule_id == "setup.subj.001"
        assert result.unsupported_rules[0].mapping_status == "unsupported"


class TestSignalEvaluationAndIndicators:
    def test_breakout_entry_sl_tp_and_no_trade_filter(self) -> None:
        entry_rule = _approved_rule(
            "entry.brk.001",
            "entry",
            "Breakout above 3-bar high",
            version="0.2.0",
            conditions=[
                RuleCondition(
                    condition_text="lookback 3",
                    parameter_name="lookback_period",
                    parameter_value="3",
                    is_exact=True,
                )
            ],
        )
        sl_rule = _approved_rule(
            "sl.pct.001",
            "stop_loss",
            "Stop loss 2%",
            conditions=[
                RuleCondition(
                    condition_text="sl 2%",
                    parameter_name="stop_loss_pct",
                    parameter_value="2.0",
                    is_exact=True,
                )
            ],
        )
        tp_rule = _approved_rule(
            "tp.rr.001",
            "take_profit",
            "Take profit 2R",
            conditions=[
                RuleCondition(
                    condition_text="rr 2.0",
                    parameter_name="risk_reward_ratio",
                    parameter_value="2.0",
                    is_exact=True,
                )
            ],
        )
        vol_filter = _approved_rule(
            "filter.vol.001",
            "no_trade",
            "Avoid low volume",
            conditions=[
                RuleCondition(
                    condition_text="min_volume 500",
                    parameter_name="min_volume",
                    parameter_value="500",
                    is_exact=True,
                )
            ],
        )
        # Candle 3 breaks above prior 3 highs (101, 102, 103); Candle 4 has low volume -> no_trade
        series = _make_series(
            [100.0, 101.0, 102.0, 110.0, 115.0],
            volumes=[1000.0, 1000.0, 1000.0, 1000.0, 100.0],
        )
        result = DeterministicStrategyEngine().evaluate(
            rules=[entry_rule, sl_rule, tp_rule, vol_filter],
            market_data=series,
            config=_config(),
        )
        assert result.signals[3].action == "enter_long"
        assert result.signals[3].stop_loss_price == pytest.approx(110.0 * 0.98)
        assert result.signals[3].take_profit_price == pytest.approx(110.0 + (110.0 * 0.02) * 2.0)
        assert result.signals[3].rule_versions["entry.brk.001"] == "0.2.0"
        assert "prior_high_3" in result.signals[3].indicator_snapshot
        # Indicators not required by any approved rule are NOT computed:
        assert "rsi_14" not in result.signals[3].indicator_snapshot

        assert result.signals[4].action == "no_trade"
        assert any("filter.vol.001" in r for r in result.signals[4].rejected_reasons)

    def test_causal_indicators_match_expected(self) -> None:
        assert compute_sma([10.0, 20.0, 30.0], 3) == pytest.approx(20.0)
        assert compute_sma([10.0, 20.0], 3) is None
        assert compute_ema([10.0, 10.0, 10.0], 3) == pytest.approx(10.0)
        assert compute_rsi([10.0, 11.0, 12.0, 13.0], 3) == pytest.approx(100.0)


class TestLookaheadAndReproducibility:
    def test_no_lookahead_leakage_when_future_candles_mutated(self) -> None:
        rule = _approved_rule(
            "entry.ema.001",
            "entry",
            "EMA crossover long",
            conditions=[
                RuleCondition(
                    condition_text="fast",
                    parameter_name="fast_period",
                    parameter_value="2",
                ),
                RuleCondition(
                    condition_text="slow",
                    parameter_name="slow_period",
                    parameter_value="4",
                ),
            ],
        )
        prefix = _make_series([100.0, 99.0, 98.0, 102.0, 105.0])
        full_normal = _make_series([100.0, 99.0, 98.0, 102.0, 105.0, 106.0, 107.0])
        full_shock = _make_series([100.0, 99.0, 98.0, 102.0, 105.0, 5000.0, 2.0])

        engine = DeterministicStrategyEngine()
        cfg = _config()
        res_prefix = engine.evaluate(rules=[rule], market_data=prefix, config=cfg)
        res_normal = engine.evaluate(rules=[rule], market_data=full_normal, config=cfg)
        res_shock = engine.evaluate(rules=[rule], market_data=full_shock, config=cfg)

        for i in range(5):
            assert res_prefix.signals[i].model_dump() == res_normal.signals[i].model_dump()
            assert res_prefix.signals[i].model_dump() == res_shock.signals[i].model_dump()

    def test_identical_inputs_produce_identical_signals(self) -> None:
        rule = _approved_rule(
            "entry.brk.001",
            "entry",
            "Breakout",
            conditions=[
                RuleCondition(
                    condition_text="lookback",
                    parameter_name="lookback_period",
                    parameter_value="2",
                )
            ],
        )
        series = _make_series([100.0, 101.0, 105.0, 104.0])
        cfg = _config()
        engine = DeterministicStrategyEngine()

        run1 = engine.evaluate(rules=[rule], market_data=series, config=cfg)
        run2 = engine.evaluate(rules=[rule], market_data=series, config=cfg)

        assert run1.run_id == run2.run_id
        assert [s.model_dump() for s in run1.signals] == [s.model_dump() for s in run2.signals]

    def test_ema_crossover_fires_only_on_crossing_bar(self) -> None:
        rule = _approved_rule(
            "entry.ema.cross",
            "entry",
            "EMA crossover long",
            conditions=[
                RuleCondition(
                    condition_text="fast",
                    parameter_name="fast_period",
                    parameter_value="2",
                ),
                RuleCondition(
                    condition_text="slow",
                    parameter_name="slow_period",
                    parameter_value="4",
                ),
            ],
        )
        # Drops first so fast <= slow, then rises sharply at idx 4 and stays above at idx 5, 6
        series = _make_series([100.0, 98.0, 96.0, 95.0, 110.0, 112.0, 114.0])
        res = DeterministicStrategyEngine().evaluate(
            rules=[rule], market_data=series, config=_config()
        )
        actions = [s.action for s in res.signals]
        assert actions.count("enter_long") == 1
        assert actions[4] == "enter_long"
        assert actions[5] == "hold"

    def test_or_entry_group_triggers_when_either_rule_passes(self) -> None:
        rule_a = _approved_rule(
            "entry.rsi.or",
            "entry",
            "RSI below 30",
            conditions=[
                RuleCondition(
                    condition_text="rsi_p",
                    parameter_name="rsi_period",
                    parameter_value="3",
                ),
                RuleCondition(
                    condition_text="rsi_t",
                    parameter_name="rsi_threshold",
                    parameter_value="30",
                ),
            ],
        ).model_copy(update={"condition_group": "triggers", "group_operator": "OR"})
        rule_b = _approved_rule(
            "entry.brk.or",
            "entry",
            "Breakout",
            conditions=[
                RuleCondition(
                    condition_text="lb",
                    parameter_name="lookback_period",
                    parameter_value="2",
                ),
            ],
        ).model_copy(update={"condition_group": "triggers", "group_operator": "OR"})
        series = _make_series([100.0, 101.0, 105.0])
        res = DeterministicStrategyEngine().evaluate(
            rules=[rule_a, rule_b], market_data=series, config=_config()
        )
        assert res.signals[2].action == "enter_long"

    def test_candle_open_timing_ignores_current_candle_hlc(self) -> None:
        rule = _approved_rule(
            "entry.brk.open",
            "entry",
            "Breakout",
            conditions=[
                RuleCondition(
                    condition_text="lb",
                    parameter_name="lookback_period",
                    parameter_value="2",
                ),
            ],
        )
        s_base = _make_series([100.0, 101.0, 105.0, 106.0])
        s_mut = _make_series([100.0, 101.0, 105.0, 106.0])
        # Mutate current candle (idx 3) high/low/close drastically
        s_mut.candles[3] = s_mut.candles[3].model_copy(
            update={"high": 9999.0, "low": 1.0, "close": 50.0}
        )
        cfg = _config().model_copy(update={"signal_timing": "candle_open"})
        r_base = DeterministicStrategyEngine().evaluate(
            rules=[rule], market_data=s_base, config=cfg
        )
        r_mut = DeterministicStrategyEngine().evaluate(
            rules=[rule], market_data=s_mut, config=cfg
        )
        assert r_base.signals[0].action == "hold"
        assert r_base.signals[3].action == r_mut.signals[3].action
        assert r_base.signals[3].price == r_mut.signals[3].price

    def test_mixed_and_or_in_rule_group_rejected(self) -> None:
        r1 = _approved_rule(
            "entry.a",
            "entry",
            "Breakout",
            conditions=[
                RuleCondition(
                    condition_text="lb", parameter_name="lookback_period", parameter_value="2"
                )
            ],
        ).model_copy(update={"condition_group": "g1", "group_operator": "AND"})
        r2 = _approved_rule(
            "entry.b",
            "entry",
            "RSI below 30",
            conditions=[
                RuleCondition(
                    condition_text="rp", parameter_name="rsi_period", parameter_value="3"
                ),
                RuleCondition(
                    condition_text="rt", parameter_name="rsi_threshold", parameter_value="30"
                ),
            ],
        ).model_copy(update={"condition_group": "g1", "group_operator": "OR"})
        series = _make_series([100.0, 101.0, 105.0])
        with pytest.raises(StrategyEngineError, match="Conflicting group_operator"):
            DeterministicStrategyEngine().evaluate(
                rules=[r1, r2], market_data=series, config=_config()
            )

    def test_run_id_and_signal_id_sensitivity_and_exchange_validation(self) -> None:
        rule = _approved_rule(
            "entry.brk.meta",
            "entry",
            "Breakout",
            conditions=[
                RuleCondition(
                    condition_text="lb", parameter_name="lookback_period", parameter_value="2"
                )
            ],
        )
        s1 = _make_series([100.0, 101.0, 105.0])
        s_other_asset = s1.model_copy(update={"asset": "ETHUSDT"})
        s_other_tf = s1.model_copy(update={"timeframe": "4h"})
        s_other_ex = s1.model_copy(update={"exchange": "bybit"})
        s_diff_price = _make_series([100.0, 101.0, 106.0])

        eng = DeterministicStrategyEngine()
        r_base = eng.evaluate(rules=[rule], market_data=s1, config=_config())
        r_asset = eng.evaluate(
            rules=[rule],
            market_data=s_other_asset,
            config=_config().model_copy(update={"asset": "ETHUSDT"}),
        )
        r_tf = eng.evaluate(
            rules=[rule],
            market_data=s_other_tf,
            config=_config().model_copy(update={"timeframe": "4h"}),
        )
        r_ex = eng.evaluate(
            rules=[rule],
            market_data=s_other_ex,
            config=_config().model_copy(update={"exchange": "bybit"}),
        )
        r_price = eng.evaluate(rules=[rule], market_data=s_diff_price, config=_config())

        assert len({r_base.run_id, r_asset.run_id, r_tf.run_id, r_ex.run_id}) == 4
        # Signal ID changes when market price changes on the triggered bar
        assert r_base.signals[2].signal_id != r_price.signals[2].signal_id

        # Mismatched exchange rejected
        with pytest.raises(StrategyEngineError, match="exchange"):
            eng.evaluate(
                rules=[rule],
                market_data=s_other_ex,
                config=_config().model_copy(update={"exchange": "binance"}),
            )


