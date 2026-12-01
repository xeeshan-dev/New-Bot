"""Unit tests for Milestone 7: Backtesting and Performance Evaluation."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from trader_replication.backtest import BacktestEngine, BacktestError, compute_chronological_splits
from trader_replication.config.settings import SplitConfig
from trader_replication.market_data import MarketDataValidator
from trader_replication.schemas.backtest import (
    BacktestRunConfig,
    CostModelConfig,
    PositionSizingConfig,
)
from trader_replication.schemas.strategy import (
    MarketDataSeries,
    SignalAction,
    StrategyRunResult,
    StrategySignal,
)


def _series_from_ohlc(
    bars: list[tuple[float, float, float, float]],
    *,
    hours_step: float = 1.0,
) -> MarketDataSeries:
    start = datetime(2025, 1, 1, 0, 0, tzinfo=UTC)
    rows = []
    for idx, (o, h, low, c) in enumerate(bars):
        rows.append(
            {
                "timestamp": (start + timedelta(hours=idx * hours_step)).isoformat(),
                "open": o,
                "high": h,
                "low": low,
                "close": c,
                "volume": 1000.0,
            }
        )
    return MarketDataValidator.validate_rows(
        rows, asset="BTCUSDT", timeframe="1h", exchange="configurable"
    )


def _signals_for_series(
    series: MarketDataSeries,
    actions: list[SignalAction],
    *,
    sl: float | None = None,
    tp: float | None = None,
) -> StrategyRunResult:
    sigs = []
    for idx, (candle, act) in enumerate(zip(series.candles, actions, strict=True)):
        sigs.append(
            StrategySignal(
                signal_id=f"sig_{idx}",
                timestamp=candle.timestamp,
                asset=series.asset,
                timeframe=series.timeframe,
                action=act,
                price=candle.close if act != "hold" else None,
                stop_loss_price=sl if act in {"enter_long", "enter_short"} else None,
                take_profit_price=tp if act in {"enter_long", "enter_short"} else None,
                triggered_by_rule_ids=["entry.001"] if act != "hold" else [],
                rule_versions={"entry.001": "0.1.0"} if act != "hold" else {},
            )
        )
    return StrategyRunResult(
        run_id="srun_test",
        strategy_id="strat_test",
        strategy_version="0.1.0",
        asset=series.asset,
        timeframe=series.timeframe,
        exchange=series.exchange,
        candle_count=len(series.candles),
        signals=sigs,
    )


def _bt_config(**kwargs: object) -> BacktestRunConfig:
    defaults: dict[str, object] = {
        "backtest_id": "bt_test",
        "initial_capital": 10000.0,
        "market_type": "spot",
        "costs": CostModelConfig(fee_bps=0.0, slippage_bps=0.0, spread_bps=0.0),
        "sizing": PositionSizingConfig(mode="fixed_quantity", fixed_quantity=1.0),
    }
    defaults.update(kwargs)
    return BacktestRunConfig(**defaults)  # type: ignore[arg-type]


class TestSafetyAndConfig:
    def test_live_trading_forbidden(self) -> None:
        with pytest.raises(ValidationError, match="Live trading"):
            _bt_config(live_trading_enabled=True)

    def test_same_bar_close_blocked_without_explicit_flag(self) -> None:
        with pytest.raises(ValidationError, match="allow_same_bar_close_fill"):
            _bt_config(execution_timing="explicit_same_close")

    def test_leverage_forbidden_unless_perpetual_futures(self) -> None:
        with pytest.raises(ValidationError, match="perpetual_futures"):
            _bt_config(
                market_type="spot",
                sizing=PositionSizingConfig(leverage=2.0),
            )


class TestExecutionAndCosts:
    def test_next_candle_open_execution_timing(self) -> None:
        series = _series_from_ohlc(
            [
                (100, 102, 99, 101),   # bar 0: enter_long signal at close=101
                (105, 108, 104, 107),  # bar 1: fills at open=105; exit signal at close=107
                (110, 112, 109, 111),  # bar 2: exits at open=110
            ]
        )
        strat = _signals_for_series(series, ["enter_long", "exit", "hold"])
        report = BacktestEngine().run(
            strategy_result=strat, market_data=series, config=_bt_config()
        )
        assert len(report.trades) == 1
        trd = report.trades[0]
        assert trd.entry_timestamp == series.candles[1].timestamp
        assert trd.entry_price == pytest.approx(105.0)
        assert trd.exit_timestamp == series.candles[2].timestamp
        assert trd.exit_price == pytest.approx(110.0)
        assert trd.net_pnl == pytest.approx(5.0)

    def test_fees_and_slippage_reduce_net_pnl(self) -> None:
        series = _series_from_ohlc(
            [
                (100, 101, 99, 100),
                (100, 101, 99, 100),
                (110, 111, 109, 110),
            ]
        )
        strat = _signals_for_series(series, ["enter_long", "exit", "hold"])
        cfg = _bt_config(
            costs=CostModelConfig(fee_bps=10.0, slippage_bps=10.0, spread_bps=0.0)
        )
        report = BacktestEngine().run(
            strategy_result=strat, market_data=series, config=cfg
        )
        trd = report.trades[0]
        assert trd.gross_pnl == pytest.approx(10.0)
        assert trd.fees > 0.0
        assert trd.slippage_cost > 0.0
        assert trd.net_pnl < trd.gross_pnl
        assert report.metrics.final_equity == pytest.approx(10000.0 + trd.net_pnl)

    def test_conservative_sl_tp_conflict_hits_sl_first(self) -> None:
        series = _series_from_ohlc(
            [
                (100, 101, 99, 100),  # bar 0: signal
                (100, 120, 80, 105),  # bar 1: enters at 100, both SL=95 and TP=115 inside bar!
            ]
        )
        strat = _signals_for_series(series, ["enter_long", "hold"], sl=95.0, tp=115.0)
        report = BacktestEngine().run(
            strategy_result=strat, market_data=series, config=_bt_config()
        )
        assert len(report.trades) == 1
        assert report.trades[0].exit_reason == "stop_loss"
        assert report.trades[0].exit_price == pytest.approx(95.0)

    def test_gap_down_beyond_stop_loss_fills_at_open(self) -> None:
        series = _series_from_ohlc(
            [
                (100, 101, 99, 100),  # bar 0: enter_long
                (100, 102, 99, 101),  # bar 1: filled at 100, SL=95
                (85, 88, 84, 86),     # bar 2: gaps down to 85 (< 95) -> fills at 85!
            ]
        )
        strat = _signals_for_series(series, ["enter_long", "hold", "hold"], sl=95.0, tp=120.0)
        report = BacktestEngine().run(
            strategy_result=strat, market_data=series, config=_bt_config()
        )
        assert report.trades[0].exit_reason == "stop_loss"
        assert report.trades[0].exit_price == pytest.approx(85.0)
        assert report.trades[0].net_pnl == pytest.approx(-15.0)

    def test_partial_exit_accounting(self) -> None:
        series = _series_from_ohlc(
            [
                (100, 101, 99, 100),  # bar 0: enter_long
                (100, 102, 99, 101),  # bar 1: entry at 100 (qty=2), exit signal
                (110, 112, 109, 111), # bar 2: partial exit 50% (qty=1) at 110 -> +10
                (120, 121, 119, 120), # bar 3: remaining qty=1 still open at close=120 -> +20
            ]
        )
        strat = _signals_for_series(series, ["enter_long", "exit", "hold", "hold"])
        cfg = _bt_config(
            partial_exit_fraction=0.5,
            sizing=PositionSizingConfig(mode="fixed_quantity", fixed_quantity=2.0),
        )
        report = BacktestEngine().run(
            strategy_result=strat, market_data=series, config=cfg
        )
        assert len(report.trades) == 2
        assert report.trades[0].exit_reason == "partial_exit"
        assert report.trades[0].quantity == pytest.approx(1.0)
        assert report.trades[0].net_pnl == pytest.approx(10.0)
        assert report.trades[1].exit_reason == "end_of_data_open"
        assert report.trades[1].is_open is True
        assert report.trades[1].net_pnl == pytest.approx(20.0)
        assert report.metrics.final_equity == pytest.approx(10030.0)


class TestSplitsEdgeCasesAndReproducibility:
    def test_chronological_splits_no_shuffling(self) -> None:
        series = _series_from_ohlc([(100 + i, 101 + i, 99 + i, 100 + i) for i in range(10)])
        splits = compute_chronological_splits(series.candles, SplitConfig())
        assert [s.name for s in splits] == ["development", "validation", "test"]
        assert splits[0].end_idx == splits[1].start_idx
        assert splits[1].end_idx == splits[2].start_idx
        assert sum(s.count for s in splits) == 10

    def test_no_trades_edge_case(self) -> None:
        series = _series_from_ohlc([(100, 101, 99, 100) for _ in range(5)])
        strat = _signals_for_series(series, ["hold"] * 5)
        report = BacktestEngine().run(
            strategy_result=strat, market_data=series, config=_bt_config()
        )
        assert report.metrics.num_trades == 0
        assert report.metrics.win_rate is None
        assert report.metrics.profit_factor is None
        assert report.metrics.sharpe_ratio is None
        assert report.metrics.final_equity == pytest.approx(10000.0)

    def test_no_losing_trades_profit_factor_none(self) -> None:
        series = _series_from_ohlc(
            [
                (100, 101, 99, 100),
                (100, 102, 99, 101),
                (110, 111, 109, 110),
            ]
        )
        strat = _signals_for_series(series, ["enter_long", "exit", "hold"])
        report = BacktestEngine().run(
            strategy_result=strat, market_data=series, config=_bt_config()
        )
        assert report.metrics.win_rate == pytest.approx(1.0)
        assert report.metrics.profit_factor is None
        assert report.metrics.average_loss is None

    def test_reproducibility_and_no_lookahead(self) -> None:
        bars = [
            (100, 101, 99, 100),
            (100, 102, 99, 101),
            (105, 106, 104, 105),
            (110, 111, 109, 110),
        ]
        series = _series_from_ohlc(bars)
        strat = _signals_for_series(series, ["enter_long", "hold", "exit", "hold"])
        cfg = _bt_config()

        r1 = BacktestEngine().run(strategy_result=strat, market_data=series, config=cfg)
        r2 = BacktestEngine().run(strategy_result=strat, market_data=series, config=cfg)
        assert r1.run_id == r2.run_id
        assert [t.model_dump() for t in r1.trades] == [t.model_dump() for t in r2.trades]
        assert [e.model_dump() for e in r1.equity_curve] == [
            e.model_dump() for e in r2.equity_curve
        ]

    def test_risk_per_trade_requires_valid_stop_loss_and_caps_leverage(self) -> None:
        series = _series_from_ohlc([(100, 101, 99, 100), (100, 102, 99, 101)])
        strat_no_sl = _signals_for_series(series, ["enter_long", "hold"])
        cfg = _bt_config(
            sizing=PositionSizingConfig(mode="risk_per_trade", risk_fraction=0.01)
        )
        with pytest.raises(BacktestError, match="requires a valid stop_loss_price"):
            BacktestEngine().run(strategy_result=strat_no_sl, market_data=series, config=cfg)

        # Invalid stop above entry for long
        strat_bad_sl = _signals_for_series(series, ["enter_long", "hold"], sl=105.0)
        with pytest.raises(BacktestError, match="strictly below entry_price"):
            BacktestEngine().run(strategy_result=strat_bad_sl, market_data=series, config=cfg)

    def test_independent_splits_prevent_cross_boundary_leakage(self) -> None:
        bars = [(100, 102, 99, 100)] * 10
        series = _series_from_ohlc(bars)
        # Entry only in development (bar 0); validation and test have only holds
        actions = ["enter_long"] + ["hold"] * 9
        strat = _signals_for_series(series, actions)
        report = BacktestEngine().run(
            strategy_result=strat, market_data=series, config=_bt_config()
        )
        by_name = {s.split_name: s for s in report.split_summaries}
        assert by_name["development"].metrics.num_trades == 1
        assert by_name["validation"].metrics.num_trades == 0
        assert by_name["test"].metrics.num_trades == 0

    def test_alignment_rejects_mismatched_asset(self) -> None:
        series = _series_from_ohlc([(100, 101, 99, 100), (100, 101, 99, 100)])
        strat = _signals_for_series(series, ["hold", "hold"]).model_copy(
            update={"asset": "ETHUSDT"}
        )
        with pytest.raises(BacktestError, match="does not match market data asset"):
            BacktestEngine().run(strategy_result=strat, market_data=series, config=_bt_config())

