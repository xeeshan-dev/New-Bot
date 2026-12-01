"""Unit tests for Milestone 8: Video Trade Matching, Paper Trading, Discrepancy Reporting."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from trader_replication.backtest import BacktestEngine
from trader_replication.matching import (
    DiscrepancyReporter,
    PaperTradingEngine,
    PaperTradingError,
    TradeMatchingService,
)
from trader_replication.schemas.backtest import (
    BacktestReport,
    BacktestRunConfig,
    CostModelConfig,
    PerformanceMetrics,
    PositionSizingConfig,
)
from trader_replication.schemas.events import TradeEvent
from trader_replication.schemas.matching import (
    MatchingConfig,
    MatchingTolerances,
    PaperTradingConfig,
)
from trader_replication.schemas.strategy import (
    MarketCandle,
    MarketDataSeries,
    StrategyRunResult,
    StrategySignal,
)

_ANCHOR = datetime(2025, 1, 1, tzinfo=UTC)


def _ts(offset_seconds: float) -> datetime:
    return _ANCHOR + timedelta(seconds=offset_seconds)


def _make_event(
    event_id: str,
    *,
    ts_sec: float = 1000.0,
    asset: str = "BTCUSDT",
    side: str = "long",
    price: float | None = 100.0,
    review_status: str = "accepted",
    context_kind: str = "live_trade",
    is_live_trade: str = "yes",
    event_type: str = "entry_executed",
    stop_loss: float | None = None,
    take_profit: float | None = None,
) -> TradeEvent:
    return TradeEvent(
        event_id=event_id,
        video_id="vid_001",
        timestamp_seconds=ts_sec,
        event_type=event_type,  # type: ignore[arg-type]
        asset=asset,
        side=side,  # type: ignore[arg-type]
        price=price,
        stop_loss=stop_loss,
        take_profit=take_profit,
        context_kind=context_kind,  # type: ignore[arg-type]
        is_live_trade=is_live_trade,  # type: ignore[arg-type]
        review_status=review_status,  # type: ignore[arg-type]
        evidence_ids=[f"ev_{event_id}"],
    )


def _make_signal(
    signal_id: str,
    *,
    ts_sec: float = 1000.0,
    action: str = "enter_long",
    price: float | None = 100.0,
    sl: float | None = None,
    tp: float | None = None,
) -> StrategySignal:
    return StrategySignal(
        signal_id=signal_id,
        timestamp=_ts(ts_sec),
        asset="BTCUSDT",
        timeframe="15m",
        action=action,  # type: ignore[arg-type]
        price=price,
        stop_loss_price=sl,
        take_profit_price=tp,
        triggered_by_rule_ids=["rule_1"],
        rule_versions={"rule_1": "1.0.0"},
    )


def _make_series(closes: list[float], step_seconds: int = 900) -> MarketDataSeries:
    base = datetime(2025, 1, 1, tzinfo=UTC)
    candles = []
    for i, c in enumerate(closes):
        candles.append(
            MarketCandle(
                timestamp=base + timedelta(seconds=i * step_seconds),
                open=c,
                high=c + 5.0,
                low=max(0.5, c - 5.0),
                close=c,
                volume=100.0,
            )
        )
    return MarketDataSeries(asset="BTCUSDT", timeframe="15m", candles=candles)


# ---------------------------------------------------------------------------
# Safety invariants
# ---------------------------------------------------------------------------


def test_safety_forbids_live_trading() -> None:
    with pytest.raises(ValidationError):
        MatchingConfig(
            matching_id="m1",
            strategy_version="0.1.0",
            live_trading_enabled=True,
        )
    with pytest.raises(ValidationError):
        PaperTradingConfig(
            session_id="p1",
            live_trading_enabled=True,
        )


# ---------------------------------------------------------------------------
# Video Trade Matching
# ---------------------------------------------------------------------------


def test_matching_classifications_matched_missed_extra_unmatchable() -> None:
    events = [
        _make_event("e_match", ts_sec=1000.0, side="long", price=100.0, stop_loss=95.0),
        _make_event("e_miss", ts_sec=5000.0, side="short", price=200.0),
        _make_event("e_unrev", ts_sec=1000.0, review_status="unreviewed"),
        _make_event("e_hypo", ts_sec=1000.0, context_kind="hypothetical_example"),
    ]
    signals = [
        _make_signal("s_match", ts_sec=1050.0, action="enter_long", price=100.5, sl=95.5),
        _make_signal("s_extra", ts_sec=9000.0, action="enter_short", price=150.0),
    ]
    cfg = MatchingConfig(
        matching_id="m_test",
        strategy_version="0.1.0",
        video_start_market_timestamp=_ANCHOR,
        tolerances=MatchingTolerances(
            timestamp_tolerance_seconds=120.0,
            price_tolerance_pct=1.0,
        ),
    )
    report = TradeMatchingService().match(
        reference_events=events, strategy_signals=signals, config=cfg
    )
    assert report.matched_count == 1
    assert report.missed_count == 1
    assert report.unmatchable_count == 2
    assert report.extra_count == 1
    assert report.rule_versions == {"rule_1": "1.0.0"}

    matched = next(r for r in report.match_results if r.event_id == "e_match")
    assert matched.signal_id == "s_match"
    assert matched.detail is not None
    assert matched.detail.entry_timestamp_error_seconds == pytest.approx(50.0)
    assert matched.detail.entry_price_error_pct == pytest.approx(0.5)
    assert matched.detail.direction_agrees is True
    assert matched.detail.stop_loss_agrees is True
    assert matched.evidence_ids == ["ev_e_match"]


def test_matching_one_to_one_prevents_duplicate_signal_use() -> None:
    events = [
        _make_event("e1", ts_sec=1000.0, side="long", price=100.0),
        _make_event("e2", ts_sec=1010.0, side="long", price=100.0),
    ]
    signals = [
        _make_signal("s1", ts_sec=1005.0, action="enter_long", price=100.0),
    ]
    cfg = MatchingConfig(
        matching_id="m_1to1",
        strategy_version="0.1.0",
        video_start_market_timestamp=_ANCHOR,
        tolerances=MatchingTolerances(timestamp_tolerance_seconds=60.0),
    )
    report = TradeMatchingService().match(
        reference_events=events, strategy_signals=signals, config=cfg
    )
    assert report.matched_count == 1
    assert report.missed_count == 1
    assert report.extra_count == 0


def test_matching_tolerance_boundaries_and_ambiguous_events() -> None:
    events = [
        _make_event("e_price_out", ts_sec=1000.0, side="long", price=100.0),
        _make_event("e_unknown_side", ts_sec=1000.0, side="unknown", price=100.0),
        _make_event("e_no_price", ts_sec=2000.0, side="long", price=None),
    ]
    signals = [
        _make_signal("s1", ts_sec=1000.0, action="enter_long", price=105.0),
        _make_signal("s2", ts_sec=2000.0, action="enter_long", price=100.0),
    ]
    cfg = MatchingConfig(
        matching_id="m_tol",
        strategy_version="0.1.0",
        video_start_market_timestamp=_ANCHOR,
        tolerances=MatchingTolerances(
            timestamp_tolerance_seconds=60.0,
            price_tolerance_pct=1.0,
            direction_must_agree=True,
            require_price_for_match=True,
        ),
    )
    report = TradeMatchingService().match(
        reference_events=events, strategy_signals=signals, config=cfg
    )
    by_id = {r.event_id: r for r in report.match_results}
    assert by_id["e_price_out"].classification == "missed"
    assert by_id["e_unknown_side"].classification == "unmatchable"
    assert by_id["e_no_price"].classification == "unmatchable"


# ---------------------------------------------------------------------------
# Paper Trading
# ---------------------------------------------------------------------------


def test_paper_trading_fills_fees_slippage_and_accounting() -> None:
    series = _make_series([100.0, 100.0, 120.0, 120.0])
    signals = [
        StrategySignal(
            signal_id="sig_0",
            timestamp=series.candles[0].timestamp,
            asset="BTCUSDT",
            timeframe="15m",
            action="enter_long",
            price=100.0,
        ),
        StrategySignal(
            signal_id="sig_1",
            timestamp=series.candles[1].timestamp,
            asset="BTCUSDT",
            timeframe="15m",
            action="hold",
        ),
        StrategySignal(
            signal_id="sig_2",
            timestamp=series.candles[2].timestamp,
            asset="BTCUSDT",
            timeframe="15m",
            action="exit",
            price=120.0,
        ),
        StrategySignal(
            signal_id="sig_3",
            timestamp=series.candles[3].timestamp,
            asset="BTCUSDT",
            timeframe="15m",
            action="hold",
        ),
    ]
    cfg = PaperTradingConfig(
        session_id="pt_1",
        initial_capital=10000.0,
        fee_bps=10.0,
        slippage_bps=5.0,
    )
    report = PaperTradingEngine().run(signals=signals, market_data=series, config=cfg)
    assert report.total_orders_filled == 2
    assert report.num_closed_trades == 1
    assert report.num_open_trades == 0
    assert report.trades[0].gross_pnl > 0.0
    assert report.trades[0].fees > 0.0
    assert report.trades[0].slippage_cost > 0.0
    assert report.final_equity > 10000.0
    assert len(report.portfolio_snapshots) == 4


def test_paper_trading_duplicate_signals_and_resume(tmp_path: Path) -> None:
    series = _make_series([100.0, 105.0, 110.0, 115.0])
    signals = [
        StrategySignal(
            signal_id="dup_sig",
            timestamp=series.candles[0].timestamp,
            asset="BTCUSDT",
            timeframe="15m",
            action="enter_long",
        ),
        StrategySignal(
            signal_id="dup_sig",
            timestamp=series.candles[1].timestamp,
            asset="BTCUSDT",
            timeframe="15m",
            action="enter_long",
        ),
        StrategySignal(
            signal_id="sig_hold_2",
            timestamp=series.candles[2].timestamp,
            asset="BTCUSDT",
            timeframe="15m",
            action="hold",
        ),
        StrategySignal(
            signal_id="sig_exit_3",
            timestamp=series.candles[3].timestamp,
            asset="BTCUSDT",
            timeframe="15m",
            action="exit",
        ),
    ]
    cfg = PaperTradingConfig(session_id="pt_resume", initial_capital=10000.0)
    ckpt = tmp_path / "state.json"

    # Run first 2 candles and checkpoint
    part1_series = MarketDataSeries(
        asset="BTCUSDT", timeframe="15m", candles=series.candles[:2]
    )
    r1 = PaperTradingEngine().run(
        signals=signals[:2],
        market_data=part1_series,
        config=cfg,
        checkpoint_path=ckpt,
    )
    assert r1.duplicate_signals_skipped == 1
    assert ckpt.exists()

    # Resume with full 4-candle series; first 2 candles skipped, state preserved
    loaded_state = PaperTradingEngine.load_state(ckpt)
    r2 = PaperTradingEngine().run(
        signals=signals,
        market_data=series,
        config=cfg,
        resume_state=loaded_state,
    )
    assert len(r2.portfolio_snapshots) == 4
    assert r2.duplicate_signals_skipped == 1
    assert r2.num_open_trades == 1


def test_paper_trading_empty_data_raises() -> None:
    empty = MarketDataSeries(asset="BTCUSDT", timeframe="15m", candles=[])
    cfg = PaperTradingConfig(session_id="pt_empty")
    with pytest.raises(PaperTradingError):
        PaperTradingEngine().run(signals=[], market_data=empty, config=cfg)


# ---------------------------------------------------------------------------
# Discrepancy Reporting
# ---------------------------------------------------------------------------


def test_discrepancy_report_generation() -> None:
    events = [_make_event("e_miss", ts_sec=5000.0)]
    m_cfg = MatchingConfig(matching_id="m_disc", strategy_version="0.1.0")
    m_rpt = TradeMatchingService().match(
        reference_events=events, strategy_signals=[], config=m_cfg
    )

    series = _make_series([100.0, 110.0])
    sigs = [
        _make_signal("s0", ts_sec=0.0, action="hold"),
        _make_signal("s1", ts_sec=900.0, action="hold"),
    ]
    p_rpt = PaperTradingEngine().run(
        signals=sigs,
        market_data=series,
        config=PaperTradingConfig(session_id="pt_disc"),
    )
    b_rpt = BacktestReport(
        run_id="br_1",
        backtest_config=BacktestRunConfig(backtest_id="bt_1"),
        strategy_id="strat_1",
        strategy_version="0.1.0",
        metrics=PerformanceMetrics(
            initial_capital=10000.0,
            final_equity=10200.0,
            total_return=200.0,
            net_return_pct=2.0,
            total_pnl=200.0,
            total_fees=0.0,
            total_slippage=0.0,
            num_trades=1,
            num_closed_trades=1,
            num_open_trades=0,
            max_drawdown=0.0,
            max_drawdown_pct=0.0,
            exposure_pct=50.0,
        ),
    )

    disc = DiscrepancyReporter().generate(
        matching_report=m_rpt,
        paper_report=p_rpt,
        backtest_report=b_rpt,
        strategy_version="0.1.0",
    )
    categories = {d.category for d in disc.discrepancies}
    assert "video_vs_strategy" in categories
    assert "backtest_vs_paper" in categories
    assert disc.total_warnings >= 2


# ---------------------------------------------------------------------------
# Focused validation tests (parity, determinism, exit unavailability, resume)
# ---------------------------------------------------------------------------


def test_matching_order_independence_and_competing_overlaps() -> None:
    # e1 at 1000s, e2 at 1050s; s1 at 1005s (closest to e1), s2 at 1048s (closest to e2)
    e1 = _make_event("e1", ts_sec=1000.0, side="long", price=100.0)
    e2 = _make_event("e2", ts_sec=1050.0, side="long", price=100.0)
    s1 = _make_signal("s1", ts_sec=1005.0, action="enter_long", price=100.0)
    s2 = _make_signal("s2", ts_sec=1048.0, action="enter_long", price=100.0)

    cfg = MatchingConfig(
        matching_id="m_order",
        strategy_version="0.1.0",
        video_start_market_timestamp=_ANCHOR,
        tolerances=MatchingTolerances(timestamp_tolerance_seconds=100.0),
    )
    r_fwd = TradeMatchingService().match(
        reference_events=[e1, e2], strategy_signals=[s1, s2], config=cfg
    )
    r_rev = TradeMatchingService().match(
        reference_events=[e2, e1], strategy_signals=[s2, s1], config=cfg
    )

    assert [r.event_id for r in r_fwd.match_results] == ["e1", "e2"]
    assert [r.signal_id for r in r_fwd.match_results] == ["s1", "s2"]
    assert [(r.event_id, r.signal_id) for r in r_fwd.match_results] == [
        (r.event_id, r.signal_id) for r in r_rev.match_results
    ]
    # Exit comparison must be explicitly marked unavailable
    for r in r_fwd.match_results:
        assert r.detail is not None
        assert r.detail.exit_comparison_status == "unavailable"
        assert r.detail.exit_timestamp_error_seconds is None
        assert r.detail.exit_price_error_pct is None


def test_paper_and_backtest_parity_with_shared_sizing_and_sl_tp() -> None:
    base = datetime(2025, 1, 1, tzinfo=UTC)
    candles = [
        MarketCandle(
            timestamp=base, open=100.0, high=102.0, low=98.0, close=100.0, volume=100.0
        ),
        MarketCandle(
            timestamp=base + timedelta(hours=1),
            open=100.0,
            high=110.0,  # both TP (108) and SL (95) hit on bar 1 -> conservative SL first
            low=94.0,
            close=105.0,
            volume=100.0,
        ),
        MarketCandle(
            timestamp=base + timedelta(hours=2),
            open=105.0,
            high=106.0,
            low=104.0,
            close=105.0,
            volume=100.0,
        ),
    ]
    series = MarketDataSeries(asset="BTCUSDT", timeframe="1h", candles=candles)
    signals = [
        StrategySignal(
            signal_id="sig_entry",
            timestamp=candles[0].timestamp,
            asset="BTCUSDT",
            timeframe="1h",
            action="enter_long",
            price=100.0,
            stop_loss_price=95.0,
            take_profit_price=108.0,
        ),
        StrategySignal(
            signal_id="sig_h1",
            timestamp=candles[1].timestamp,
            asset="BTCUSDT",
            timeframe="1h",
            action="hold",
        ),
        StrategySignal(
            signal_id="sig_h2",
            timestamp=candles[2].timestamp,
            asset="BTCUSDT",
            timeframe="1h",
            action="hold",
        ),
    ]
    sizing = PositionSizingConfig(mode="fixed_quantity", fixed_quantity=2.0)

    bt_report = BacktestEngine().run(
        strategy_result=StrategyRunResult(
            run_id="r1",
            strategy_id="s1",
            strategy_version="0.1.0",
            asset="BTCUSDT",
            timeframe="1h",
            exchange="configurable",
            candle_count=3,
            signals=signals,
        ),
        market_data=series,
        config=BacktestRunConfig(
            backtest_id="bt_par",
            initial_capital=10000.0,
            costs=CostModelConfig(fee_bps=10.0, slippage_bps=5.0, spread_bps=0.0),
            sizing=sizing,
        ),
    )
    pt_report = PaperTradingEngine().run(
        signals=signals,
        market_data=series,
        config=PaperTradingConfig(
            session_id="pt_par",
            initial_capital=10000.0,
            fee_bps=10.0,
            slippage_bps=5.0,
            spread_bps=0.0,
            sizing=sizing,
            strategy_version="0.1.0",
        ),
    )

    assert len(bt_report.trades) == 1
    assert len(pt_report.trades) == 1
    assert bt_report.trades[0].exit_reason == "stop_loss"
    assert pt_report.trades[0].exit_reason == "stop_loss"
    assert pt_report.trades[0].quantity == pytest.approx(bt_report.trades[0].quantity)
    assert pt_report.trades[0].net_pnl == pytest.approx(bt_report.trades[0].net_pnl)
    assert pt_report.final_equity == pytest.approx(bt_report.metrics.final_equity)


def test_discrepancy_flags_non_equivalent_sizing_and_configs() -> None:
    series = _make_series([100.0, 105.0])
    sigs = [
        _make_signal("s0", ts_sec=0.0, action="hold"),
        _make_signal("s1", ts_sec=900.0, action="hold"),
    ]
    p_rpt = PaperTradingEngine().run(
        signals=sigs,
        market_data=series,
        config=PaperTradingConfig(
            session_id="pt_ne",
            sizing=PositionSizingConfig(mode="fixed_quantity", fixed_quantity=5.0),
        ),
    )
    b_rpt = BacktestReport(
        run_id="br_ne",
        backtest_config=BacktestRunConfig(
            backtest_id="bt_ne",
            sizing=PositionSizingConfig(mode="fixed_fraction", fraction_of_equity=0.1),
        ),
        strategy_id="strat_1",
        strategy_version="0.1.0",
        metrics=PerformanceMetrics(
            initial_capital=10000.0,
            final_equity=10000.0,
            total_return=0.0,
            net_return_pct=0.0,
            total_pnl=0.0,
            total_fees=0.0,
            total_slippage=0.0,
            num_trades=0,
            num_closed_trades=0,
            num_open_trades=0,
            max_drawdown=0.0,
            max_drawdown_pct=0.0,
            exposure_pct=0.0,
        ),
    )
    disc = DiscrepancyReporter().generate(
        paper_report=p_rpt, backtest_report=b_rpt, strategy_version="0.1.0"
    )
    assert any(
        d.category == "backtest_vs_paper" and "non-equivalent" in d.description
        for d in disc.discrepancies
    )


def test_paper_trading_resume_idempotency(tmp_path: Path) -> None:
    series = _make_series([100.0, 105.0, 110.0])
    signals = [
        StrategySignal(
            signal_id="sig_0",
            timestamp=series.candles[0].timestamp,
            asset="BTCUSDT",
            timeframe="15m",
            action="enter_long",
        ),
        StrategySignal(
            signal_id="sig_1",
            timestamp=series.candles[1].timestamp,
            asset="BTCUSDT",
            timeframe="15m",
            action="hold",
        ),
        StrategySignal(
            signal_id="sig_2",
            timestamp=series.candles[2].timestamp,
            asset="BTCUSDT",
            timeframe="15m",
            action="hold",
        ),
    ]
    cfg = PaperTradingConfig(session_id="pt_idem", initial_capital=10000.0)
    ckpt = tmp_path / "idem_state.json"

    PaperTradingEngine().run(
        signals=signals, market_data=series, config=cfg, checkpoint_path=ckpt
    )
    state = PaperTradingEngine.load_state(ckpt)

    # Resuming on the exact same already-processed candles must be idempotent
    r_a = PaperTradingEngine().run(
        signals=signals, market_data=series, config=cfg, resume_state=state
    )
    r_b = PaperTradingEngine().run(
        signals=signals, market_data=series, config=cfg, resume_state=state
    )
    assert r_a.final_equity == pytest.approx(r_b.final_equity)
    assert len(r_a.orders) == len(r_b.orders) == 1
    assert len(r_a.portfolio_snapshots) == len(r_b.portfolio_snapshots) == 3


def test_matching_max_cardinality_bipartite_and_eligibility() -> None:
    # Event A (t=1000s) can match s1 (t=1005s, err=5s) or s2 (t=1060s, err=60s).
    # Event B (t=1015s) can match ONLY s1 (err=10s; |1060-1015|=45s > tol=40s? Let's use tol=65s:
    # A=1000, B=1030; s1=1010, s2=1060 with tol=60s ->
    # |A-s1|=10, |A-s2|=60; |B-s1|=20, |B-s2|=30 -> wait: make B=960, s1=1010, s2=1060, tol=65s:
    # B(960) can ONLY match s1(1010, err=50s <= 65s); |B-s2|=100s > 65s!
    # A(1000) can match s1(1010, err=10s) OR s2(1060, err=60s).
    # Greedy picks A->s1 leaving B unmatched (1 match); max-card picks B->s1 and A->s2 (2 matches)!
    e_a = _make_event("e_a", ts_sec=1000.0, side="long")
    e_b = _make_event("e_b", ts_sec=960.0, side="long")
    e_sl = _make_event("e_sl", ts_sec=1000.0, event_type="stop_loss_set", side="long")
    e_unc_ctx = _make_event("e_unc_ctx", ts_sec=1000.0, context_kind="uncertain")
    e_not_live = _make_event("e_not_live", ts_sec=1000.0, is_live_trade="uncertain")
    e_other_asset = _make_event("e_other", ts_sec=1000.0, asset="ETHUSDT")

    s1 = _make_signal("s1", ts_sec=1010.0, action="enter_long")
    s2 = _make_signal("s2", ts_sec=1060.0, action="enter_long")
    s_exit = _make_signal("s_exit", ts_sec=1000.0, action="exit")

    cfg = MatchingConfig(
        matching_id="m_bipartite",
        strategy_version="0.1.0",
        video_start_market_timestamp=_ANCHOR,
        target_asset="BTCUSDT",
        tolerances=MatchingTolerances(timestamp_tolerance_seconds=65.0),
    )
    report = TradeMatchingService().match(
        reference_events=[e_a, e_b, e_sl, e_unc_ctx, e_not_live, e_other_asset],
        strategy_signals=[s1, s2, s_exit],
        config=cfg,
    )
    assert report.matched_count == 2
    assert report.unmatchable_count == 4
    by_id = {r.event_id: r for r in report.match_results}
    assert by_id["e_b"].signal_id == "s1"
    assert by_id["e_a"].signal_id == "s2"


def test_matching_without_anchor_marks_all_unmatchable() -> None:
    events = [_make_event("e1", ts_sec=300.0)]
    signals = [_make_signal("s1", ts_sec=300.0)]
    cfg = MatchingConfig(matching_id="m_no_anchor", strategy_version="0.1.0")
    report = TradeMatchingService().match(
        reference_events=events, strategy_signals=signals, config=cfg
    )
    assert report.matched_count == 0
    assert report.unmatchable_count == 1
    assert report.warnings


def test_paper_trading_pending_signal_across_resume_and_open_costs(tmp_path: Path) -> None:
    series = _make_series([100.0, 105.0, 110.0])
    signals = [
        StrategySignal(
            signal_id="sig_hold_0",
            timestamp=series.candles[0].timestamp,
            asset="BTCUSDT",
            timeframe="15m",
            action="hold",
        ),
        StrategySignal(
            signal_id="sig_entry_1",
            timestamp=series.candles[1].timestamp,
            asset="BTCUSDT",
            timeframe="15m",
            action="enter_long",
        ),
        StrategySignal(
            signal_id="sig_hold_2",
            timestamp=series.candles[2].timestamp,
            asset="BTCUSDT",
            timeframe="15m",
            action="hold",
        ),
    ]
    cfg = PaperTradingConfig(
        session_id="pt_pending",
        initial_capital=10000.0,
        fee_bps=10.0,
        slippage_bps=5.0,
    )
    ckpt = tmp_path / "pending_state.json"

    # Part 1 ends on candle 1 which emits enter_long -> saved as pending_signal
    part1 = MarketDataSeries(asset="BTCUSDT", timeframe="15m", candles=series.candles[:2])
    PaperTradingEngine().run(
        signals=signals[:2], market_data=part1, config=cfg, checkpoint_path=ckpt
    )
    state = PaperTradingEngine.load_state(ckpt)
    assert state.pending_signal is not None
    assert state.pending_signal.signal_id == "sig_entry_1"

    # Part 2 resumes on full series -> candle 2 open fills pending_signal!
    r2 = PaperTradingEngine().run(
        signals=signals, market_data=series, config=cfg, resume_state=state
    )
    assert r2.total_orders_filled == 1
    assert r2.num_open_trades == 1
    open_trade = r2.trades[0]
    assert open_trade.is_open is True
    assert open_trade.fees > 0.0
    assert open_trade.slippage_cost > 0.0
    assert open_trade.net_pnl == pytest.approx(
        open_trade.gross_pnl - open_trade.fees - open_trade.funding_cost
    )


def test_candle_open_executes_at_current_open_vs_candle_close_at_next_open() -> None:
    series = _make_series([100.0, 110.0, 120.0])
    open_signals = [
        StrategySignal(
            signal_id="s_open_0",
            timestamp=series.candles[0].timestamp,
            asset="BTCUSDT",
            timeframe="15m",
            action="hold",
            signal_timing="candle_open",
        ),
        StrategySignal(
            signal_id="s_open_1",
            timestamp=series.candles[1].timestamp,
            asset="BTCUSDT",
            timeframe="15m",
            action="enter_long",
            signal_timing="candle_open",
            price=110.0,
        ),
        StrategySignal(
            signal_id="s_open_2",
            timestamp=series.candles[2].timestamp,
            asset="BTCUSDT",
            timeframe="15m",
            action="exit",
            signal_timing="candle_open",
            price=120.0,
        ),
    ]
    close_signals = [
        s.model_copy(update={"signal_timing": "candle_close"}) for s in open_signals
    ]

    bt_open = BacktestEngine().run(
        strategy_result=StrategyRunResult(
            run_id="r_open",
            strategy_id="s",
            strategy_version="0.1.0",
            asset="BTCUSDT",
            timeframe="15m",
            exchange="configurable",
            candle_count=3,
            signals=open_signals,
        ),
        market_data=series,
        config=BacktestRunConfig(backtest_id="bt_open", initial_capital=10000.0),
    )
    pt_open = PaperTradingEngine().run(
        signals=open_signals,
        market_data=series,
        config=PaperTradingConfig(session_id="pt_open", initial_capital=10000.0),
    )

    # candle_open at idx 1 executes at candle[1] open (110), exit at candle[2] open (120)
    assert len(bt_open.trades) == 1
    assert len(pt_open.trades) == 1
    assert bt_open.trades[0].entry_timestamp == series.candles[1].timestamp
    assert bt_open.trades[0].exit_timestamp == series.candles[2].timestamp
    assert pt_open.trades[0].entry_timestamp == series.candles[1].timestamp
    assert pt_open.trades[0].exit_timestamp == series.candles[2].timestamp

    # candle_close at idx 1 executes at candle[2] open (120), exit at idx 2 not filled
    bt_close = BacktestEngine().run(
        strategy_result=StrategyRunResult(
            run_id="r_close",
            strategy_id="s",
            strategy_version="0.1.0",
            asset="BTCUSDT",
            timeframe="15m",
            exchange="configurable",
            candle_count=3,
            signals=close_signals,
        ),
        market_data=series,
        config=BacktestRunConfig(backtest_id="bt_close", initial_capital=10000.0),
    )
    assert bt_close.trades[0].entry_timestamp == series.candles[2].timestamp
    assert bt_close.trades[0].is_open is True


def test_paper_resume_rejects_incompatible_execution_configs(tmp_path: Path) -> None:
    series = _make_series([100.0, 105.0])
    sigs = [
        _make_signal("s0", ts_sec=0.0, action="hold"),
        _make_signal("s1", ts_sec=900.0, action="hold"),
    ]
    base_cfg = PaperTradingConfig(session_id="pt_fp", initial_capital=10000.0, fee_bps=10.0)
    ckpt = tmp_path / "fp_state.json"
    PaperTradingEngine().run(
        signals=sigs, market_data=series, config=base_cfg, checkpoint_path=ckpt
    )
    state = PaperTradingEngine.load_state(ckpt)

    # Identical config succeeds
    PaperTradingEngine().run(
        signals=sigs, market_data=series, config=base_cfg, resume_state=state
    )

    # Changing fee, slippage, initial_capital, funding, or duplicate policy must fail
    for bad_cfg in [
        base_cfg.model_copy(update={"fee_bps": 20.0}),
        base_cfg.model_copy(update={"slippage_bps": 15.0}),
        base_cfg.model_copy(update={"initial_capital": 20000.0}),
        base_cfg.model_copy(update={"funding_rate_bps": 5.0}),
        base_cfg.model_copy(update={"allow_duplicate_signals": True}),
    ]:
        with pytest.raises(PaperTradingError, match="fingerprint"):
            PaperTradingEngine().run(
                signals=sigs, market_data=series, config=bad_cfg, resume_state=state
            )

    # Legacy state without config_fingerprint must be rejected
    legacy_state = state.model_copy(update={"config_fingerprint": None})
    with pytest.raises(PaperTradingError, match="missing config_fingerprint"):
        PaperTradingEngine().run(
            signals=sigs, market_data=series, config=base_cfg, resume_state=legacy_state
        )

    # Resuming with a different exchange must be rejected
    bybit_series = series.model_copy(update={"exchange": "bybit"})
    with pytest.raises(PaperTradingError, match="exchange"):
        PaperTradingEngine().run(
            signals=sigs, market_data=bybit_series, config=base_cfg, resume_state=state
        )

    # Legacy state without exchange metadata must be rejected
    legacy_no_ex = state.model_copy(update={"exchange": None})
    with pytest.raises(PaperTradingError, match="missing exchange"):
        PaperTradingEngine().run(
            signals=sigs, market_data=series, config=base_cfg, resume_state=legacy_no_ex
        )


def test_paper_trading_rejects_mismatched_signal_timeframe() -> None:
    series = _make_series([100.0, 105.0])
    bad_sigs = [
        _make_signal("s0", ts_sec=0.0, action="hold").model_copy(update={"timeframe": "1h"}),
        _make_signal("s1", ts_sec=900.0, action="hold"),
    ]
    with pytest.raises(PaperTradingError, match="Signal timeframe mismatch"):
        PaperTradingEngine().run(
            signals=bad_sigs,
            market_data=series,
            config=PaperTradingConfig(session_id="pt_tf"),
        )


def test_matching_report_id_content_sensitivity() -> None:
    e1 = _make_event("e1", ts_sec=1000.0, price=100.0)
    s1 = _make_signal("s1", ts_sec=1000.0, price=100.0)
    cfg = MatchingConfig(
        matching_id="m_fp",
        strategy_version="0.1.0",
        video_start_market_timestamp=_ANCHOR,
    )
    svc = TradeMatchingService()
    r1 = svc.match(reference_events=[e1], strategy_signals=[s1], config=cfg)
    r1_dup = svc.match(reference_events=[e1], strategy_signals=[s1], config=cfg)
    assert r1.report_id == r1_dup.report_id

    r_diff_ev = svc.match(
        reference_events=[e1.model_copy(update={"price": 101.0})],
        strategy_signals=[s1],
        config=cfg,
    )
    r_diff_sig = svc.match(
        reference_events=[e1],
        strategy_signals=[s1.model_copy(update={"price": 101.0})],
        config=cfg,
    )
    r_diff_cfg = svc.match(
        reference_events=[e1],
        strategy_signals=[s1],
        config=cfg.model_copy(
            update={"tolerances": MatchingTolerances(timestamp_tolerance_seconds=60.0)}
        ),
    )
    r_diff_anchor = svc.match(
        reference_events=[e1],
        strategy_signals=[s1],
        config=cfg.model_copy(
            update={"video_start_market_timestamp": _ANCHOR + timedelta(seconds=60)}
        ),
    )
    ids = {
        r1.report_id,
        r_diff_ev.report_id,
        r_diff_sig.report_id,
        r_diff_cfg.report_id,
        r_diff_anchor.report_id,
    }
    assert len(ids) == 5



