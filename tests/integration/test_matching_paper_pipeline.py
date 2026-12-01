"""Integration test: KB -> Strategy -> Backtest -> Matching -> Paper -> Discrepancy."""

from __future__ import annotations

from pathlib import Path

from trader_replication.backtest import BacktestEngine
from trader_replication.market_data import MarketDataValidator
from trader_replication.matching import (
    DiscrepancyReporter,
    PaperTradingEngine,
    TradeMatchingService,
)
from trader_replication.rules import RuleReviewService
from trader_replication.schemas.backtest import (
    BacktestRunConfig,
    CostModelConfig,
    PositionSizingConfig,
)
from trader_replication.schemas.events import TradeEvent
from trader_replication.schemas.matching import (
    MatchingConfig,
    MatchingTolerances,
    PaperTradingConfig,
)
from trader_replication.schemas.rules import (
    RuleCondition,
    RuleKnowledgeBase,
    StrategyRule,
)
from trader_replication.schemas.strategy import StrategyConfig
from trader_replication.strategy import DeterministicStrategyEngine


def test_end_to_end_matching_and_paper_trading_pipeline(tmp_path: Path) -> None:
    # 1. Approved rules
    entry_rule = StrategyRule(
        rule_id="entry.brk.001",
        version="0.1.0",
        category="entry",
        rule_text="Enter long on 2-bar breakout",
        conditions=[
            RuleCondition(
                condition_text="lookback 2",
                parameter_name="lookback_period",
                parameter_value="2",
                is_exact=True,
            )
        ],
        review_status="approved",
    )
    sl_rule = StrategyRule(
        rule_id="sl.pct.001",
        version="0.1.0",
        category="stop_loss",
        rule_text="SL 5%",
        conditions=[
            RuleCondition(
                condition_text="sl 5%",
                parameter_name="stop_loss_pct",
                parameter_value="5.0",
                is_exact=True,
            )
        ],
        review_status="approved",
    )
    tp_rule = StrategyRule(
        rule_id="tp.pct.001",
        version="0.1.0",
        category="take_profit",
        rule_text="TP 10%",
        conditions=[
            RuleCondition(
                condition_text="tp 10%",
                parameter_name="take_profit_pct",
                parameter_value="10.0",
                is_exact=True,
            )
        ],
        review_status="approved",
    )
    kb = RuleKnowledgeBase(video_id="vid_m8", rules=[entry_rule, sl_rule, tp_rule])
    RuleReviewService.save_knowledge_base(kb, tmp_path / "knowledge_base.json")

    # 2. Validated OHLCV CSV
    csv_path = tmp_path / "market.csv"
    csv_path.write_text(
        "timestamp,open,high,low,close,volume\n"
        "2025-01-01T00:00:00Z,100,101,99,100,1000\n"
        "2025-01-01T01:00:00Z,100,102,99,101,1000\n"
        "2025-01-01T02:00:00Z,101,106,100,105,1500\n"
        "2025-01-01T03:00:00Z,105,118,104,116,1500\n"
        "2025-01-01T04:00:00Z,116,118,115,117,1200\n",
        encoding="utf-8",
    )
    series = MarketDataValidator.load_file(
        csv_path, asset="BTCUSDT", timeframe="1h", exchange="configurable"
    )

    # 3. Strategy signals
    strat_cfg = StrategyConfig(
        strategy_id="strat_m8",
        strategy_version="0.1.0",
        asset="BTCUSDT",
        timeframe="1h",
        exchange="configurable",
    )
    strat_res = DeterministicStrategyEngine().evaluate(
        rules=DeterministicStrategyEngine.load_approved_rules(kb),
        market_data=series,
        config=strat_cfg,
    )

    # 4. Backtest
    bt_cfg = BacktestRunConfig(
        backtest_id="bt_m8",
        initial_capital=10000.0,
        costs=CostModelConfig(fee_bps=10.0, slippage_bps=5.0),
        sizing=PositionSizingConfig(mode="fixed_fraction", fraction_of_equity=0.1),
    )
    bt_report = BacktestEngine().run(
        strategy_result=strat_res, market_data=series, config=bt_cfg
    )

    # 5. Paper trading
    pt_cfg = PaperTradingConfig(
        session_id="paper_m8",
        initial_capital=10000.0,
        fee_bps=10.0,
        slippage_bps=5.0,
        strategy_version=strat_res.strategy_version,
    )
    pt_report = PaperTradingEngine().run(
        signals=strat_res.signals,
        market_data=series,
        config=pt_cfg,
        checkpoint_path=tmp_path / "session_state.json",
    )
    assert pt_report.total_orders_filled >= 1
    assert (tmp_path / "session_state.json").exists()

    # 6. Video trade matching (video t=7200s = 2h after video_start_market_timestamp)
    ref_events = [
        TradeEvent(
            event_id="ev_entry_1",
            video_id="vid_m8",
            timestamp_seconds=7200.0,
            event_type="entry_executed",
            asset="BTCUSDT",
            side="long",
            price=105.0,
            context_kind="live_trade",
            is_live_trade="yes",
            review_status="accepted",
            evidence_ids=["seg_001"],
        )
    ]
    m_cfg = MatchingConfig(
        matching_id="match_m8",
        strategy_version=strat_res.strategy_version,
        video_start_market_timestamp=series.candles[0].timestamp,
        target_asset="BTCUSDT",
        tolerances=MatchingTolerances(timestamp_tolerance_seconds=60.0, price_tolerance_pct=1.0),
    )
    m_report = TradeMatchingService().match(
        reference_events=ref_events,
        strategy_signals=strat_res.signals,
        config=m_cfg,
    )
    assert m_report.matched_count == 1

    # 7. Discrepancy report
    disc = DiscrepancyReporter().generate(
        matching_report=m_report,
        paper_report=pt_report,
        backtest_report=bt_report,
        strategy_version=strat_res.strategy_version,
    )
    assert disc.total_errors == 0
    assert disc.matching_report_id == m_report.report_id
    assert disc.paper_trading_session_id == pt_report.session_id
    assert disc.backtest_run_id == bt_report.run_id
