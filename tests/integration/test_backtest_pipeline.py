"""Integration test: RuleKnowledgeBase -> DeterministicStrategyEngine -> BacktestEngine."""

from __future__ import annotations

from pathlib import Path

from trader_replication.backtest import BacktestEngine
from trader_replication.market_data import MarketDataValidator
from trader_replication.rules import RuleReviewService
from trader_replication.schemas.backtest import (
    BacktestRunConfig,
    CostModelConfig,
    PositionSizingConfig,
)
from trader_replication.schemas.rules import (
    RuleCondition,
    RuleKnowledgeBase,
    StrategyRule,
)
from trader_replication.schemas.strategy import StrategyConfig
from trader_replication.strategy import DeterministicStrategyEngine


def test_end_to_end_backtest_pipeline(tmp_path: Path) -> None:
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
    kb = RuleKnowledgeBase(video_id="vid_bt_int", rules=[entry_rule, sl_rule, tp_rule])
    kb_path = tmp_path / "knowledge_base.json"
    RuleReviewService.save_knowledge_base(kb, kb_path)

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
    approved = DeterministicStrategyEngine.load_approved_rules(
        RuleReviewService.load_knowledge_base(kb_path)
    )
    strat_res = DeterministicStrategyEngine().evaluate(
        rules=approved,
        market_data=series,
        config=StrategyConfig(
            strategy_id="strat_vid_bt_int",
            asset="BTCUSDT",
            timeframe="1h",
            exchange="configurable",
        ),
    )

    # 4. Backtest & persist artifacts
    bt_cfg = BacktestRunConfig(
        backtest_id="bt_vid_bt_int",
        initial_capital=10000.0,
        market_type="unknown",
        costs=CostModelConfig(fee_bps=10.0, slippage_bps=5.0),
        sizing=PositionSizingConfig(mode="fixed_fraction", fraction_of_equity=0.5),
    )
    report = BacktestEngine().run(
        strategy_result=strat_res, market_data=series, config=bt_cfg
    )
    saved = BacktestEngine.save_report(report, tmp_path / "reports")

    assert saved["backtest_report"].exists()
    assert saved["trade_ledger"].exists()
    assert saved["equity_curve"].exists()
    assert saved["performance_metrics"].exists()
    assert saved["backtest_config"].exists()
    assert report.metrics.num_trades >= 1
    assert report.trades[0].exit_reason == "take_profit"
    assert any("unknown" in w for w in report.warnings)
