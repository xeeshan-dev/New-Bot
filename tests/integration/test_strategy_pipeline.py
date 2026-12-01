"""Integration test: approved RuleKnowledgeBase + CSV market data -> reproducible signals."""

from __future__ import annotations

from pathlib import Path

from trader_replication.market_data import MarketDataValidator
from trader_replication.rules import RuleReviewService
from trader_replication.schemas.rules import (
    RuleCondition,
    RuleKnowledgeBase,
    StrategyRule,
)
from trader_replication.schemas.strategy import StrategyConfig
from trader_replication.strategy import DeterministicStrategyEngine


def test_end_to_end_strategy_pipeline(tmp_path: Path) -> None:
    # 1. Create and persist a RuleKnowledgeBase with approved + unapproved rules
    approved_entry = StrategyRule(
        rule_id="entry.brk.001",
        version="0.1.0",
        category="entry",
        rule_text="Enter long on breakout above 3-candle high",
        conditions=[
            RuleCondition(
                condition_text="lookback_period=3",
                parameter_name="lookback_period",
                parameter_value="3",
                is_exact=True,
            )
        ],
        review_status="approved",
    )
    unreviewed_noise = StrategyRule(
        rule_id="entry.unrev.002",
        version="0.1.0",
        category="entry",
        rule_text="Unreviewed guess",
        review_status="unreviewed",
    )
    kb = RuleKnowledgeBase(
        video_id="vid_strat_int",
        rules=[approved_entry, unreviewed_noise],
    )
    kb_path = tmp_path / "knowledge_base.json"
    RuleReviewService.save_knowledge_base(kb, kb_path)

    # 2. Write and validate market data CSV
    csv_path = tmp_path / "btcusdt_1h.csv"
    csv_path.write_text(
        "timestamp,open,high,low,close,volume\n"
        "2025-01-01T00:00:00Z,100,101,99,100,1000\n"
        "2025-01-01T01:00:00Z,100,102,99,101,1000\n"
        "2025-01-01T02:00:00Z,101,103,100,102,1000\n"
        "2025-01-01T03:00:00Z,102,108,101,107,1500\n",
        encoding="utf-8",
    )
    series = MarketDataValidator.load_file(
        csv_path, asset="BTCUSDT", timeframe="1h", exchange="configurable"
    )

    # 3. Load only approved rules and evaluate deterministically
    loaded_kb = RuleReviewService.load_knowledge_base(kb_path)
    approved = DeterministicStrategyEngine.load_approved_rules(loaded_kb)
    assert [r.rule_id for r in approved] == ["entry.brk.001"]

    cfg = StrategyConfig(
        strategy_id="strat_vid_strat_int",
        asset="BTCUSDT",
        timeframe="1h",
        exchange="configurable",
    )
    result = DeterministicStrategyEngine().evaluate(
        rules=approved, market_data=series, config=cfg
    )
    assert result.candle_count == 4
    assert result.signals[-1].action == "enter_long"
    assert result.signals[-1].triggered_by_rule_ids == ["entry.brk.001"]
    assert result.signals[-1].rule_versions == {"entry.brk.001": "0.1.0"}
