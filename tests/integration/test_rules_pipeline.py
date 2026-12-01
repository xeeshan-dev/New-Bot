"""Integration test: reviewed events -> rule extraction -> review -> export."""

from __future__ import annotations

import json
from pathlib import Path

from trader_replication.rules import (
    DeterministicRuleExtractor,
    RuleReviewService,
)
from trader_replication.schemas.events import TradeEvent
from trader_replication.schemas.rules import RuleKnowledgeBase
from trader_replication.schemas.transcription import TranscriptSegment


def _seg(seg_id: str, start: float, end: float, text: str) -> TranscriptSegment:
    return TranscriptSegment(
        segment_id=seg_id,
        video_id="vid_int_test",
        asr_provider="test",
        asr_model="test",
        start_seconds=start,
        end_seconds=end,
        text_raw=text,
    )


def _event(
    event_id: str, ts: float, event_type: str = "entry_executed",
) -> TradeEvent:
    return TradeEvent(
        event_id=event_id,
        video_id="vid_int_test",
        timestamp_seconds=ts,
        event_type=event_type,
        review_status="accepted",
    )


def test_end_to_end_rule_pipeline(tmp_path: Path) -> None:
    """Full pipeline: extract -> save -> review -> version -> export approved only."""
    video_id = "vid_int_test"

    # Step 1: Create reviewed events and transcript segments
    segments = [
        _seg("s1", 10.0, 15.0, "I always enter on breakout above resistance"),
        _seg("s2", 20.0, 25.0, "My rule is stop loss at 2 percent"),
        _seg("s3", 30.0, 35.0, "Target is usually 1:2 risk reward"),
    ]
    reviewed_events = [
        _event("ev1", 10.0),
        _event("ev2", 20.0, "stop_loss_set"),
    ]

    # Step 2: Extract candidate rules
    extractor = DeterministicRuleExtractor()
    run = extractor.extract_rules(
        video_id=video_id,
        reviewed_events=reviewed_events,
        segments=segments,
        observations=[],
    )
    assert len(run.candidate_rules) >= 2

    # Step 3: Save candidates
    rules_dir = tmp_path / "rules"
    cand_path, raw_path = RuleReviewService.save_candidates(run, rules_dir)
    assert cand_path.exists()

    # Step 4: Load and review rules
    loaded = RuleReviewService.load_candidates(cand_path)
    kb = RuleKnowledgeBase(video_id=video_id)

    approved_count = 0
    for rule in loaded.candidate_rules:
        # Approve entry/setup and stop_loss rules; reject others
        if rule.category in ("entry", "setup", "stop_loss"):
            decision_str = "approved"
        else:
            decision_str = "rejected"

        valid_ids = {ev.evidence_id for ev in rule.evidence_items}
        record = RuleReviewService.apply_review_decision(
            rule,
            video_id=video_id,
            decision=decision_str,
            reviewer="test_reviewer",
            rationale=f"Test review: {decision_str}",
            valid_evidence_ids=valid_ids,
        )

        # Create version
        version = RuleReviewService.create_version(
            record.rule, change_description=f"Reviewed: {decision_str}",
        )
        kb = RuleReviewService.add_version_to_kb(kb, version)
        kb = RuleReviewService.upsert_reviewed_record(kb, record)

        if decision_str == "approved":
            approved_count += 1

    # Step 5: Save knowledge base
    kb_path = tmp_path / "kb.json"
    RuleReviewService.save_knowledge_base(kb, kb_path)
    loaded_kb = RuleReviewService.load_knowledge_base(kb_path)
    assert loaded_kb.video_id == video_id

    # Step 6: Export only approved rules
    export_path = tmp_path / "approved_rules.json"
    content = RuleReviewService.export_approved_rules(
        loaded_kb, fmt="json", output_path=export_path,
    )
    exported = json.loads(content)
    assert len(exported) == approved_count

    # Verify no unapproved rules in export
    for r in exported:
        assert r["review_status"] in ("approved", "corrected")

    # Step 7: Verify version history
    assert len(loaded_kb.rule_versions) >= 2

    # Step 8: Export YAML
    yaml_path = tmp_path / "approved_rules.yaml"
    yaml_content = RuleReviewService.export_approved_rules(
        loaded_kb, fmt="yaml", output_path=yaml_path,
    )
    assert "rule_id" in yaml_content
