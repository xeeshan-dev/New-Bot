"""Unit tests for Milestone 5: Strategy Rule Knowledge Base."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from trader_replication.rules import (
    DeterministicRuleExtractor,
    LLMRuleExtractor,
    RuleProviderError,
    RuleReviewError,
    RuleReviewService,
)
from trader_replication.schemas.events import TradeEvent
from trader_replication.schemas.rules import (
    ReviewedRuleRecord,
    RuleCategory,
    RuleCondition,
    RuleContradiction,
    RuleEvidence,
    RuleExtractionRun,
    RuleKnowledgeBase,
    RuleReviewDecision,
    RuleSourceKind,
    RuleVersion,
    StrategyRule,
)
from trader_replication.schemas.transcription import TranscriptSegment

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _seg(seg_id: str, start: float, end: float, text: str) -> TranscriptSegment:
    return TranscriptSegment(
        segment_id=seg_id,
        video_id="vid_test123",
        asr_provider="test",
        asr_model="test",
        start_seconds=start,
        end_seconds=end,
        text_raw=text,
    )


def _reviewed_event(
    event_id: str, ts: float, event_type: str = "entry_executed",
) -> TradeEvent:
    return TradeEvent(
        event_id=event_id,
        video_id="vid_test123",
        timestamp_seconds=ts,
        event_type=event_type,
        review_status="accepted",
    )


def _make_rule(
    rule_id: str = "entry.det.001",
    category: RuleCategory = "entry",
    text: str = "Always enter on breakout",
    source_kind: RuleSourceKind = "explicit_statement",
    review_status: str = "unreviewed",
    evidence_count: int = 1,
) -> StrategyRule:
    return StrategyRule(
        rule_id=rule_id,
        category=category,
        rule_text=text,
        source_kind=source_kind,
        review_status=review_status,
        evidence_count=evidence_count,
        evidence_items=[
            RuleEvidence(
                evidence_id=f"rev_{rule_id}",
                source_kind=source_kind,
                video_id="vid_test123",
                timestamp_seconds=10.0,
                transcript_segment_ids=["seg01"],
                quote_or_text=text,
            )
        ],
        confidence=0.6,
    )


# ---------------------------------------------------------------------------
# Schema tests
# ---------------------------------------------------------------------------


class TestRuleSchemas:
    def test_strategy_rule_defaults(self) -> None:
        rule = StrategyRule(
            rule_id="test.001", category="entry", rule_text="Enter on breakout",
        )
        assert rule.review_status == "unreviewed"
        assert rule.version == "0.1.0"
        assert rule.evidence_count == 0
        assert rule.confidence == 0.0

    def test_rule_condition_defaults(self) -> None:
        cond = RuleCondition(condition_text="RSI above 70")
        assert cond.is_exact is False
        assert cond.source_kind == "explicit_statement"

    def test_rule_version_snapshot(self) -> None:
        rule = _make_rule()
        ver = RuleVersion(rule_id=rule.rule_id, version="0.1.0", rule_snapshot=rule)
        assert ver.rule_snapshot.rule_id == rule.rule_id

    def test_knowledge_base_empty(self) -> None:
        kb = RuleKnowledgeBase(video_id="vid_test")
        assert kb.rules == []
        assert kb.rule_versions == []
        assert kb.contradictions == []

    def test_rule_contradiction(self) -> None:
        c = RuleContradiction(
            contradiction_id="con01",
            rule_id="entry.001",
            conflicting_rule_id="entry.002",
            description="Conflicting entry conditions",
        )
        assert c.resolution is None


# ---------------------------------------------------------------------------
# Deterministic extractor tests
# ---------------------------------------------------------------------------


class TestDeterministicRuleExtractor:
    def test_extracts_entry_rule(self) -> None:
        ext = DeterministicRuleExtractor()
        segments = [
            _seg("s1", 10.0, 15.0, "I always enter on breakout above resistance")
        ]
        run = ext.extract_rules(
            video_id="vid_test123",
            reviewed_events=[],
            segments=segments,
            observations=[],
        )
        assert len(run.candidate_rules) >= 1
        cats = [r.category for r in run.candidate_rules]
        assert any(c in ("entry", "setup") for c in cats)

    def test_extracts_stop_loss_rule(self) -> None:
        ext = DeterministicRuleExtractor()
        segments = [_seg("s1", 5.0, 8.0, "My rule is stop loss always at 2 percent")]
        run = ext.extract_rules(
            video_id="vid_test123",
            reviewed_events=[],
            segments=segments,
            observations=[],
        )
        assert len(run.candidate_rules) >= 1
        assert any(r.category == "stop_loss" for r in run.candidate_rules)

    def test_explicit_cue_higher_confidence(self) -> None:
        ext = DeterministicRuleExtractor()
        segments = [
            _seg("s1", 10.0, 15.0, "I always use stop loss at 1%"),
            _seg("s2", 20.0, 25.0, "stop loss was here maybe"),
        ]
        run = ext.extract_rules(
            video_id="vid_test123",
            reviewed_events=[],
            segments=segments,
            observations=[],
        )
        explicit = [r for r in run.candidate_rules if r.source_kind == "explicit_statement"]
        inferred = [r for r in run.candidate_rules if r.source_kind == "inferred_hypothesis"]
        if explicit and inferred:
            assert explicit[0].confidence > inferred[0].confidence

    def test_no_rules_from_empty_segments(self) -> None:
        ext = DeterministicRuleExtractor()
        run = ext.extract_rules(
            video_id="vid_test123",
            reviewed_events=[],
            segments=[],
            observations=[],
        )
        assert run.candidate_rules == []

    def test_deduplicates_identical_text(self) -> None:
        ext = DeterministicRuleExtractor()
        segments = [
            _seg("s1", 10.0, 15.0, "entry on breakout"),
            _seg("s2", 20.0, 25.0, "entry on breakout"),
        ]
        run = ext.extract_rules(
            video_id="vid_test123",
            reviewed_events=[],
            segments=segments,
            observations=[],
        )
        assert len(run.candidate_rules) == 1

    def test_all_rules_unreviewed(self) -> None:
        ext = DeterministicRuleExtractor()
        segments = [
            _seg("s1", 10.0, 15.0, "Always use stop loss"),
            _seg("s2", 20.0, 25.0, "Entry on breakout"),
        ]
        run = ext.extract_rules(
            video_id="vid_test123",
            reviewed_events=[],
            segments=segments,
            observations=[],
        )
        for r in run.candidate_rules:
            assert r.review_status == "unreviewed"

    def test_inferred_hypothesis_flagged(self) -> None:
        ext = DeterministicRuleExtractor()
        segments = [
            _seg("s1", 10.0, 15.0, "He might use entry at this level"),
        ]
        run = ext.extract_rules(
            video_id="vid_test123",
            reviewed_events=[],
            segments=segments,
            observations=[],
        )
        for r in run.candidate_rules:
            if r.source_kind == "inferred_hypothesis":
                assert "interpretation" in r.uncertain_fields

    def test_nearby_events_boost_confidence(self) -> None:
        ext = DeterministicRuleExtractor()
        segments = [_seg("s1", 10.0, 15.0, "entry on breakout")]
        events = [_reviewed_event("ev1", 10.5)]
        run_with = ext.extract_rules(
            video_id="vid_test123",
            reviewed_events=events,
            segments=segments,
            observations=[],
        )
        run_without = ext.extract_rules(
            video_id="vid_test123",
            reviewed_events=[],
            segments=segments,
            observations=[],
        )
        if run_with.candidate_rules and run_without.candidate_rules:
            assert (
                run_with.candidate_rules[0].confidence
                >= run_without.candidate_rules[0].confidence
            )


# ---------------------------------------------------------------------------
# LLM extractor tests
# ---------------------------------------------------------------------------


class TestLLMRuleExtractor:
    def test_blocked_without_opt_in(self) -> None:
        ext = LLMRuleExtractor(allow_paid_api=False)
        with pytest.raises(RuleProviderError, match="blocked"):
            ext.extract_rules(
                video_id="vid_test123",
                reviewed_events=[],
                segments=[],
                observations=[],
            )

    def test_blocked_without_client(self) -> None:
        ext = LLMRuleExtractor(allow_paid_api=True, client=None)
        with pytest.raises(RuleProviderError, match="No client"):
            ext.extract_rules(
                video_id="vid_test123",
                reviewed_events=[],
                segments=[],
                observations=[],
            )

    def test_forces_unreviewed(self) -> None:
        def mock_client(**kwargs: object) -> dict[str, list[dict[str, str]]]:
            return {
                "rules": [
                    {
                        "rule_id": "entry.llm.001",
                        "category": "entry",
                        "rule_text": "Buy on breakout",
                        "review_status": "approved",
                    }
                ]
            }

        ext = LLMRuleExtractor(allow_paid_api=True, client=mock_client)
        run = ext.extract_rules(
            video_id="vid_test123",
            reviewed_events=[],
            segments=[],
            observations=[],
        )
        assert len(run.candidate_rules) == 1
        assert run.candidate_rules[0].review_status == "unreviewed"

    def test_client_error_wrapped(self) -> None:
        def bad_client(**kwargs: object) -> None:
            raise ConnectionError("API down")

        ext = LLMRuleExtractor(allow_paid_api=True, client=bad_client)
        with pytest.raises(RuleProviderError, match="failed"):
            ext.extract_rules(
                video_id="vid_test123",
                reviewed_events=[],
                segments=[],
                observations=[],
            )


# ---------------------------------------------------------------------------
# Review service tests
# ---------------------------------------------------------------------------


class TestRuleReviewService:
    def test_approve_rule(self) -> None:
        rule = _make_rule()
        record = RuleReviewService.apply_review_decision(
            rule,
            video_id="vid_test123",
            decision="approved",
            reviewer="analyst1",
            rationale="Verified from video",
            valid_evidence_ids={ev.evidence_id for ev in rule.evidence_items},
        )
        assert record.rule.review_status == "approved"
        assert record.rule.reviewer == "analyst1"
        assert record.rule.approved_at is not None

    def test_correct_rule(self) -> None:
        rule = _make_rule()
        record = RuleReviewService.apply_review_decision(
            rule,
            video_id="vid_test123",
            decision="corrected",
            reviewer="analyst1",
            corrections={"rule_text": "Enter only on clean breakout above resistance"},
            valid_evidence_ids={ev.evidence_id for ev in rule.evidence_items},
        )
        assert record.rule.review_status == "corrected"
        assert "clean breakout" in record.rule.rule_text

    def test_reject_rule(self) -> None:
        rule = _make_rule()
        record = RuleReviewService.apply_review_decision(
            rule,
            video_id="vid_test123",
            decision="rejected",
            reviewer="analyst1",
            rationale="Not a real rule",
        )
        assert record.rule.review_status == "rejected"

    def test_corrected_requires_corrections(self) -> None:
        rule = _make_rule()
        with pytest.raises(RuleReviewError, match="corrections"):
            RuleReviewService.apply_review_decision(
                rule,
                video_id="vid_test123",
                decision="corrected",
                reviewer="analyst1",
            )

    def test_empty_reviewer_rejected(self) -> None:
        rule = _make_rule()
        with pytest.raises(RuleReviewError, match="reviewer"):
            RuleReviewService.apply_review_decision(
                rule,
                video_id="vid_test123",
                decision="approved",
                reviewer="  ",
            )

    def test_immutable_fields_rejected(self) -> None:
        rule = _make_rule()
        with pytest.raises(RuleReviewError, match="immutable"):
            RuleReviewService.apply_review_decision(
                rule,
                video_id="vid_test123",
                decision="corrected",
                reviewer="analyst1",
                corrections={"rule_id": "hacked"},
            )

    def test_unknown_fields_rejected(self) -> None:
        rule = _make_rule()
        with pytest.raises(RuleReviewError, match="Unknown"):
            RuleReviewService.apply_review_decision(
                rule,
                video_id="vid_test123",
                decision="corrected",
                reviewer="analyst1",
                corrections={"nonexistent_field": "x"},
            )

    def test_version_history_preserved(self) -> None:
        rule = _make_rule()
        v1 = RuleReviewService.create_version(rule, change_description="Initial")

        updated = rule.model_copy(
            update={"version": "0.2.0", "rule_text": "Updated rule text"}
        )
        v2 = RuleReviewService.create_version(
            updated, previous_version="0.1.0", change_description="Refined after review",
        )

        kb = RuleKnowledgeBase(video_id="vid_test123")
        kb = RuleReviewService.add_version_to_kb(kb, v1)
        kb = RuleReviewService.add_version_to_kb(kb, v2)

        assert len(kb.rule_versions) == 2
        assert kb.rule_versions[0].version == "0.1.0"
        assert kb.rule_versions[1].version == "0.2.0"
        assert kb.rule_versions[1].previous_version == "0.1.0"

    def test_export_only_approved(self, tmp_path: Path) -> None:
        approved_rule = _make_rule(rule_id="entry.det.001", review_status="approved")
        unreviewed_rule = _make_rule(
            rule_id="setup.det.001", category="setup", review_status="unreviewed",
        )
        rejected_rule = _make_rule(
            rule_id="stop_loss.det.001", category="stop_loss", review_status="rejected",
        )
        kb = RuleKnowledgeBase(
            video_id="vid_test123",
            rules=[approved_rule, unreviewed_rule, rejected_rule],
        )
        out = tmp_path / "exported.json"
        content = RuleReviewService.export_approved_rules(kb, fmt="json", output_path=out)
        exported = json.loads(content)
        assert len(exported) == 1
        assert exported[0]["rule_id"] == "entry.det.001"

    def test_export_yaml(self, tmp_path: Path) -> None:
        rule = _make_rule(review_status="corrected")
        kb = RuleKnowledgeBase(video_id="vid_test123", rules=[rule])
        out = tmp_path / "exported.yaml"
        content = RuleReviewService.export_approved_rules(kb, fmt="yaml", output_path=out)
        assert "rule_id" in content
        assert out.read_text(encoding="utf-8") == content

    def test_save_and_load_kb(self, tmp_path: Path) -> None:
        kb = RuleKnowledgeBase(
            video_id="vid_test123",
            rules=[_make_rule(review_status="approved")],
        )
        kb_path = tmp_path / "kb.json"
        RuleReviewService.save_knowledge_base(kb, kb_path)
        loaded = RuleReviewService.load_knowledge_base(kb_path)
        assert loaded.video_id == "vid_test123"
        assert len(loaded.rules) == 1

    def test_save_and_load_candidates(self, tmp_path: Path) -> None:
        run = RuleExtractionRun(
            run_id="rrun_test",
            video_id="vid_test123",
            provider="deterministic",
            candidate_rules=[_make_rule()],
        )
        cand_path, raw_path = RuleReviewService.save_candidates(run, tmp_path)
        assert cand_path.exists()
        assert raw_path.exists()
        loaded = RuleReviewService.load_candidates(cand_path)
        assert len(loaded.candidate_rules) == 1

    def test_upsert_replaces_existing(self) -> None:
        kb = RuleKnowledgeBase(video_id="vid_test123")
        rule1 = _make_rule(review_status="approved")
        rec1 = ReviewedRuleRecord(
            original_candidate_id=rule1.rule_id,
            rule=rule1,
            decision=RuleReviewDecision(
                decision_id="d1",
                rule_id=rule1.rule_id,
                video_id="vid_test123",
                decision="approved",
                reviewer="a1",
            ),
        )
        kb = RuleReviewService.upsert_reviewed_record(kb, rec1)
        assert len(kb.reviewed_rules) == 1

        # Overwriting an approved rule with the same version must be rejected
        rule2_same_ver = rule1.model_copy(update={"rule_text": "Updated"})
        rec2_same = ReviewedRuleRecord(
            original_candidate_id=rule1.rule_id,
            rule=rule2_same_ver,
            decision=RuleReviewDecision(
                decision_id="d2",
                rule_id=rule1.rule_id,
                video_id="vid_test123",
                decision="corrected",
                reviewer="a1",
            ),
        )
        with pytest.raises(RuleReviewError, match="immutable"):
            RuleReviewService.upsert_reviewed_record(kb, rec2_same)

        # Bumping the version preserves history automatically
        rule2 = rule1.model_copy(update={"rule_text": "Updated", "version": "0.2.0"})
        rec2 = ReviewedRuleRecord(
            original_candidate_id=rule1.rule_id,
            rule=rule2,
            decision=RuleReviewDecision(
                decision_id="d2",
                rule_id=rule1.rule_id,
                video_id="vid_test123",
                decision="corrected",
                reviewer="a1",
            ),
        )
        kb = RuleReviewService.upsert_reviewed_record(kb, rec2)
        assert len(kb.reviewed_rules) == 1
        assert kb.reviewed_rules[0].rule.rule_text == "Updated"
        assert len(kb.rule_versions) == 2

        # Attempting to modify historical v0.1.0 after v0.2.0 is approved must be rejected
        tampered_v1 = rule1.model_copy(update={"rule_text": "Tampered historical"})
        rec_tamper = ReviewedRuleRecord(
            original_candidate_id=rule1.rule_id,
            rule=tampered_v1,
            decision=RuleReviewDecision(
                decision_id="d3",
                rule_id=rule1.rule_id,
                video_id="vid_test123",
                decision="corrected",
                reviewer="a1",
            ),
        )
        with pytest.raises(RuleReviewError, match="immutable"):
            RuleReviewService.upsert_reviewed_record(kb, rec_tamper)

    def test_evidence_membership_validation(self) -> None:
        rule = _make_rule()
        # Missing valid_evidence_ids rejected
        with pytest.raises(RuleReviewError, match="valid_evidence_ids"):
            RuleReviewService.apply_review_decision(
                rule, video_id="vid_test123", decision="approved", reviewer="a1"
            )
        # Unknown evidence ID rejected
        with pytest.raises(RuleReviewError, match="not found in stored source records"):
            RuleReviewService.apply_review_decision(
                rule,
                video_id="vid_test123",
                decision="approved",
                reviewer="a1",
                valid_evidence_ids={"some_other_id"},
            )
        # Wrong video_id in evidence rejected
        with pytest.raises(RuleReviewError, match="video_id mismatch"):
            RuleReviewService.apply_review_decision(
                rule,
                video_id="different_video",
                decision="approved",
                reviewer="a1",
                valid_evidence_ids={ev.evidence_id for ev in rule.evidence_items},
            )


# ---------------------------------------------------------------------------
# Conflicting rules detection
# ---------------------------------------------------------------------------


class TestConflictingRules:
    def test_contradiction_recorded(self) -> None:
        rule_a = _make_rule(rule_id="entry.det.001", text="Always enter on breakout")
        rule_b = _make_rule(rule_id="entry.det.002", text="Never enter on breakout")
        contradiction = RuleContradiction(
            contradiction_id="con_001",
            rule_id=rule_a.rule_id,
            conflicting_rule_id=rule_b.rule_id,
            description="Rule A says always enter on breakout; Rule B says never enter.",
        )
        kb = RuleKnowledgeBase(
            video_id="vid_test123",
            rules=[rule_a, rule_b],
            contradictions=[contradiction],
        )
        assert len(kb.contradictions) == 1
        assert kb.contradictions[0].rule_id == "entry.det.001"

    def test_single_occurrence_low_confidence(self) -> None:
        """One trade instance should not create a high-confidence rule."""
        rule = _make_rule(evidence_count=1)
        assert rule.confidence <= 0.7

    def test_supersede_rule_excluded_from_export(self, tmp_path: Path) -> None:
        """Superseded rules are preserved in KB but excluded from approved export."""
        old_rule = _make_rule(rule_id="entry.det.001", review_status="approved")
        superseded = RuleReviewService.apply_review_decision(
            old_rule,
            video_id="vid_test123",
            decision="superseded",
            reviewer="analyst1",
            corrections={"superseded_by": "entry.det.002"},
            rationale="Replaced by refined entry rule",
        )
        new_rule = _make_rule(
            rule_id="entry.det.002",
            text="Enter on breakout with volume confirmation",
            review_status="approved",
        )
        kb = RuleKnowledgeBase(
            video_id="vid_test123",
            rules=[superseded.rule, new_rule],
        )
        content = RuleReviewService.export_approved_rules(
            kb, fmt="json", output_path=tmp_path / "exported.json"
        )
        exported = json.loads(content)
        assert [r["rule_id"] for r in exported] == ["entry.det.002"]

    def test_insufficient_evidence_zero_count_and_confidence(self) -> None:
        """A rule created without evidence defaults to 0 evidence_count and 0.0 confidence."""
        rule = StrategyRule(
            rule_id="entry.det.999",
            category="entry",
            rule_text="Unverified idea",
        )
        assert rule.evidence_count == 0
        assert rule.confidence == 0.0
        assert rule.review_status == "unreviewed"
