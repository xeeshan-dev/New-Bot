"""Unit tests for Milestone 4: trade event extraction, conflicts, and human review."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from trader_replication.events import (
    DeterministicEventExtractor,
    EventProviderError,
    EventReviewError,
    EventReviewService,
    LLMEventExtractor,
)
from trader_replication.schemas.events import ReviewedEventsBundle, TradeEvent
from trader_replication.schemas.transcription import TranscriptSegment
from trader_replication.schemas.vision import EvidenceValue, ScreenObservation


def _seg(
    seg_id: str,
    start: float,
    end: float,
    text: str,
    *,
    video_id: str = "vid_1",
) -> TranscriptSegment:
    return TranscriptSegment(
        segment_id=seg_id,
        video_id=video_id,
        start_seconds=start,
        end_seconds=end,
        text_raw=text,
        asr_provider="whisper_cloud",
        asr_model="whisper-1",
    )


def _obs(
    obs_id: str,
    ts: float,
    *,
    frame_id: str = "f1",
    ocr_text: list[str] | None = None,
    asset: str | None = None,
    video_id: str = "vid_1",
) -> ScreenObservation:
    return ScreenObservation(
        observation_id=obs_id,
        video_id=video_id,
        timestamp_seconds=ts,
        frame_id=frame_id,
        ocr_text=ocr_text or [],
        asset=EvidenceValue(value=asset, confidence=0.9) if asset else None,
    )


def test_chart_observation_alone_never_infers_entry() -> None:
    extractor = DeterministicEventExtractor(tolerance_seconds=2.0)
    obs = [_obs("obs_1", 5.0, ocr_text=["BTCUSDT", "15m", "Breakout"])]
    run = extractor.extract_events(video_id="vid_1", segments=[], observations=obs)
    assert run.candidate_events == []


def test_separates_evidence_and_preserves_incomplete_fields() -> None:
    extractor = DeterministicEventExtractor(tolerance_seconds=2.0)
    segments = [
        _seg("seg_1", 10.0, 13.0, "Here we entered long on breakout, stop loss below swing"),
    ]
    observations = [
        _obs("obs_1", 11.0, frame_id="f_002", ocr_text=["BTCUSDT", "15m"], asset="BTCUSDT"),
    ]

    run = extractor.extract_events(
        video_id="vid_1",
        segments=segments,
        observations=observations,
    )
    assert len(run.candidate_events) == 1
    evt = run.candidate_events[0]

    assert evt.video_id == "vid_1"
    assert evt.timestamp_seconds == 10.0
    assert evt.asset == "BTCUSDT"
    assert evt.side == "long"
    # Missing numeric values must NEVER be invented
    assert evt.price is None
    assert evt.quantity is None
    assert "price" in evt.uncertain_fields
    assert "quantity" in evt.uncertain_fields
    assert evt.review_status == "unreviewed"

    kinds = {item.source_kind for item in evt.evidence_items}
    assert kinds == {"explicit_statement", "visual_observation", "inferred_interpretation"}
    assert evt.transcript_segment_ids == ["seg_1"]
    assert evt.frame_ids == ["f_002"]
    assert evt.observation_ids == ["obs_1"]


def test_conflicting_direction_and_context_ambiguity_detected() -> None:
    extractor = DeterministicEventExtractor()
    segments = [
        _seg(
            "seg_conflict",
            20.0,
            24.0,
            "Hypothetical example: live trade entered long or maybe short here",
        )
    ]
    run = extractor.extract_events(video_id="vid_1", segments=segments, observations=[])
    assert len(run.candidate_events) == 1
    evt = run.candidate_events[0]

    assert evt.side == "unknown"
    assert evt.is_live_trade == "uncertain"
    assert evt.context_kind == "uncertain"
    conflict_types = {c.conflict_type for c in evt.conflicts}
    assert "contradictory_direction" in conflict_types
    assert "context_ambiguity" in conflict_types
    assert evt.confidence <= 0.35


def test_duplicate_events_deduplicated_and_chronological_order() -> None:
    extractor = DeterministicEventExtractor()
    segments = [
        _seg("seg_late", 45.0, 48.0, "Closed all positions for full exit"),
        _seg("seg_early", 5.0, 8.0, "Watching BTCUSDT setup on 15m"),
        _seg("seg_early", 5.0, 8.0, "Watching BTCUSDT setup on 15m"),
        _seg("seg_mid", 25.0, 27.0, "Cancel this trade, no trade taken"),
    ]
    run = extractor.extract_events(video_id="vid_1", segments=segments, observations=[])

    timestamps = [e.timestamp_seconds for e in run.candidate_events]
    assert timestamps == [5.0, 25.0, 45.0]
    assert len(run.candidate_events) == 3
    assert run.candidate_events[1].event_type == "trade_cancelled"


def test_llm_extractor_opt_in_guard_and_raw_output_preservation() -> None:
    blocked = LLMEventExtractor(allow_paid_api=False)
    with pytest.raises(EventProviderError, match="blocked by default"):
        blocked.extract_events(video_id="vid_1", segments=[], observations=[])

    raw_payload: dict[str, Any] = {
        "model": "mock-llm",
        "events": [
            {
                "event_id": "evt_llm_1",
                "video_id": "vid_1",
                "timestamp_seconds": 14.0,
                "event_type": "no_trade",
                "asset": "ETHUSDT",
                "side": "unknown",
                "is_live_trade": "no",
                "transcript_segment_ids": ["seg_1"],
                "confidence": 0.8,
                "review_status": "accepted",  # Must be forced back to unreviewed
            }
        ],
    }

    extractor = LLMEventExtractor(
        provider="mock_llm",
        allow_paid_api=True,
        client=lambda **_kwargs: raw_payload,
    )
    run = extractor.extract_events(video_id="vid_1", segments=[], observations=[])
    assert run.raw_model_output == raw_payload
    assert len(run.candidate_events) == 1
    assert run.candidate_events[0].review_status == "unreviewed"


def test_human_review_persists_separately_and_supports_all_decisions(tmp_path: Path) -> None:
    candidate = TradeEvent(
        event_id="evt_1",
        video_id="vid_1",
        timestamp_seconds=10.0,
        event_type="entry_executed",
        asset="BTCUSDT",
        side="long",
        price=None,
        quantity=None,
        uncertain_fields=["price", "quantity"],
        transcript_segment_ids=["seg_1"],
    )
    candidate_2 = candidate.model_copy(
        update={"event_id": "evt_2", "timestamp_seconds": 20.0, "event_type": "trade_cancelled"}
    )
    candidate_3 = candidate.model_copy(
        update={"event_id": "evt_3", "timestamp_seconds": 30.0, "event_type": "watching"}
    )

    from trader_replication.schemas.events import EventExtractionRun

    run = EventExtractionRun(
        run_id="evrun_1",
        video_id="vid_1",
        provider="deterministic",
        raw_model_output={"raw": True},
        candidate_events=[candidate, candidate_2, candidate_3],
    )
    events_dir = tmp_path / "events"
    candidates_path, raw_path = EventReviewService.save_candidates(run, events_dir)
    assert candidates_path.exists()
    assert raw_path.exists()
    original_candidates_text = candidates_path.read_text(encoding="utf-8")

    # Apply corrected, rejected, and uncertain decisions
    rec1 = EventReviewService.apply_review_decision(
        candidate,
        decision="corrected",
        reviewer="analyst1",
        corrections={"price": 62500.0, "is_live_trade": "yes"},
        rationale="Verified price on chart box",
    )
    rec2 = EventReviewService.apply_review_decision(
        candidate_2,
        decision="rejected",
        reviewer="analyst1",
        rationale="False positive",
    )
    rec3 = EventReviewService.apply_review_decision(
        candidate_3,
        decision="uncertain",
        reviewer="analyst1",
        rationale="Audio unclear",
    )

    assert rec1.event.price == 62500.0
    assert rec1.event.review_status == "corrected"
    assert "price" not in rec1.event.uncertain_fields

    bundle = ReviewedEventsBundle(
        video_id="vid_1", source_candidates_path=str(candidates_path)
    )
    for rec in (rec1, rec2, rec3):
        bundle = EventReviewService.upsert_reviewed_record(bundle, rec)

    reviewed_path = events_dir / "reviewed_events.json"
    EventReviewService.save_reviewed_events(bundle, reviewed_path)
    loaded = EventReviewService.load_reviewed_events(reviewed_path)
    verified = EventReviewService.export_verified_events(loaded)

    # Candidate file remains completely unchanged
    assert candidates_path.read_text(encoding="utf-8") == original_candidates_text
    assert len(verified) == 1
    assert verified[0].event_id == "evt_1"

    with pytest.raises(EventReviewError, match="immutable"):
        EventReviewService.apply_review_decision(
            candidate,
            decision="corrected",
            reviewer="analyst1",
            corrections={"video_id": "vid_other"},
        )
