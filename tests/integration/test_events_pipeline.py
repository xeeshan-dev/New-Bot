"""Integration test for Milestone 4: CLI extract-events -> review-event -> events."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from trader_replication.cli import app
from trader_replication.schemas.events import EventExtractionRun, ReviewedEventRecord, TradeEvent
from trader_replication.schemas.transcription import ASRResult, TranscriptSegment
from trader_replication.schemas.vision import EvidenceValue, ScreenObservation

REPO_ROOT = Path(__file__).resolve().parents[2]
runner = CliRunner()


def test_cli_extract_and_review_events_end_to_end(tmp_path: Path) -> None:
    video_id = "vid_m4_test"
    processed_dir = tmp_path / "data" / "processed" / video_id

    obs_dir = processed_dir / "observations"
    obs_dir.mkdir(parents=True, exist_ok=True)
    obs = ScreenObservation(
        observation_id="obs_001",
        video_id=video_id,
        timestamp_seconds=12.5,
        frame_id=f"{video_id}_f00002",
        ocr_text=["BTCUSDT", "15m"],
        asset=EvidenceValue(value="BTCUSDT", confidence=0.95),
    )
    (obs_dir / "obs_001.json").write_text(obs.model_dump_json(indent=2), encoding="utf-8")

    tr_dir = processed_dir / "transcripts" / "whisper_cloud"
    tr_dir.mkdir(parents=True, exist_ok=True)
    asr = ASRResult(
        video_id=video_id,
        audio_path=tmp_path / "audio.wav",
        audio_sha256="d" * 64,
        asr_provider="whisper_cloud",
        asr_model="whisper-1",
        full_text_raw="Entered long on BTCUSDT breakout; stop loss set.",
        segments=[
            TranscriptSegment(
                segment_id="seg_1",
                video_id=video_id,
                start_seconds=12.0,
                end_seconds=14.0,
                text_raw="Entered long on BTCUSDT breakout",
                asr_provider="whisper_cloud",
                asr_model="whisper-1",
            ),
            TranscriptSegment(
                segment_id="seg_2",
                video_id=video_id,
                start_seconds=18.0,
                end_seconds=20.0,
                text_raw="Stop loss placed below support",
                asr_provider="whisper_cloud",
                asr_model="whisper-1",
            ),
        ],
    )
    (tr_dir / "transcript_raw.json").write_text(asr.model_dump_json(indent=2), encoding="utf-8")

    # 1. Extract candidate events
    ext_res = runner.invoke(
        app,
        [
            "extract-events",
            video_id,
            "--project-root",
            str(tmp_path),
            "--config-dir",
            str(REPO_ROOT / "configs"),
            "--json",
        ],
    )
    assert ext_res.exit_code == 0, ext_res.stderr
    run = EventExtractionRun.model_validate_json(ext_res.stdout)
    assert len(run.candidate_events) == 2

    candidates_file = processed_dir / "events" / "candidate_events.json"
    raw_file = processed_dir / "events" / "raw_model_output.json"
    assert candidates_file.exists()
    assert raw_file.exists()
    candidates_snapshot = candidates_file.read_text(encoding="utf-8")

    # 2. Review first event as corrected, second as accepted
    ev1_id = run.candidate_events[0].event_id
    ev2_id = run.candidate_events[1].event_id

    rev1 = runner.invoke(
        app,
        [
            "review-event",
            video_id,
            ev1_id,
            "--decision",
            "corrected",
            "--reviewer",
            "analyst1",
            "--corrections-json",
            '{"price": 61200.0, "is_live_trade": "yes"}',
            "--rationale",
            "Confirmed entry price on chart",
            "--project-root",
            str(tmp_path),
            "--config-dir",
            str(REPO_ROOT / "configs"),
            "--json",
        ],
    )
    assert rev1.exit_code == 0, rev1.stderr
    rec1 = ReviewedEventRecord.model_validate_json(rev1.stdout)
    assert rec1.event.price == 61200.0
    assert rec1.event.review_status == "corrected"

    rev2 = runner.invoke(
        app,
        [
            "review-event",
            video_id,
            ev2_id,
            "--decision",
            "accepted",
            "--reviewer",
            "analyst1",
            "--project-root",
            str(tmp_path),
            "--config-dir",
            str(REPO_ROOT / "configs"),
            "--json",
        ],
    )
    assert rev2.exit_code == 0, rev2.stderr

    # 3. Verify candidate_events.json was untouched and reviewed_events.json has both
    assert candidates_file.read_text(encoding="utf-8") == candidates_snapshot

    list_res = runner.invoke(
        app,
        [
            "events",
            video_id,
            "--reviewed-only",
            "--project-root",
            str(tmp_path),
            "--config-dir",
            str(REPO_ROOT / "configs"),
            "--json",
        ],
    )
    assert list_res.exit_code == 0, list_res.stderr
    reviewed_events = [TradeEvent.model_validate(item) for item in json.loads(list_res.stdout)]
    assert [e.event_id for e in reviewed_events] == [ev1_id, ev2_id]
