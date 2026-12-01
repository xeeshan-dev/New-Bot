"""Integration test for Milestone 3: dense frames -> OCR observation -> timeline."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from trader_replication.cli import app
from trader_replication.schemas.transcription import ASRResult, TranscriptSegment
from trader_replication.schemas.vision import ScreenObservation, VideoTimeline
from trader_replication.vision import RapidOCRAdapter

REPO_ROOT = Path(__file__).resolve().parents[2]
runner = CliRunner()

HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe required for integration test")
def test_end_to_end_vision_and_timeline_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sample_video = tmp_path / "synthetic_chart.mp4"
    create_cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "testsrc=duration=5:size=320x240:rate=10",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=5",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        str(sample_video),
    ]
    subprocess.run(create_cmd, check=True)

    # 1. Ingest video
    ingest_res = runner.invoke(
        app,
        [
            "ingest",
            str(sample_video),
            "--title",
            "BTC 15m Chart Lesson",
            "--channel",
            "MayankResearch",
            "--project-root",
            str(tmp_path),
            "--config-dir",
            str(REPO_ROOT / "configs"),
            "--json",
        ],
    )
    assert ingest_res.exit_code == 0, ingest_res.stderr
    video_id = json.loads(ingest_res.stdout)["video"]["video_id"]

    # 2. Process with coarse interval=5.0s + dense window 1.0..3.0s @ 1.0s
    proc_res = runner.invoke(
        app,
        [
            "process",
            video_id,
            "--frame-interval",
            "5.0",
            "--dense-window",
            "1.0:3.0:1.0",
            "--project-root",
            str(tmp_path),
            "--config-dir",
            str(REPO_ROOT / "configs"),
            "--json",
        ],
    )
    assert proc_res.exit_code == 0, proc_res.stderr
    manifest = json.loads(proc_res.stdout)
    assert len(manifest["frames"]) >= 2

    # 3. Mock RapidOCR engine locally (no optional package or external API needed)
    def fake_ocr_engine(_img_path: str) -> tuple[list[Any], None]:
        return [
            [[[10, 10], [90, 10], [90, 28], [10, 28]], "BTCUSDT", 0.96],
            [[[10, 35], [60, 35], [60, 50], [10, 50]], "15m", 0.89],
        ], None

    monkeypatch.setattr(RapidOCRAdapter, "_get_engine", lambda _self: fake_ocr_engine)

    obs_res = runner.invoke(
        app,
        [
            "observe",
            video_id,
            "--all",
            "--project-root",
            str(tmp_path),
            "--config-dir",
            str(REPO_ROOT / "configs"),
            "--json",
        ],
    )
    assert obs_res.exit_code == 0, obs_res.stderr
    obs_list = [ScreenObservation.model_validate(item) for item in json.loads(obs_res.stdout)]
    assert len(obs_list) == len(manifest["frames"])
    assert all(o.video_id == video_id for o in obs_list)
    assert all(o.review_status == "unreviewed" for o in obs_list)
    assert all("BTCUSDT" in o.ocr_text for o in obs_list)

    obs_dir = tmp_path / "data" / "processed" / video_id / "observations"
    assert len(list(obs_dir.glob("*_raw.json"))) == len(obs_list)
    assert len(list(obs_dir.glob("obs_*.json"))) == len(obs_list)

    # 4. Write a synthetic raw transcript artifact to test timeline association
    tr_dir = tmp_path / "data" / "processed" / video_id / "transcripts" / "whisper_cloud"
    tr_dir.mkdir(parents=True, exist_ok=True)
    asr_result = ASRResult(
        video_id=video_id,
        audio_path=Path(manifest["audio"]["asr_audio_path"]),
        audio_sha256="c" * 64,
        asr_provider="whisper_cloud",
        asr_model="whisper-1",
        full_text_raw="yahan resistance check karein",
        segments=[
            TranscriptSegment(
                segment_id="seg_0001",
                video_id=video_id,
                start_seconds=1.1,
                end_seconds=2.2,
                text_raw="yahan resistance check karein",
                asr_provider="whisper_cloud",
                asr_model="whisper-1",
            )
        ],
    )
    (tr_dir / "transcript_raw.json").write_text(
        asr_result.model_dump_json(indent=2),
        encoding="utf-8",
    )

    # 5. Build and verify timeline
    tl_out = tmp_path / "data" / "processed" / video_id / "timeline.json"
    tl_res = runner.invoke(
        app,
        [
            "timeline",
            video_id,
            "--output",
            str(tl_out),
            "--project-root",
            str(tmp_path),
            "--config-dir",
            str(REPO_ROOT / "configs"),
            "--json",
        ],
    )
    assert tl_res.exit_code == 0, tl_res.stderr
    timeline = VideoTimeline.model_validate_json(tl_res.stdout)

    assert timeline.video_id == video_id
    assert timeline.video_metadata["title"] == "BTC 15m Chart Lesson"
    assert timeline.frame_count == len(manifest["frames"])
    assert timeline.observation_count == len(obs_list)
    assert timeline.transcript_segment_count == 1
    assert tl_out.exists()
    assert all(r.record_type != "trade_event" for r in timeline.records)
