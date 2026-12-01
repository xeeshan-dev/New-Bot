"""Integration test using synthetic FFmpeg video fixture and CLI commands."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from trader_replication.cli import app
from trader_replication.ingestion import compute_sha256
from trader_replication.media import probe_video

REPO_ROOT = Path(__file__).resolve().parents[2]
runner = CliRunner()

HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe required for integration test")
def test_end_to_end_ingest_and_process_synthetic_video(tmp_path: Path) -> None:
    sample_video = tmp_path / "synthetic_chart.mp4"
    create_cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "testsrc=duration=4:size=320x240:rate=10",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=4",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        str(sample_video),
    ]
    subprocess.run(create_cmd, check=True)
    original_sha = compute_sha256(sample_video)

    # First ingest
    res1 = runner.invoke(
        app,
        [
            "ingest",
            str(sample_video),
            "--title",
            "Synthetic BTC Lesson",
            "--channel",
            "TestTrader",
            "--source-type",
            "tutorial",
            "--project-root",
            str(tmp_path),
            "--config-dir",
            str(REPO_ROOT / "configs"),
            "--json",
        ],
    )
    assert res1.exit_code == 0, res1.stderr
    payload1 = json.loads(res1.stdout)
    assert payload1["deduplicated"] is False
    video_id = payload1["video"]["video_id"]

    # Second ingest of the exact same file must deduplicate
    res2 = runner.invoke(
        app,
        [
            "ingest",
            str(sample_video),
            "--project-root",
            str(tmp_path),
            "--config-dir",
            str(REPO_ROOT / "configs"),
            "--json",
        ],
    )
    assert res2.exit_code == 0, res2.stderr
    payload2 = json.loads(res2.stdout)
    assert payload2["deduplicated"] is True
    assert payload2["video"]["video_id"] == video_id

    # Process media with 2s coarse sampling
    proc_res = runner.invoke(
        app,
        [
            "process",
            video_id,
            "--frame-interval",
            "2.0",
            "--project-root",
            str(tmp_path),
            "--config-dir",
            str(REPO_ROOT / "configs"),
            "--json",
        ],
    )
    assert proc_res.exit_code == 0, proc_res.stderr
    manifest = json.loads(proc_res.stdout)

    asr_audio = Path(manifest["audio"]["asr_audio_path"])
    orig_audio = Path(manifest["audio"]["original_audio_path"])
    assert asr_audio.exists()
    assert orig_audio.exists()

    # Probe extracted ASR audio to verify 16 kHz mono PCM WAV
    audio_meta = probe_video(asr_audio)
    assert audio_meta.audio_sample_rate == 16000
    assert audio_meta.audio_channels == 1
    assert audio_meta.audio_codec == "pcm_s16le"

    frames = manifest["frames"]
    assert len(frames) >= 2
    assert frames[0]["timestamp_seconds"] == pytest.approx(0.0, abs=0.2)
    assert frames[1]["timestamp_seconds"] == pytest.approx(2.0, abs=0.2)
    for frame in frames:
        assert Path(frame["frame_path"]).exists()

    # Source media remains untouched
    assert compute_sha256(sample_video) == original_sha

    # Catalog listing shows complete status
    cat_res = runner.invoke(
        app,
        [
            "catalog",
            "--project-root",
            str(tmp_path),
            "--config-dir",
            str(REPO_ROOT / "configs"),
            "--json",
        ],
    )
    assert cat_res.exit_code == 0
    cat_items = json.loads(cat_res.stdout)
    assert len(cat_items) == 1
    assert cat_items[0]["processing_status"] == "complete"
