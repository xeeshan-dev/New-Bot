"""Unit tests for ffprobe, ffmpeg extraction, and resumable MediaProcessor."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from trader_replication.config import load_settings
from trader_replication.ingestion import VideoCatalog, ingest_local_video
from trader_replication.media import (
    MediaProcessingError,
    MediaProcessor,
    extract_audio,
    extract_frames,
    parse_showinfo_output,
    probe_video,
)
from trader_replication.schemas.media import VideoProbeMetadata

REPO_ROOT = Path(__file__).resolve().parents[2]


def _sample_probe() -> VideoProbeMetadata:
    return VideoProbeMetadata(
        duration_seconds=10.0,
        format_name="mov,mp4",
        has_video=True,
        has_audio=True,
        video_codec="h264",
        width=640,
        height=360,
        fps=30.0,
        audio_codec="aac",
        audio_sample_rate=48000,
        audio_channels=2,
    )


def test_parse_showinfo_output() -> None:
    stderr = "\n".join(
        [
            "[Parsed_showinfo_1 @ 000] n: 0 pts: 0 pts_time:0.000 pos: 100 s:640x360",
            "[Parsed_showinfo_1 @ 000] n: 1 pts: 150 pts_time:5.125 pos: 200 s:640x360",
            "unrelated log line",
        ]
    )
    parsed = parse_showinfo_output(stderr)
    assert len(parsed) == 2
    assert parsed[0].pts_seconds == 0.0
    assert parsed[1].pts_seconds == 5.125
    assert parsed[1].width == 640
    assert parsed[1].height == 360


def test_probe_video_mocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    video_file = tmp_path / "clip.mp4"
    video_file.write_bytes(b"fake-video")

    ffprobe_payload = {
        "format": {"duration": "8.5", "format_name": "mp4", "size": "1234", "tags": {"title": "T"}},
        "streams": [
            {
                "codec_type": "video",
                "codec_name": "h264",
                "width": 1920,
                "height": 1080,
                "avg_frame_rate": "30000/1001",
            },
            {"codec_type": "audio", "codec_name": "aac", "sample_rate": "44100", "channels": 2},
        ],
    }

    def fake_run(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=["ffprobe"], returncode=0, stdout=json.dumps(ffprobe_payload), stderr=""
        )

    monkeypatch.setattr("trader_replication.media.ffprobe.subprocess.run", fake_run)
    meta = probe_video(video_file)
    assert meta.duration_seconds == 8.5
    assert meta.width == 1920
    assert meta.height == 1080
    assert meta.fps is not None and abs(meta.fps - 29.97003) < 0.001
    assert meta.audio_codec == "aac"
    assert meta.tags["title"] == "T"


def test_extract_audio_and_frames_mocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    video_file = tmp_path / "clip.mp4"
    video_file.write_bytes(b"fake-video")
    out_dir = tmp_path / "interim"
    probe_meta = _sample_probe()

    recorded_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        recorded_cmds.append(cmd)
        target = Path(cmd[-1])
        if target.name.startswith("raw_%06d"):
            target.parent.mkdir(parents=True, exist_ok=True)
            (target.parent / "raw_000001.jpg").write_bytes(b"jpg1")
            (target.parent / "raw_000002.jpg").write_bytes(b"jpg2")
            stderr = (
                "[Parsed_showinfo_1] n:0 pts_time:0.0 s:640x360\n"
                "[Parsed_showinfo_1] n:1 pts_time:5.0 s:640x360\n"
            )
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr=stderr)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"audio-bytes")
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr("trader_replication.media.ffmpeg.subprocess.run", fake_run)

    audio = extract_audio(
        video_id="vid_123",
        source_path=video_file,
        output_dir=out_dir,
        probe_meta=probe_meta,
    )
    assert audio is not None
    assert audio.asr_audio_path.name == "audio_16k_mono.wav"
    assert audio.asr_audio_path.exists()
    assert audio.original_audio_path is not None
    assert audio.original_audio_path.name == "audio_original.m4a"
    assert audio.original_audio_path.exists()

    frames = extract_frames(
        video_id="vid_123",
        source_path=video_file,
        frames_dir=out_dir / "frames",
        probe_meta=probe_meta,
        interval_seconds=5.0,
    )
    assert len(frames) == 2
    assert frames[0].timestamp_seconds == 0.0
    assert frames[1].timestamp_seconds == 5.0
    assert frames[1].frame_path.name == "frame_00001_t000005.000s.jpg"
    assert frames[1].frame_path.exists()


def test_processor_resumability_and_idempotency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = load_settings(
        config_dir=REPO_ROOT / "configs",
        project_root=tmp_path,
        load_dotenv_file=False,
    )
    video_file = tmp_path / "lesson.mp4"
    video_file.write_bytes(b"video-content")

    catalog = VideoCatalog(settings.resolved_paths()["catalog_db"])
    ingest_res = ingest_local_video(
        catalog,
        video_file,
        probe_fn=lambda _p, _b: _sample_probe(),
    )
    vid = ingest_res.video.video_id

    calls = {"audio": 0, "frames": 0, "fail_frames": True}

    def fake_audio(**kwargs: object) -> object:
        calls["audio"] += 1
        out_dir = Path(str(kwargs["output_dir"]))
        out_dir.mkdir(parents=True, exist_ok=True)
        asr_path = out_dir / "audio_16k_mono.wav"
        asr_path.write_bytes(b"wav")
        from trader_replication.schemas.media import AudioArtifact

        return AudioArtifact(
            video_id=vid,
            asr_audio_path=asr_path,
            original_audio_path=None,
            sample_rate_hz=16000,
            channels=1,
            audio_format="wav",
            codec="pcm_s16le",
            duration_seconds=10.0,
        )

    def fake_frames(**kwargs: object) -> list[object]:
        calls["frames"] += 1
        if calls["fail_frames"]:
            raise MediaProcessingError("simulated transient frame failure")
        frames_dir = Path(str(kwargs["frames_dir"]))
        frames_dir.mkdir(parents=True, exist_ok=True)
        fp = frames_dir / "frame_00000_t000000.000s.jpg"
        fp.write_bytes(b"jpg")
        from trader_replication.schemas.media import ExtractedFrame

        return [
            ExtractedFrame(
                frame_id=f"{vid}_f00000",
                video_id=vid,
                frame_index=0,
                timestamp_seconds=0.0,
                frame_path=fp,
                width=640,
                height=360,
            )
        ]

    monkeypatch.setattr("trader_replication.media.processor.extract_audio", fake_audio)
    monkeypatch.setattr("trader_replication.media.processor.extract_frames", fake_frames)

    processor = MediaProcessor(settings=settings, catalog=catalog)

    with pytest.raises(MediaProcessingError, match="simulated transient"):
        processor.process_video(vid)

    failed_row = catalog.get_video(vid)
    assert failed_row is not None
    assert failed_row.processing_status == "failed"
    assert "simulated transient" in (failed_row.error_message or "")

    calls["fail_frames"] = False
    manifest_1 = processor.process_video(vid)
    assert len(manifest_1.frames) == 1
    completed_row = catalog.get_video(vid)
    assert completed_row is not None
    assert completed_row.processing_status == "complete"

    # Re-running without changes should be idempotent and skip extraction
    prev_calls = (calls["audio"], calls["frames"])
    manifest_2 = processor.process_video(vid)
    assert (calls["audio"], calls["frames"]) == prev_calls
    assert manifest_2.video_id == manifest_1.video_id
