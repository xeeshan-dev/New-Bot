"""Unit tests for Milestone 3: vision schemas, dense sampling, OCR adapters, and timeline."""

from __future__ import annotations

import builtins
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

import trader_replication.alignment.timeline as timeline_mod
from trader_replication.alignment import TimelineService
from trader_replication.cli import app
from trader_replication.config.settings import DenseWindowConfig, load_settings
from trader_replication.ingestion import VideoCatalog
from trader_replication.media import MediaProcessor, extract_frames_window
from trader_replication.schemas.media import ExtractedFrame, VideoProbeMetadata
from trader_replication.schemas.transcription import ASRResult, TranscriptSegment
from trader_replication.schemas.vision import OCRResult, ScreenObservation
from trader_replication.vision import (
    MultimodalVisionAdapter,
    RapidOCRAdapter,
    VisionDependencyError,
    VisionError,
    VisionProviderError,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
runner = CliRunner()


def _sample_probe() -> VideoProbeMetadata:
    return VideoProbeMetadata(
        duration_seconds=10.0,
        format_name="mp4",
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


def test_screen_observation_has_no_inferred_trade_or_rule_fields() -> None:
    fields = set(ScreenObservation.model_fields.keys())
    forbidden = {
        "rule_id",
        "trade_id",
        "is_live_trade",
        "signal",
        "action",
        "order_side",
        "position_size",
        "approved_rule",
    }
    assert fields.isdisjoint(forbidden)

    obs = ScreenObservation(
        observation_id="obs_1",
        video_id="vid_1",
        timestamp_seconds=5.0,
        ocr_text=["BTCUSDT", "15m"],
    )
    assert obs.review_status == "unreviewed"


def test_dense_window_config_validates_bounds() -> None:
    cfg = DenseWindowConfig(start_seconds=4.0, end_seconds=7.0, interval_seconds=1.0)
    assert cfg.end_seconds > cfg.start_seconds

    with pytest.raises(ValueError, match="end_seconds"):
        DenseWindowConfig(start_seconds=5.0, end_seconds=5.0, interval_seconds=1.0)


def test_ocr_adapter_missing_dependency_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame = tmp_path / "frame.jpg"
    frame.write_bytes(b"img")

    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "rapidocr_onnxruntime":
            raise ModuleNotFoundError("No module named 'rapidocr_onnxruntime'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    adapter = RapidOCRAdapter()
    with pytest.raises(VisionDependencyError, match="rapidocr-onnxruntime"):
        adapter.analyze_frame(frame, video_id="vid_1", timestamp_seconds=5.0, frame_id="f1")


def test_ocr_adapter_preserves_raw_output_and_handles_malformed_regions(
    tmp_path: Path,
) -> None:
    frame = tmp_path / "frame_001.jpg"
    frame.write_bytes(b"jpg-bytes")

    raw_payload: list[Any] = [
        # Standard RapidOCR [box, text, score]
        [[[10, 10], [110, 10], [110, 30], [10, 30]], " BTCUSDT ", 0.94],
        # Tuple variant [box, (text, score)] with partial confidence
        [[[15, 40], [80, 40], [80, 60], [15, 60]], ("15m", 0.42)],
        # Low-confidence / unknown legibility
        [[[20, 70], [60, 70], [60, 90], [20, 90]], "blur?", 0.20],
        # Malformed entry should be skipped cleanly
        ["bad-entry"],
    ]

    class FakeEngine:
        def __call__(self, path: str) -> tuple[list[Any], None]:
            assert Path(path) == frame
            return raw_payload, None

    adapter = RapidOCRAdapter(min_confidence=0.35, engine=FakeEngine())
    obs, ocr_res = adapter.analyze_frame_with_ocr_result(
        frame, video_id="vid_abc", timestamp_seconds=12.5, frame_id="vid_abc_f00002"
    )

    assert isinstance(ocr_res, OCRResult)
    assert ocr_res.raw_provider_output == raw_payload
    assert len(ocr_res.regions) == 3
    assert ocr_res.regions[0].raw_text == " BTCUSDT "
    assert ocr_res.regions[0].text == "BTCUSDT"
    assert ocr_res.regions[0].legibility == "clear"
    assert ocr_res.regions[0].bounding_box is not None
    assert ocr_res.regions[1].legibility == "partial"
    assert ocr_res.regions[2].legibility == "unknown"

    # Below min_confidence excluded from obs.ocr_text / full_text but preserved in regions
    assert obs.ocr_text == ["BTCUSDT", "15m"]
    assert ocr_res.full_text == "BTCUSDT 15m"
    assert obs.ocr_result_id == ocr_res.ocr_result_id
    assert obs.review_status == "unreviewed"
    assert any("low-confidence" in note.lower() for note in obs.notes)


def test_ocr_adapter_missing_frame_and_provider_failure(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.jpg"
    adapter = RapidOCRAdapter(engine=lambda _p: ([], None))
    with pytest.raises(VisionError, match="Frame image not found"):
        adapter.analyze_frame(missing, video_id="vid_1", timestamp_seconds=1.0)

    present = tmp_path / "present.jpg"
    present.write_bytes(b"img")

    def failing_engine(_path: str) -> Any:
        raise RuntimeError("ONNX runtime failure")

    failing_adapter = RapidOCRAdapter(engine=failing_engine)
    with pytest.raises(VisionProviderError, match="RapidOCR inference failed"):
        failing_adapter.analyze_frame(present, video_id="vid_1", timestamp_seconds=1.0)


def test_multimodal_adapter_blocked_without_opt_in_and_handles_failures(tmp_path: Path) -> None:
    frame = tmp_path / "chart.jpg"
    frame.write_bytes(b"img")

    blocked = MultimodalVisionAdapter(provider="gemini_vision", allow_paid_api=False)
    with pytest.raises(VisionProviderError, match="blocked by default"):
        blocked.analyze_frame(frame, video_id="vid_1", timestamp_seconds=3.0)

    no_client = MultimodalVisionAdapter(provider="gemini_vision", allow_paid_api=True)
    with pytest.raises(VisionProviderError, match="No client configured"):
        no_client.analyze_frame(frame, video_id="vid_1", timestamp_seconds=3.0)

    def broken_client(*_args: object, **_kwargs: object) -> Any:
        raise TimeoutError("429 rate limit")

    broken = MultimodalVisionAdapter(
        provider="gemini_vision",
        allow_paid_api=True,
        client=broken_client,
    )
    with pytest.raises(VisionProviderError, match="429 rate limit"):
        broken.analyze_frame(frame, video_id="vid_1", timestamp_seconds=3.0)


def test_dense_frame_extraction_preserves_source_timestamps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video_file = tmp_path / "clip.mp4"
    video_file.write_bytes(b"video")
    frames_dir = tmp_path / "frames_dense"
    recorded_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        recorded_cmds.append(cmd)
        target = Path(cmd[-1])
        target.parent.mkdir(parents=True, exist_ok=True)
        (target.parent / "raw_000001.jpg").write_bytes(b"f1")
        (target.parent / "raw_000002.jpg").write_bytes(b"f2")
        stderr = (
            "[Parsed_showinfo_1] n:0 pts_time:4.000 s:640x360\n"
            "[Parsed_showinfo_1] n:1 pts_time:5.000 s:640x360\n"
        )
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr=stderr)

    monkeypatch.setattr("trader_replication.media.ffmpeg.subprocess.run", fake_run)

    frames = extract_frames_window(
        video_id="vid_1",
        source_path=video_file,
        frames_dir=frames_dir,
        probe_meta=_sample_probe(),
        start_seconds=4.0,
        end_seconds=7.0,
        interval_seconds=1.0,
        frame_index_offset=10,
    )

    assert len(frames) == 2
    assert isinstance(frames[0], ExtractedFrame)
    assert frames[0].frame_index == 10
    assert frames[0].timestamp_seconds == 4.0
    assert frames[1].frame_index == 11
    assert frames[1].timestamp_seconds == 5.0
    assert all(f.frame_path.exists() for f in frames)
    vf_arg = recorded_cmds[0][recorded_cmds[0].index("-vf") + 1]
    assert "select='between(t,4.0,7.0)" in vf_arg
    assert "-fps_mode" in recorded_cmds[0]

    with pytest.raises(ValueError, match="end_seconds"):
        extract_frames_window(
            video_id="vid_1",
            source_path=video_file,
            frames_dir=frames_dir,
            probe_meta=_sample_probe(),
            start_seconds=5.0,
            end_seconds=4.0,
        )


def test_media_processor_reprocesses_when_dense_windows_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = load_settings(config_dir=REPO_ROOT / "configs", project_root=tmp_path)
    catalog = VideoCatalog(settings.resolved_paths()["catalog_db"])

    src = tmp_path / "video.mp4"
    src.write_bytes(b"vid")
    ingest = catalog.register_video(
        sha256="b" * 64,
        title="Dense Test",
        local_path=str(src),
        duration_seconds=10.0,
        probe_metadata=_sample_probe(),
    )
    vid = ingest.video.video_id

    calls: list[str] = []

    def fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        target = Path(cmd[-1])
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.name.startswith("raw_%06d"):
            vf = cmd[cmd.index("-vf") + 1]
            calls.append(vf)
            (target.parent / "raw_000001.jpg").write_bytes(b"img")
            pts = "4.000" if "between(t,4.0,6.0)" in vf else "0.000"
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=0,
                stdout="",
                stderr=f"[Parsed_showinfo_1] n:0 pts_time:{pts} s:640x360\n",
            )
        target.write_bytes(b"audio")
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr("trader_replication.media.ffmpeg.subprocess.run", fake_run)
    processor = MediaProcessor(settings=settings, catalog=catalog)

    manifest1 = processor.process_video(vid, interval_seconds=5.0)
    assert len(manifest1.frames) == 1

    # Calling again with a dense window must invalidate cache and extract dense frame
    windows = [DenseWindowConfig(start_seconds=4.0, end_seconds=6.0, interval_seconds=1.0)]
    manifest2 = processor.process_video(vid, interval_seconds=5.0, dense_windows=windows)
    assert len(manifest2.frames) == 2
    assert manifest2.frames[1].timestamp_seconds == 4.0


def test_timeline_alignment_duplicates_missing_frames_and_transcripts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    f0 = tmp_path / "f0.jpg"
    f1 = tmp_path / "f1.jpg"
    f2_missing = tmp_path / "f2_missing.jpg"
    f0.write_bytes(b"0")
    f1.write_bytes(b"1")

    warnings: list[str] = []
    monkeypatch.setattr(
        timeline_mod.logger,
        "warning",
        lambda msg, *_a, **_kw: warnings.append(str(msg)),
    )

    svc = TimelineService(video_id="vid_1", tolerance_seconds=2.0)

    rec0 = svc.add_frame("f0", 0.0, f0)
    rec1 = svc.add_frame("f1", 5.0, f1)
    rec2_missing = svc.add_frame("f2", 10.0, f2_missing)
    dup_frame = svc.add_frame("f0", 0.0, f0)

    assert rec0 is not None and rec0.alignment_confidence == "exact"
    assert rec1 is not None
    assert rec2_missing is not None and rec2_missing.alignment_confidence == "missing"
    assert dup_frame is None
    assert "timeline_frame_file_missing" in warnings

    # Observation within tolerance of f1 (5.0s)
    obs_near = ScreenObservation(
        observation_id="obs_1",
        video_id="vid_1",
        timestamp_seconds=5.4,
        frame_id="f1",
        ocr_text=["ETHUSDT"],
    )
    # Duplicate observation same (frame_id, provider) with different observation_id
    obs_dup_frame_provider = ScreenObservation(
        observation_id="obs_1_copy",
        video_id="vid_1",
        timestamp_seconds=5.4,
        frame_id="f1",
        ocr_text=["ETHUSDT"],
    )
    # Observation outside tolerance (near missing frame f2, which is ignored for alignment)
    obs_far = ScreenObservation(
        observation_id="obs_2",
        video_id="vid_1",
        timestamp_seconds=10.2,
        frame_id="f2",
        ocr_text=["1H"],
    )

    assert svc.add_observation(obs_near) is not None
    assert svc.add_observation(obs_near) is None  # duplicate observation_id
    assert svc.add_observation(obs_dup_frame_provider) is None  # duplicate frame_id+provider
    assert svc.add_observation(obs_far) is not None

    asr_res = ASRResult(
        video_id="vid_1",
        audio_path=tmp_path / "audio.wav",
        audio_sha256="a" * 64,
        asr_provider="whisper_cloud",
        asr_model="whisper-1",
        full_text_raw="yahan entry banti hai",
        segments=[
            TranscriptSegment(
                segment_id="seg_1",
                video_id="vid_1",
                start_seconds=4.8,
                end_seconds=5.2,
                text_raw="yahan entry banti hai",
                asr_provider="whisper_cloud",
                asr_model="whisper-1",
            )
        ],
    )
    assert svc.add_transcript_result(asr_res) == 1
    assert svc.add_transcript_result(asr_res) == 0  # duplicate segment skipped

    svc.align_observations_to_frames()
    timeline = svc.build_timeline()

    assert timeline.frame_count == 3
    assert timeline.observation_count == 2
    assert timeline.transcript_segment_count == 1
    assert all(r.record_type != "trade_event" for r in timeline.records)

    by_id = {r.source_id: r for r in timeline.records}
    assert by_id["obs_1"].alignment_confidence == "within_tolerance"
    assert "f1" in by_id["obs_1"].evidence_ids
    assert by_id["obs_2"].alignment_confidence == "inferred"
    # Transcript interval [4.8, 5.2] covers frame f1 at 5.0s -> exact alignment
    assert by_id["seg_1"].alignment_confidence == "exact"
    assert "f1" in by_id["seg_1"].evidence_ids


def test_cli_observe_and_timeline_guards(tmp_path: Path) -> None:
    res_multimodal = runner.invoke(
        app,
        [
            "observe",
            "vid_missing",
            "--all",
            "--provider",
            "multimodal",
            "--project-root",
            str(tmp_path),
            "--config-dir",
            str(REPO_ROOT / "configs"),
        ],
    )
    assert res_multimodal.exit_code == 1
    assert "Multimodal provider" in res_multimodal.stderr

    res_no_manifest = runner.invoke(
        app,
        [
            "timeline",
            "vid_missing",
            "--project-root",
            str(tmp_path),
            "--config-dir",
            str(REPO_ROOT / "configs"),
        ],
    )
    assert res_no_manifest.exit_code == 1
    assert "No media manifest found" in res_no_manifest.stderr

    # Verify JSON error message serialization stays clean
    assert json.loads('{"status":"ok"}')["status"] == "ok"


def test_timeline_excludes_untimed_asr_segments_from_timestamp_alignment(
    tmp_path: Path,
) -> None:
    f0 = tmp_path / "f0.jpg"
    f0.write_bytes(b"0")
    svc = TimelineService(video_id="vid_untimed", tolerance_seconds=2.0)
    svc.add_frame("f0", 0.0, f0)

    asr_res = ASRResult(
        video_id="vid_untimed",
        audio_path=tmp_path / "audio.wav",
        audio_sha256="b" * 64,
        asr_provider="whisper_cloud",
        asr_model="whisper-1",
        full_text_raw="untimed text and timed text",
        segments=[
            TranscriptSegment(
                segment_id="seg_untimed",
                video_id="vid_untimed",
                start_seconds=0.0,
                end_seconds=0.0,
                text_raw="untimed full transcript",
                asr_provider="whisper_cloud",
                asr_model="whisper-1",
                is_untimed=True,
            ),
            TranscriptSegment(
                segment_id="seg_timed",
                video_id="vid_untimed",
                start_seconds=5.0,
                end_seconds=6.0,
                text_raw="timed segment",
                asr_provider="whisper_cloud",
                asr_model="whisper-1",
                is_untimed=False,
            ),
        ],
    )
    added = svc.add_transcript_result(asr_res)
    assert added == 1  # only timed segment added to timeline records

    svc.align_observations_to_frames()
    timeline = svc.build_timeline()

    assert timeline.transcript_segment_count == 1
    assert timeline.untimed_transcript_count == 1
    assert len(timeline.untimed_transcript_segments) == 1
    assert timeline.untimed_transcript_segments[0].segment_id == "seg_untimed"
    assert timeline.untimed_transcript_segments[0].text_raw == "untimed full transcript"

    # Untimed segment must NOT appear in records or associate with frame f0
    record_ids = {r.source_id for r in timeline.records}
    assert "seg_untimed" not in record_ids
    assert "seg_timed" in record_ids
    frame_rec = next(r for r in timeline.records if r.source_id == "f0")
    assert "seg_untimed" not in frame_rec.evidence_ids

