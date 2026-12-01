"""FFmpeg audio and timestamp-preserving frame extraction."""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from trader_replication.media.ffprobe import MediaProcessingError
from trader_replication.schemas.media import AudioArtifact, ExtractedFrame, VideoProbeMetadata

_SHOWINFO_RE = re.compile(
    r"pts_time:(?P<pts>[0-9]+(?:\.[0-9]+)?)"
    r"(?:.*?\bs:(?P<width>\d+)x(?P<height>\d+))?"
)

_CODEC_EXT_MAP = {
    "aac": "m4a",
    "mp3": "mp3",
    "opus": "opus",
    "vorbis": "ogg",
    "flac": "flac",
    "pcm_s16le": "wav",
    "pcm_s24le": "wav",
}


@dataclass(frozen=True)
class ShowInfoFrame:
    """Parsed timestamp and dimensions from FFmpeg showinfo filter."""

    pts_seconds: float
    width: int | None
    height: int | None


def parse_showinfo_output(stderr: str) -> list[ShowInfoFrame]:
    """Extract per-frame presentation timestamps and dimensions from FFmpeg stderr."""
    entries: list[ShowInfoFrame] = []
    for line in stderr.splitlines():
        if "showinfo" not in line:
            continue
        match = _SHOWINFO_RE.search(line)
        if not match:
            continue
        pts = float(match.group("pts"))
        width = int(match.group("width")) if match.group("width") else None
        height = int(match.group("height")) if match.group("height") else None
        entries.append(ShowInfoFrame(pts_seconds=pts, width=width, height=height))
    return entries


def _run_ffmpeg(cmd: list[str], ffmpeg_bin: str) -> subprocess.CompletedProcess[str]:
    resolved_bin = shutil.which(ffmpeg_bin) or ffmpeg_bin
    full_cmd = [resolved_bin, *cmd[1:]] if cmd[0] == ffmpeg_bin else cmd
    try:
        proc = subprocess.run(full_cmd, capture_output=True, text=True, check=False)
    except FileNotFoundError as exc:
        raise MediaProcessingError(f"ffmpeg executable not found: {ffmpeg_bin}") from exc
    if proc.returncode != 0:
        stderr = proc.stderr.strip() or "unknown ffmpeg error"
        raise MediaProcessingError(f"ffmpeg command failed: {stderr}")
    return proc


def extract_audio(
    *,
    video_id: str,
    source_path: Path,
    output_dir: Path,
    probe_meta: VideoProbeMetadata,
    ffmpeg_bin: str = "ffmpeg",
    sample_rate_hz: int = 16000,
    channels: int = 1,
    audio_format: str = "wav",
    codec: str = "pcm_s16le",
    preserve_original_audio: bool = True,
) -> AudioArtifact | None:
    """Extract ASR-ready mono 16 kHz WAV and optionally copy the original audio stream."""
    if not probe_meta.has_audio:
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    asr_audio_path = output_dir / f"audio_{sample_rate_hz // 1000}k_mono.{audio_format}"
    tmp_asr_path = output_dir / f".tmp_asr.{audio_format}"

    if not asr_audio_path.exists():
        if tmp_asr_path.exists():
            tmp_asr_path.unlink()
        cmd = [
            ffmpeg_bin,
            "-y",
            "-v",
            "error",
            "-i",
            str(source_path),
            "-vn",
            "-ac",
            str(channels),
            "-ar",
            str(sample_rate_hz),
            "-c:a",
            codec,
            str(tmp_asr_path),
        ]
        _run_ffmpeg(cmd, ffmpeg_bin)
        if not tmp_asr_path.exists():
            raise MediaProcessingError(f"ffmpeg did not produce ASR audio file: {tmp_asr_path}")
        tmp_asr_path.replace(asr_audio_path)

    original_audio_path: Path | None = None
    if preserve_original_audio:
        orig_ext = _CODEC_EXT_MAP.get(probe_meta.audio_codec or "", "mka")
        candidate_orig = output_dir / f"audio_original.{orig_ext}"
        tmp_orig = output_dir / f".tmp_original.{orig_ext}"
        if not candidate_orig.exists():
            if tmp_orig.exists():
                tmp_orig.unlink()
            orig_cmd = [
                ffmpeg_bin,
                "-y",
                "-v",
                "error",
                "-i",
                str(source_path),
                "-vn",
                "-c:a",
                "copy",
                str(tmp_orig),
            ]
            _run_ffmpeg(orig_cmd, ffmpeg_bin)
            if not tmp_orig.exists():
                raise MediaProcessingError(
                    f"ffmpeg did not produce original audio copy: {tmp_orig}"
                )
            tmp_orig.replace(candidate_orig)
        original_audio_path = candidate_orig

    return AudioArtifact(
        video_id=video_id,
        asr_audio_path=asr_audio_path,
        original_audio_path=original_audio_path,
        sample_rate_hz=sample_rate_hz,
        channels=channels,
        audio_format=audio_format,
        codec=codec,
        duration_seconds=probe_meta.duration_seconds,
        extraction_params={
            "sample_rate_hz": sample_rate_hz,
            "channels": channels,
            "audio_format": audio_format,
            "codec": codec,
            "preserve_original_audio": preserve_original_audio,
        },
    )


def extract_frames(
    *,
    video_id: str,
    source_path: Path,
    frames_dir: Path,
    probe_meta: VideoProbeMetadata,
    ffmpeg_bin: str = "ffmpeg",
    interval_seconds: float = 5.0,
    image_format: str = "jpg",
    quality: int = 2,
) -> list[ExtractedFrame]:
    """Sample timestamped frames at a coarse interval using FFmpeg fps+showinfo."""
    if not probe_meta.has_video:
        return []
    if interval_seconds <= 0:
        raise ValueError("interval_seconds must be positive")

    staging_dir = frames_dir.parent / ".frames_staging"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    pattern = str(staging_dir / f"raw_%06d.{image_format}")
    vf_expr = f"fps=1/{interval_seconds},showinfo"
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "info",
        "-i",
        str(source_path),
        "-vf",
        vf_expr,
        "-fps_mode",
        "vfr",
    ]
    if image_format == "jpg":
        cmd.extend(["-q:v", str(quality)])
    cmd.append(pattern)

    proc = _run_ffmpeg(cmd, ffmpeg_bin)
    staged_files = sorted(staging_dir.glob(f"raw_*.{image_format}"))
    if not staged_files:
        shutil.rmtree(staging_dir, ignore_errors=True)
        return []

    showinfo_frames = parse_showinfo_output(proc.stderr)
    if len(showinfo_frames) != len(staged_files):
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise MediaProcessingError(
            f"Timestamp mismatch: extracted {len(staged_files)} frames "
            f"but parsed {len(showinfo_frames)} showinfo timestamps."
        )

    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True, exist_ok=True)

    extraction_params = {
        "interval_seconds": interval_seconds,
        "image_format": image_format,
        "quality": quality,
        "vf": vf_expr,
    }
    results: list[ExtractedFrame] = []
    for idx, (staged_file, info) in enumerate(zip(staged_files, showinfo_frames, strict=True)):
        pts = round(info.pts_seconds, 6)
        dest_name = f"frame_{idx:05d}_t{pts:010.3f}s.{image_format}"
        dest_path = frames_dir / dest_name
        staged_file.replace(dest_path)
        results.append(
            ExtractedFrame(
                frame_id=f"{video_id}_f{idx:05d}",
                video_id=video_id,
                frame_index=idx,
                timestamp_seconds=pts,
                frame_path=dest_path,
                width=info.width or probe_meta.width,
                height=info.height or probe_meta.height,
                extraction_params=extraction_params,
            )
        )

    shutil.rmtree(staging_dir, ignore_errors=True)
    return results


def extract_frames_window(
    *,
    video_id: str,
    source_path: Path,
    frames_dir: Path,
    probe_meta: VideoProbeMetadata,
    start_seconds: float,
    end_seconds: float,
    ffmpeg_bin: str = "ffmpeg",
    interval_seconds: float = 1.0,
    image_format: str = "jpg",
    quality: int = 2,
    frame_index_offset: int = 0,
) -> list[ExtractedFrame]:
    """Dense frame extraction for a time window using the ``select`` filter.

    Uses ``select='between(t,start,end)'`` instead of input-seeking flags so that
    ``pts_time`` values reported by ``showinfo`` match the original source clock
    exactly.  The caller is responsible for supplying a non-overlapping
    ``frame_index_offset`` when combining multiple windows with coarse frames.
    """
    if not probe_meta.has_video:
        return []
    if start_seconds < 0:
        raise ValueError("start_seconds must be >= 0")
    if end_seconds <= start_seconds:
        raise ValueError("end_seconds must be greater than start_seconds")
    if interval_seconds <= 0:
        raise ValueError("interval_seconds must be positive")

    staging_dir = frames_dir.parent / ".frames_window_staging"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    pattern = str(staging_dir / f"raw_%06d.{image_format}")
    # select filter: emit only frames where t is in [start, end] AND at least
    # interval_seconds have elapsed since the last selected frame.
    select_expr = (
        f"select='between(t,{start_seconds},{end_seconds})"
        f"*(isnan(prev_selected_t)+gte(t-prev_selected_t,{interval_seconds}))',"
        "showinfo"
    )
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "info",
        "-i",
        str(source_path),
        "-vf",
        select_expr,
        "-fps_mode",
        "vfr",
    ]
    if image_format == "jpg":
        cmd.extend(["-q:v", str(quality)])
    cmd.append(pattern)

    proc = _run_ffmpeg(cmd, ffmpeg_bin)
    staged_files = sorted(staging_dir.glob(f"raw_*.{image_format}"))
    if not staged_files:
        shutil.rmtree(staging_dir, ignore_errors=True)
        return []

    showinfo_frames = parse_showinfo_output(proc.stderr)
    if len(showinfo_frames) != len(staged_files):
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise MediaProcessingError(
            f"Window timestamp mismatch: {len(staged_files)} frames but "
            f"{len(showinfo_frames)} showinfo timestamps "
            f"(window {start_seconds}–{end_seconds}s)."
        )

    frames_dir.mkdir(parents=True, exist_ok=True)

    extraction_params = {
        "mode": "dense_window",
        "start_seconds": start_seconds,
        "end_seconds": end_seconds,
        "interval_seconds": interval_seconds,
        "image_format": image_format,
        "quality": quality,
    }
    results: list[ExtractedFrame] = []
    for local_idx, (staged_file, info) in enumerate(
        zip(staged_files, showinfo_frames, strict=True)
    ):
        abs_idx = frame_index_offset + local_idx
        pts = round(info.pts_seconds, 6)
        dest_name = f"frame_{abs_idx:05d}_t{pts:010.3f}s_dense.{image_format}"
        dest_path = frames_dir / dest_name
        staged_file.replace(dest_path)
        results.append(
            ExtractedFrame(
                frame_id=f"{video_id}_f{abs_idx:05d}_dense",
                video_id=video_id,
                frame_index=abs_idx,
                timestamp_seconds=pts,
                frame_path=dest_path,
                width=info.width or probe_meta.width,
                height=info.height or probe_meta.height,
                extraction_params=extraction_params,
            )
        )

    shutil.rmtree(staging_dir, ignore_errors=True)
    return results
