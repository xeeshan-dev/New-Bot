"""FFprobe metadata extraction."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from trader_replication.schemas.media import VideoProbeMetadata


class MediaProcessingError(RuntimeError):
    """Raised when ffprobe or ffmpeg fails or produces invalid output."""


def _parse_rate(rate_str: str | None) -> float | None:
    if not rate_str or rate_str in {"0/0", "N/A"}:
        return None
    if "/" in rate_str:
        num_s, den_s = rate_str.split("/", maxsplit=1)
        try:
            num = float(num_s)
            den = float(den_s)
            return round(num / den, 6) if den > 0 else None
        except ValueError:
            return None
    try:
        val = float(rate_str)
        return val if val > 0 else None
    except ValueError:
        return None


def _parse_int(value: Any) -> int | None:
    if value is None or value == "N/A":
        return None
    try:
        parsed = int(value)
        return parsed if parsed > 0 else None
    except (TypeError, ValueError):
        return None


def _parse_float(value: Any) -> float | None:
    if value is None or value == "N/A":
        return None
    try:
        parsed = float(value)
        return parsed if parsed >= 0.0 else None
    except (TypeError, ValueError):
        return None


def probe_video(video_path: Path, ffprobe_bin: str = "ffprobe") -> VideoProbeMetadata:
    """Extract stream and container metadata from a media file via ffprobe."""
    if not video_path.exists() or not video_path.is_file():
        raise MediaProcessingError(f"Media file does not exist: {video_path}")

    resolved_bin = shutil.which(ffprobe_bin) or ffprobe_bin
    cmd = [
        resolved_bin,
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(video_path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except FileNotFoundError as exc:
        raise MediaProcessingError(f"ffprobe executable not found: {ffprobe_bin}") from exc

    if proc.returncode != 0:
        stderr = proc.stderr.strip() or "unknown ffprobe error"
        raise MediaProcessingError(f"ffprobe failed for {video_path}: {stderr}")

    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise MediaProcessingError(f"Invalid JSON returned by ffprobe for {video_path}") from exc

    fmt: dict[str, Any] = payload.get("format") or {}
    streams: list[dict[str, Any]] = payload.get("streams") or []

    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    duration = _parse_float(fmt.get("duration"))
    if duration is None and video_stream is not None:
        duration = _parse_float(video_stream.get("duration"))
    if duration is None and audio_stream is not None:
        duration = _parse_float(audio_stream.get("duration"))

    raw_tags = fmt.get("tags") or {}
    tags = {str(k): str(v) for k, v in raw_tags.items() if v is not None}

    fps = None
    if video_stream is not None:
        fps = _parse_rate(video_stream.get("avg_frame_rate")) or _parse_rate(
            video_stream.get("r_frame_rate")
        )

    return VideoProbeMetadata(
        duration_seconds=duration or 0.0,
        format_name=fmt.get("format_name"),
        size_bytes=_parse_int(fmt.get("size")),
        bit_rate=_parse_int(fmt.get("bit_rate")),
        has_video=video_stream is not None,
        has_audio=audio_stream is not None,
        video_codec=video_stream.get("codec_name") if video_stream else None,
        width=_parse_int(video_stream.get("width")) if video_stream else None,
        height=_parse_int(video_stream.get("height")) if video_stream else None,
        fps=fps,
        audio_codec=audio_stream.get("codec_name") if audio_stream else None,
        audio_sample_rate=_parse_int(audio_stream.get("sample_rate")) if audio_stream else None,
        audio_channels=_parse_int(audio_stream.get("channels")) if audio_stream else None,
        tags=tags,
    )
