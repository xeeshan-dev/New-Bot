"""Typed schemas for source videos, media artifacts, and catalog records."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

SourceType = Literal["livestream", "recording", "tutorial", "recap", "unknown"]
AccessBasis = Literal["user_provided", "permitted_download", "transcript_only"]
ProcessingStatus = Literal["queued", "processing", "complete", "failed"]


def utc_now() -> datetime:
    """Return current UTC timestamp."""
    return datetime.now(tz=UTC)


class VideoProbeMetadata(BaseModel):
    """Structured metadata extracted by ffprobe."""

    duration_seconds: float = Field(ge=0.0)
    format_name: str | None = None
    size_bytes: int | None = Field(default=None, ge=0)
    bit_rate: int | None = Field(default=None, ge=0)
    has_video: bool = False
    has_audio: bool = False
    video_codec: str | None = None
    width: int | None = Field(default=None, gt=0)
    height: int | None = Field(default=None, gt=0)
    fps: float | None = Field(default=None, gt=0.0)
    audio_codec: str | None = None
    audio_sample_rate: int | None = Field(default=None, gt=0)
    audio_channels: int | None = Field(default=None, gt=0)
    tags: dict[str, str] = Field(default_factory=dict)


class SourceVideo(BaseModel):
    """Catalog entry for a source video matching PROJECT_SPEC Section 6.1."""

    video_id: str
    source_url: str | None = None
    local_path: str | None = None
    title: str
    channel: str = "unknown"
    published_at: str | None = None
    duration_seconds: float = Field(default=0.0, ge=0.0)
    source_type: SourceType = "unknown"
    access_basis: AccessBasis = "user_provided"
    sha256: str
    processing_status: ProcessingStatus = "queued"
    probe_metadata: VideoProbeMetadata | None = None
    error_message: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class IngestResult(BaseModel):
    """Result returned when registering a source video."""

    video: SourceVideo
    deduplicated: bool = False


class AudioArtifact(BaseModel):
    """Extracted audio artifact metadata."""

    video_id: str
    asr_audio_path: Path
    original_audio_path: Path | None = None
    sample_rate_hz: int = Field(gt=0)
    channels: int = Field(gt=0)
    audio_format: str
    codec: str
    duration_seconds: float = Field(ge=0.0)
    extraction_params: dict[str, Any] = Field(default_factory=dict)


class ExtractedFrame(BaseModel):
    """Timestamped frame sampled from a source video."""

    frame_id: str
    video_id: str
    frame_index: int = Field(ge=0)
    timestamp_seconds: float = Field(ge=0.0)
    frame_path: Path
    width: int | None = Field(default=None, gt=0)
    height: int | None = Field(default=None, gt=0)
    extraction_params: dict[str, Any] = Field(default_factory=dict)


class MediaManifest(BaseModel):
    """Reproducible manifest of all media outputs generated for a source video."""

    video_id: str
    source_sha256: str
    source_path: Path
    duration_seconds: float = Field(ge=0.0)
    audio: AudioArtifact | None = None
    frames: list[ExtractedFrame] = Field(default_factory=list)
    extraction_params: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)
