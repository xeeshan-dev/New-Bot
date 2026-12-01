"""Typed schemas for screen observations, OCR results, visual events, and timeline records.

Separation principle: OCR/vision output never automatically becomes a confirmed
strategy rule or trade.  All observations carry review_status and must be
explicitly verified before use by the strategy engine.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from trader_replication.schemas.transcription import TranscriptSegment

# ---------------------------------------------------------------------------
# Literals / enums
# ---------------------------------------------------------------------------

LegibilityStatus = Literal["clear", "partial", "unknown"]

VisualEventType = Literal[
    "chart_visible",
    "order_panel_visible",
    "annotation_visible",
    "symbol_legible",
    "timeframe_legible",
    "indicator_visible",
    "price_level_visible",
    "unknown",
]

ObservationReviewStatus = Literal["unreviewed", "verified", "needs_review"]

TimelineRecordType = Literal["frame", "observation", "transcript_segment", "trade_event"]

AlignmentConfidence = Literal["exact", "within_tolerance", "inferred", "missing"]


def _utc_now() -> datetime:
    return datetime.now(tz=UTC)


# ---------------------------------------------------------------------------
# OCR primitives
# ---------------------------------------------------------------------------


class BoundingBox(BaseModel):
    """Four-corner bounding box as returned by OCR (pixel coordinates, TL origin)."""

    x0: float = Field(ge=0.0, description="Left edge in pixels.")
    y0: float = Field(ge=0.0, description="Top edge in pixels.")
    x1: float = Field(ge=0.0, description="Right edge in pixels.")
    y1: float = Field(ge=0.0, description="Bottom edge in pixels.")


class OCRTextRegion(BaseModel):
    """Single text detection region from an OCR pass.

    ``raw_text`` is the unmodified provider output; ``text`` may have trivial
    whitespace normalisation applied.  Confidence is provider-native (0.0-1.0).
    """

    text: str
    raw_text: str
    confidence: float = Field(ge=0.0, le=1.0, description="Provider-native confidence (0-1).")
    bounding_box: BoundingBox | None = None
    legibility: LegibilityStatus = "unknown"


class OCRResult(BaseModel):
    """Full OCR result for one extracted video frame.

    ``raw_provider_output`` is stored verbatim (as returned by the OCR library)
    so that the structured ``regions`` list can always be regenerated or audited.
    """

    ocr_result_id: str
    frame_id: str
    video_id: str
    timestamp_seconds: float = Field(ge=0.0)
    raw_provider_output: list[Any] = Field(
        default_factory=list,
        description="Verbatim provider output preserved separately from structured regions.",
    )
    regions: list[OCRTextRegion] = Field(default_factory=list)
    full_text: str = ""
    provider: str = "rapidocr_onnx"
    provider_version: str | None = None
    ocr_params: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=_utc_now)


# ---------------------------------------------------------------------------
# Screen observation (PROJECT_SPEC Section 6.3)
# ---------------------------------------------------------------------------


class EvidenceValue(BaseModel):
    """A value with an associated confidence score.

    Use for asset symbol, timeframe, indicator names, etc. where the OCR or
    vision model has a numeric confidence.  Never infer trading intent here.
    """

    value: str
    confidence: float = Field(ge=0.0, le=1.0)
    source: Literal["ocr", "vision_llm", "human"] = "ocr"


class ScreenObservation(BaseModel):
    """Factual screen observation extracted from one video frame.

    Fields describe only *what is visible* on screen.  Trading intent, rule
    classification, or live-trade inference must NOT appear here - they belong
    to later pipeline stages that require explicit human approval.
    """

    observation_id: str
    video_id: str
    timestamp_seconds: float = Field(ge=0.0)
    frame_id: str | None = None
    frame_path: str | None = None

    # --- Observed visual content (factual, never inferred intent) ---
    asset: EvidenceValue | None = None
    timeframes: list[EvidenceValue] = Field(default_factory=list)
    indicators: list[EvidenceValue] = Field(default_factory=list)
    visible_levels: list[EvidenceValue] = Field(default_factory=list)
    order_annotations: list[str] = Field(default_factory=list)
    ocr_text: list[str] = Field(default_factory=list)
    visual_events: list[VisualEventType] = Field(default_factory=list)
    notes: list[str] = Field(
        default_factory=list,
        description="Human or automated annotations about ambiguities; never trading rules.",
    )

    # --- Provenance ---
    ocr_result_id: str | None = None
    provider: str = "rapidocr_onnx"
    review_status: ObservationReviewStatus = "unreviewed"
    created_at: datetime = Field(default_factory=_utc_now)


# ---------------------------------------------------------------------------
# Timeline records
# ---------------------------------------------------------------------------


class TimelineRecord(BaseModel):
    """Associates a pipeline artifact (frame, observation, transcript segment) with a timestamp.

    ``evidence_ids`` lists the IDs of all source artifacts that contributed
    to this record so provenance can be traced back to raw media.
    """

    record_id: str
    video_id: str
    timestamp_seconds: float = Field(ge=0.0)
    end_timestamp_seconds: float | None = Field(default=None, ge=0.0)
    record_type: TimelineRecordType
    source_id: str = Field(
        description="ID of the primary artifact (frame_id, observation_id, ...)."
    )
    evidence_ids: list[str] = Field(
        default_factory=list,
        description="All contributing artifact IDs for full provenance.",
    )
    alignment_confidence: AlignmentConfidence = "exact"
    alignment_tolerance_seconds: float = Field(
        default=0.0,
        ge=0.0,
        description="Seconds of tolerance used when alignment_confidence is 'within_tolerance'.",
    )
    created_at: datetime = Field(default_factory=_utc_now)


class VideoTimeline(BaseModel):
    """Complete evidence timeline associating video metadata and timestamped records.

    Combines catalog metadata, sampled frames, unreviewed/reviewed screen
    observations, and transcript segments when available.  Does NOT contain
    automatically inferred trade events or strategy rules.
    """

    video_id: str
    video_metadata: dict[str, Any] = Field(default_factory=dict)
    tolerance_seconds: float = Field(default=2.0, gt=0.0)
    frame_count: int = Field(default=0, ge=0)
    observation_count: int = Field(default=0, ge=0)
    transcript_segment_count: int = Field(default=0, ge=0)
    untimed_transcript_count: int = Field(default=0, ge=0)
    records: list[TimelineRecord] = Field(default_factory=list)
    untimed_transcript_segments: list[TranscriptSegment] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=_utc_now)
