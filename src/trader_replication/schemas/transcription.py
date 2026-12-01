"""Typed Pydantic schemas for ASR transcripts, reference transcripts, and evaluations."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

SpeakerType = Literal["trader", "guest", "unknown"]
SegmentReviewStatus = Literal["unreviewed", "verified", "corrected"]
AnnotationStatus = Literal["template", "draft", "verified"]


def utc_now() -> datetime:
    """Return current UTC timestamp."""
    return datetime.now(tz=UTC)


class TranscriptSegment(BaseModel):
    """Timestamped transcript segment matching PROJECT_SPEC Section 6.2."""

    segment_id: str
    video_id: str
    start_seconds: float = Field(ge=0.0)
    end_seconds: float = Field(ge=0.0)
    text_raw: str
    text_normalized: str | None = None
    language_tags: list[str] = Field(default_factory=lambda: ["ur", "en"])
    speaker: SpeakerType = "unknown"
    asr_provider: str
    asr_model: str
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    is_untimed: bool = False
    review_status: SegmentReviewStatus = "unreviewed"

    @model_validator(mode="after")
    def _validate_time_order(self) -> TranscriptSegment:
        if self.end_seconds < self.start_seconds:
            raise ValueError(
                f"end_seconds ({self.end_seconds}) must be >= start_seconds ({self.start_seconds})."
            )
        return self


class ASRResult(BaseModel):
    """Complete ASR transcription output including non-secret config and raw provider payload."""

    video_id: str
    audio_path: Path
    audio_sha256: str
    asr_provider: str
    asr_model: str
    provider_config: dict[str, Any] = Field(default_factory=dict)
    raw_response: dict[str, Any] | list[Any] | None = None
    segments: list[TranscriptSegment] = Field(default_factory=list)
    full_text_raw: str
    created_at: datetime = Field(default_factory=utc_now)


class ReferenceSegment(BaseModel):
    """Human-annotated reference transcript segment for ASR evaluation."""

    segment_id: str
    start_seconds: float | None = Field(default=None, ge=0.0)
    end_seconds: float | None = Field(default=None, ge=0.0)
    text: str
    speaker: SpeakerType = "unknown"
    language_tags: list[str] = Field(default_factory=lambda: ["ur", "en"])
    critical_terms: list[str] = Field(default_factory=list)
    numbers: list[str] = Field(default_factory=list)
    has_negation: bool | None = None
    notes: str = ""

    @model_validator(mode="after")
    def _validate_timestamps(self) -> ReferenceSegment:
        if (self.start_seconds is None) != (self.end_seconds is None):
            raise ValueError("start_seconds and end_seconds must both be set or both be null.")
        if (
            self.start_seconds is not None
            and self.end_seconds is not None
            and self.end_seconds < self.start_seconds
        ):
            raise ValueError(
                f"end_seconds ({self.end_seconds}) must be >= start_seconds ({self.start_seconds})."
            )
        return self


class ReferenceTranscript(BaseModel):
    """Human-verified ground-truth transcript used for ASR provider evaluation."""

    schema_version: str = "1.0"
    video_id: str
    audio_path: str
    audio_sha256: str | None = None
    annotator: str = ""
    language_notes: str = ""
    annotation_status: AnnotationStatus = "template"
    segments: list[ReferenceSegment] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)

    @property
    def full_text(self) -> str:
        """Concatenate non-empty segment texts in order."""
        return " ".join(seg.text.strip() for seg in self.segments if seg.text.strip())


class NormalizationRulesSummary(BaseModel):
    """Documented evaluation normalization configuration."""

    unicode_form: str = "NFKC"
    canonicalize_arabic_urdu_variants: bool = True
    strip_urdu_diacritics: bool = True
    lowercase_latin: bool = True
    strip_punctuation_preserve_decimals: bool = True
    collapse_whitespace: bool = True


class NormalizedTranscriptOutput(BaseModel):
    """Evaluation-normalized transcript output stored separately from text_raw."""

    video_id: str
    asr_provider: str
    asr_model: str
    rules: NormalizationRulesSummary
    full_text_normalized: str
    word_tokens: list[str] = Field(default_factory=list)
    segment_texts_normalized: list[str] = Field(default_factory=list)


class ErrorRateBreakdown(BaseModel):
    """Word or character Levenshtein edit breakdown."""

    rate: float | None = None
    substitutions: int = Field(ge=0)
    deletions: int = Field(ge=0)
    insertions: int = Field(ge=0)
    reference_count: int = Field(ge=0)
    hypothesis_count: int = Field(ge=0)


class AccuracyMetric(BaseModel):
    """Matched vs expected counts for domain-critical elements."""

    accuracy: float | None = None
    matched_count: int = Field(ge=0)
    expected_count: int = Field(ge=0)
    hypothesis_count: int = Field(ge=0)
    expected_items: list[str] = Field(default_factory=list)
    matched_items: list[str] = Field(default_factory=list)
    missed_items: list[str] = Field(default_factory=list)


class TimestampQualityMetrics(BaseModel):
    """Timestamp sanity and alignment metrics against timed reference segments."""

    applicable: bool = False
    reason: str | None = None
    monotonic_timestamps: bool = True
    non_negative_timestamps: bool = True
    segment_count_hypothesis: int = Field(ge=0)
    segment_count_reference: int = Field(ge=0)
    matched_segment_count: int = Field(default=0, ge=0)
    reference_coverage_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    mean_abs_start_error_seconds: float | None = Field(default=None, ge=0.0)
    mean_abs_end_error_seconds: float | None = Field(default=None, ge=0.0)
    max_boundary_error_seconds: float | None = Field(default=None, ge=0.0)


class ProviderEvaluationResult(BaseModel):
    """Full evaluation metrics and artifact links for a single ASR provider run."""

    asr_provider: str
    asr_model: str
    wer: ErrorRateBreakdown
    cer: ErrorRateBreakdown
    trading_term_accuracy: AccuracyMetric
    numeric_accuracy: AccuracyMetric
    negation_accuracy: AccuracyMetric
    timestamp_quality: TimestampQualityMetrics
    raw_response_path: Path
    transcript_raw_path: Path
    transcript_normalized_path: Path
    provider_config_path: Path
    error_message: str | None = None


class ASREvaluationReport(BaseModel):
    """Reproducible multi-provider ASR evaluation summary."""

    eval_run_id: str
    video_id: str
    audio_path: Path
    audio_sha256: str
    reference_path: Path
    reference_sha256: str
    reference_status: AnnotationStatus
    normalization_rules: NormalizationRulesSummary
    provider_results: list[ProviderEvaluationResult] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)
