"""Typed schemas for observed trade events, evidence provenance, and human review.

Design principles:
- Separate explicit statements, visual observations, and inferred interpretations.
- Never invent missing prices, quantities, directions, or timestamps.
- Do not treat confidence as a substitute for evidence.
- Persist reviewed events separately from unreviewed candidate events.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

TradeEventType = Literal[
    "setup_identified",
    "watching",
    "entry_intended",
    "entry_executed",
    "stop_loss_set",
    "stop_loss_modified",
    "take_profit_set",
    "take_profit_modified",
    "partial_close",
    "full_close",
    "position_management",
    "trade_cancelled",
    "no_trade",
    "post_trade_review",
    "uncertain",
]

TradeSide = Literal["long", "short", "unknown"]

TradeContextKind = Literal[
    "live_trade",
    "hypothetical_example",
    "chart_replay",
    "backtest_discussion",
    "uncertain",
]

LiveTradeStatus = Literal["yes", "no", "uncertain"]

EventReviewStatus = Literal[
    "unreviewed",
    "accepted",
    "corrected",
    "rejected",
    "uncertain",
]

ReviewDecisionType = Literal["accepted", "corrected", "rejected", "uncertain"]

EvidenceSourceKind = Literal[
    "explicit_statement",
    "visual_observation",
    "inferred_interpretation",
]

ConflictType = Literal[
    "contradictory_direction",
    "contradictory_price",
    "missing_details",
    "context_ambiguity",
    "timestamp_mismatch",
]


def _utc_now() -> datetime:
    return datetime.now(tz=UTC)


class EventEvidence(BaseModel):
    """Structured evidence linking a trade event to transcript/visual sources."""

    evidence_id: str
    source_kind: EvidenceSourceKind
    video_id: str
    timestamp_seconds: float = Field(ge=0.0)
    transcript_segment_ids: list[str] = Field(default_factory=list)
    frame_ids: list[str] = Field(default_factory=list)
    observation_ids: list[str] = Field(default_factory=list)
    quote_or_text: str | None = None
    note: str | None = None


class EventConflict(BaseModel):
    """Explicit record of contradictory or ambiguous evidence on a candidate event."""

    conflict_type: ConflictType
    description: str
    conflicting_evidence_ids: list[str] = Field(default_factory=list)


class TradeEvent(BaseModel):
    """Evidence-backed observed trade event (candidate or reviewed).

    Does NOT represent a strategy rule; conversion to rules happens in Milestone 5
    only after human review.
    """

    event_id: str
    video_id: str
    trade_id: str | None = None
    timestamp_seconds: float = Field(ge=0.0)
    event_type: TradeEventType
    asset: str = "unknown"
    side: TradeSide = "unknown"
    price: float | None = Field(default=None, gt=0.0)
    quantity: float | None = Field(default=None, gt=0.0)
    stop_loss: float | None = Field(default=None, gt=0.0)
    take_profit: float | None = Field(default=None, gt=0.0)
    context_kind: TradeContextKind = "uncertain"
    is_live_trade: LiveTradeStatus = "uncertain"

    # Provenance & separated evidence
    evidence_ids: list[str] = Field(default_factory=list)
    transcript_segment_ids: list[str] = Field(default_factory=list)
    frame_ids: list[str] = Field(default_factory=list)
    observation_ids: list[str] = Field(default_factory=list)
    evidence_items: list[EventEvidence] = Field(default_factory=list)

    # Uncertainty & contradictions
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    uncertain_fields: list[str] = Field(default_factory=list)
    conflicts: list[EventConflict] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

    # Review & extraction metadata
    review_status: EventReviewStatus = "unreviewed"
    extractor_provider: str = "deterministic"
    created_at: datetime = Field(default_factory=_utc_now)


class EventExtractionRun(BaseModel):
    """Container for one event-extraction run, keeping raw model output separate."""

    run_id: str
    video_id: str
    provider: str
    provider_config: dict[str, Any] = Field(default_factory=dict)
    raw_model_output: dict[str, Any] | list[Any] | None = None
    candidate_events: list[TradeEvent] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=_utc_now)


class EventReviewDecision(BaseModel):
    """Audit record of a human reviewer's decision on one candidate trade event."""

    decision_id: str
    event_id: str
    video_id: str
    decision: ReviewDecisionType
    reviewer: str
    corrections: dict[str, Any] = Field(default_factory=dict)
    rationale: str = ""
    reviewed_at: datetime = Field(default_factory=_utc_now)


class ReviewedEventRecord(BaseModel):
    """Reviewed trade event paired with its original candidate ID and audit decision."""

    original_candidate_id: str
    event: TradeEvent
    decision: EventReviewDecision


class ReviewedEventsBundle(BaseModel):
    """Persisted collection of human-reviewed trade events, separate from candidates."""

    video_id: str
    source_candidates_path: str | None = None
    reviewed_events: list[ReviewedEventRecord] = Field(default_factory=list)
    updated_at: datetime = Field(default_factory=_utc_now)
