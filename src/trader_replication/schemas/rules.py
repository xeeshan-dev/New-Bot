"""Typed schemas for strategy rules, conditions, evidence, versions, and contradictions.

Design principles:
- Never invent indicator settings, timeframe, exchange, asset, or risk parameters.
- Do not convert subjective statements into deterministic conditions without documenting
  the interpretation.
- Do not assume a rule is universal merely because it appears in one trade.
- Distinguish explicit statements, repeated observations, and inferred hypotheses.
- Preserve rule history through versioning; never silently overwrite earlier interpretations.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

RuleCategory = Literal[
    "market_selection",
    "timeframe",
    "indicators",
    "setup",
    "entry",
    "stop_loss",
    "take_profit",
    "position_sizing",
    "risk_management",
    "trade_management",
    "no_trade",
    "filter",
]

RuleSourceKind = Literal[
    "explicit_statement",
    "repeated_observation",
    "inferred_hypothesis",
]

RuleReviewStatus = Literal[
    "unreviewed",
    "approved",
    "corrected",
    "rejected",
    "superseded",
]


def _utc_now() -> datetime:
    return datetime.now(tz=UTC)


class RuleCondition(BaseModel):
    """One atomic condition within a strategy rule.

    ``is_exact`` is ``False`` when the value is approximate or paraphrased.
    """

    condition_text: str
    parameter_name: str | None = None
    parameter_value: str | None = None
    unit: str | None = None
    is_exact: bool = False
    source_kind: RuleSourceKind = "explicit_statement"


class RuleEvidence(BaseModel):
    """Provenance link tying a strategy rule to source video evidence."""

    evidence_id: str
    source_kind: RuleSourceKind
    video_id: str
    timestamp_seconds: float = Field(ge=0.0)
    transcript_segment_ids: list[str] = Field(default_factory=list)
    event_ids: list[str] = Field(default_factory=list)
    observation_ids: list[str] = Field(default_factory=list)
    quote_or_text: str | None = None
    note: str | None = None


class RuleContradiction(BaseModel):
    """Explicit record of conflicting or contradictory strategy rules."""

    contradiction_id: str
    rule_id: str
    conflicting_rule_id: str | None = None
    description: str
    resolution: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)


class StrategyRule(BaseModel):
    """One versioned strategy rule with full evidence provenance.

    Does not automatically become a deterministic trading condition.
    ``review_status`` must be ``approved`` or ``corrected`` before export
    to the strategy engine.
    """

    rule_id: str
    version: str = "0.1.0"
    category: RuleCategory
    condition_group: str = "default"
    group_operator: Literal["AND", "OR"] = "AND"
    rule_text: str
    conditions: list[RuleCondition] = Field(default_factory=list)
    evidence_items: list[RuleEvidence] = Field(default_factory=list)
    evidence_count: int = Field(default=0, ge=0)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    uncertain_fields: list[str] = Field(default_factory=list)
    contradictions: list[RuleContradiction] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    source_kind: RuleSourceKind = "explicit_statement"
    review_status: RuleReviewStatus = "unreviewed"
    reviewer: str | None = None
    approved_at: datetime | None = None
    superseded_by: str | None = None
    created_at: datetime = Field(default_factory=_utc_now)


class RuleVersion(BaseModel):
    """Snapshot of a strategy rule at a specific version for history tracking."""

    rule_id: str
    version: str
    previous_version: str | None = None
    change_description: str = ""
    rule_snapshot: StrategyRule
    created_at: datetime = Field(default_factory=_utc_now)


class RuleExtractionRun(BaseModel):
    """Container for one rule-extraction run, keeping raw model output separate."""

    run_id: str
    video_id: str
    provider: str
    provider_config: dict[str, Any] = Field(default_factory=dict)
    raw_model_output: dict[str, Any] | list[Any] | None = None
    candidate_rules: list[StrategyRule] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=_utc_now)


class RuleReviewDecision(BaseModel):
    """Audit record of a human reviewer's decision on one candidate strategy rule."""

    decision_id: str
    rule_id: str
    video_id: str
    decision: RuleReviewStatus
    reviewer: str
    corrections: dict[str, Any] = Field(default_factory=dict)
    rationale: str = ""
    reviewed_at: datetime = Field(default_factory=_utc_now)


class ReviewedRuleRecord(BaseModel):
    """Reviewed strategy rule paired with its original candidate ID and audit decision."""

    original_candidate_id: str
    rule: StrategyRule
    decision: RuleReviewDecision


class RuleKnowledgeBase(BaseModel):
    """Versioned knowledge base of strategy rules for one video source."""

    video_id: str
    rules: list[StrategyRule] = Field(default_factory=list)
    rule_versions: list[RuleVersion] = Field(default_factory=list)
    contradictions: list[RuleContradiction] = Field(default_factory=list)
    reviewed_rules: list[ReviewedRuleRecord] = Field(default_factory=list)
    updated_at: datetime = Field(default_factory=_utc_now)
