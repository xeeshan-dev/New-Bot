"""Human review workflow, versioning, and rule export for the strategy knowledge base."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from trader_replication.rules.base import RuleReviewError
from trader_replication.schemas.rules import (
    ReviewedRuleRecord,
    RuleExtractionRun,
    RuleKnowledgeBase,
    RuleReviewDecision,
    RuleReviewStatus,
    RuleVersion,
    StrategyRule,
)

_IMMUTABLE_REVIEW_FIELDS = frozenset({"rule_id", "version", "review_status", "created_at"})


def _canonical_rule_content(rule: StrategyRule) -> dict[str, Any]:
    """Return canonical rule content excluding volatile audit timestamps."""
    data = rule.model_dump(mode="json")
    data.pop("created_at", None)
    data.pop("approved_at", None)
    return data


class RuleReviewService:
    """Persist candidate rules, apply human decisions, version rules, and export."""

    # ---- Persistence helpers ----

    @staticmethod
    def save_candidates(run: RuleExtractionRun, output_dir: Path) -> tuple[Path, Path]:
        """Write raw model output and candidate rules to separate JSON files."""
        output_dir.mkdir(parents=True, exist_ok=True)
        raw_path = output_dir / "raw_model_output.json"
        candidates_path = output_dir / "candidate_rules.json"

        raw_path.write_text(
            json.dumps(run.raw_model_output, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        sanitized = run.model_copy(update={"raw_model_output": None})
        candidates_path.write_text(sanitized.model_dump_json(indent=2), encoding="utf-8")
        return candidates_path, raw_path

    @staticmethod
    def load_candidates(candidates_path: Path) -> RuleExtractionRun:
        """Load candidate rules from disk."""
        if not candidates_path.exists():
            raise RuleReviewError(f"Candidate rules file not found: {candidates_path}")
        try:
            return RuleExtractionRun.model_validate_json(
                candidates_path.read_text(encoding="utf-8")
            )
        except ValidationError as exc:
            raise RuleReviewError(f"Invalid candidate rules JSON: {exc}") from exc

    # ---- Review decisions ----

    @staticmethod
    def apply_review_decision(
        candidate: StrategyRule,
        *,
        video_id: str,
        decision: RuleReviewStatus,
        reviewer: str,
        corrections: dict[str, Any] | None = None,
        rationale: str = "",
        valid_evidence_ids: set[str] | None = None,
        allow_unverified_evidence_ids: bool = False,
    ) -> ReviewedRuleRecord:
        """Apply a human review decision without mutating the original candidate."""
        if not reviewer.strip():
            raise RuleReviewError("reviewer name cannot be empty.")

        corr = dict(corrections or {})
        if decision == "corrected" and not corr:
            raise RuleReviewError("decision='corrected' requires non-empty corrections.")

        forbidden = _IMMUTABLE_REVIEW_FIELDS.intersection(corr.keys())
        if forbidden:
            raise RuleReviewError(
                f"Cannot override immutable fields during review: {sorted(forbidden)}"
            )

        unknown = set(corr.keys()) - set(StrategyRule.model_fields.keys())
        if unknown:
            raise RuleReviewError(
                f"Unknown StrategyRule field(s) in corrections: {sorted(unknown)}"
            )

        payload = candidate.model_dump(mode="python")
        payload.update(corr)
        payload["review_status"] = decision
        if decision in {"approved", "corrected"}:
            payload["reviewer"] = reviewer.strip()
            payload["approved_at"] = datetime.now(tz=UTC)
        if corr:
            uncertain = [
                f for f in payload.get("uncertain_fields", []) if f not in corr
            ]
            payload["uncertain_fields"] = uncertain

        try:
            reviewed_rule = StrategyRule.model_validate(payload)
        except ValidationError as exc:
            raise RuleReviewError(f"Invalid corrections for StrategyRule: {exc}") from exc

        if decision in {"approved", "corrected"}:
            if reviewed_rule.source_kind == "inferred_hypothesis":
                raise RuleReviewError(
                    "Inferred hypotheses cannot be approved as deterministic rules; "
                    "keep as unreviewed/rejected or attach source-supported evidence."
                )
            if not reviewed_rule.evidence_items:
                raise RuleReviewError(
                    f"Cannot approve rule '{reviewed_rule.rule_id}': "
                    "at least one RuleEvidence item is required."
                )
            mismatched_vids = [
                ev.video_id
                for ev in reviewed_rule.evidence_items
                if ev.video_id != video_id
            ]
            if mismatched_vids:
                raise RuleReviewError(
                    f"Evidence video_id mismatch on rule '{reviewed_rule.rule_id}': "
                    f"expected '{video_id}', got {mismatched_vids}."
                )
            if valid_evidence_ids is None:
                if not allow_unverified_evidence_ids:
                    raise RuleReviewError(
                        f"Cannot approve rule '{reviewed_rule.rule_id}': "
                        "valid_evidence_ids must be provided to verify source membership "
                        "(or pass allow_unverified_evidence_ids=True explicitly)."
                    )
            else:
                missing_ids = [
                    ev.evidence_id
                    for ev in reviewed_rule.evidence_items
                    if ev.evidence_id not in valid_evidence_ids
                ]
                if missing_ids:
                    raise RuleReviewError(
                        f"Evidence ID(s) not found in stored source records: {missing_ids}"
                    )

        dec_seed = f"{video_id}:{candidate.rule_id}:{decision}:{reviewer}"
        decision_id = "rdec_" + hashlib.sha1(dec_seed.encode("utf-8")).hexdigest()[:12]
        review_record = RuleReviewDecision(
            decision_id=decision_id,
            rule_id=candidate.rule_id,
            video_id=video_id,
            decision=decision,
            reviewer=reviewer.strip(),
            corrections=corr,
            rationale=rationale.strip(),
        )
        return ReviewedRuleRecord(
            original_candidate_id=candidate.rule_id,
            rule=reviewed_rule,
            decision=review_record,
        )

    # ---- Knowledge base operations ----

    @staticmethod
    def upsert_reviewed_record(
        kb: RuleKnowledgeBase,
        record: ReviewedRuleRecord,
    ) -> RuleKnowledgeBase:
        """Insert or replace a reviewed rule, enforcing immutable historical versions."""
        existing_rule = next(
            (r for r in kb.rules if r.rule_id == record.rule.rule_id), None
        )
        new_canon = _canonical_rule_content(record.rule)

        # Check ALL historical versions for (rule_id, version) immutability
        for hist in kb.rule_versions:
            if (
                hist.rule_id == record.rule.rule_id
                and hist.version == record.rule.version
                and _canonical_rule_content(hist.rule_snapshot) != new_canon
            ):
                raise RuleReviewError(
                    f"Historical version '{record.rule.rule_id}' v{record.rule.version} "
                    "is immutable and cannot be modified; create a new version."
                )

        if (
            existing_rule is not None
            and existing_rule.review_status in {"approved", "corrected"}
            and existing_rule.version == record.rule.version
            and _canonical_rule_content(existing_rule) != new_canon
        ):
            raise RuleReviewError(
                f"Cannot overwrite already-approved rule '{record.rule.rule_id}' "
                f"v{existing_rule.version} without creating a new version."
            )

        remaining = [
            r
            for r in kb.reviewed_rules
            if r.original_candidate_id != record.original_candidate_id
        ]
        remaining.append(record)
        remaining.sort(key=lambda r: (r.rule.category, r.rule.rule_id))

        # Update rules list
        rules = [r for r in kb.rules if r.rule_id != record.rule.rule_id]
        rules.append(record.rule)
        rules.sort(key=lambda r: (r.category, r.rule_id))

        versions = list(kb.rule_versions)
        already_recorded = any(
            v.rule_id == record.rule.rule_id and v.version == record.rule.version
            for v in versions
        )
        if not already_recorded:
            versions.append(
                RuleReviewService.create_version(
                    record.rule,
                    previous_version=existing_rule.version if existing_rule else None,
                    change_description=(
                        f"Upserted {record.decision.decision} by "
                        f"{record.decision.reviewer}"
                    ),
                )
            )

        return kb.model_copy(
            update={
                "reviewed_rules": remaining,
                "rules": rules,
                "rule_versions": versions,
            }
        )

    @staticmethod
    def create_version(
        rule: StrategyRule,
        *,
        previous_version: str | None = None,
        change_description: str = "",
    ) -> RuleVersion:
        """Create a version snapshot of a rule."""
        return RuleVersion(
            rule_id=rule.rule_id,
            version=rule.version,
            previous_version=previous_version,
            change_description=change_description,
            rule_snapshot=rule,
        )

    @staticmethod
    def add_version_to_kb(
        kb: RuleKnowledgeBase,
        version: RuleVersion,
    ) -> RuleKnowledgeBase:
        """Append a version record to the knowledge base, enforcing immutability."""
        new_canon = _canonical_rule_content(version.rule_snapshot)
        for existing in kb.rule_versions:
            if existing.rule_id == version.rule_id and existing.version == version.version:
                if _canonical_rule_content(existing.rule_snapshot) != new_canon:
                    raise RuleReviewError(
                        f"Historical version '{version.rule_id}' v{version.version} "
                        "already exists with different content."
                    )
                return kb
        versions = list(kb.rule_versions)
        versions.append(version)
        return kb.model_copy(update={"rule_versions": versions})

    # ---- Persistence ----

    @staticmethod
    def save_knowledge_base(kb: RuleKnowledgeBase, output_path: Path) -> Path:
        """Persist the knowledge base to JSON."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(kb.model_dump_json(indent=2), encoding="utf-8")
        return output_path

    @staticmethod
    def load_knowledge_base(kb_path: Path) -> RuleKnowledgeBase:
        """Load a persisted RuleKnowledgeBase."""
        if not kb_path.exists():
            raise RuleReviewError(f"Knowledge base file not found: {kb_path}")
        try:
            return RuleKnowledgeBase.model_validate_json(kb_path.read_text(encoding="utf-8"))
        except ValidationError as exc:
            raise RuleReviewError(f"Invalid knowledge base JSON: {exc}") from exc

    # ---- Export ----

    @staticmethod
    def export_approved_rules(
        kb: RuleKnowledgeBase,
        *,
        fmt: str = "json",
        output_path: Path | None = None,
    ) -> str:
        """Export only approved/corrected rules.

        Returns the serialised string.  Writes to ``output_path`` when provided.
        """
        approved = [r for r in kb.rules if r.review_status in {"approved", "corrected"}]
        approved.sort(key=lambda r: (r.category, r.rule_id))

        if fmt == "yaml":
            payload = [r.model_dump(mode="json") for r in approved]
            content = yaml.dump(
                payload, default_flow_style=False, allow_unicode=True, sort_keys=False,
            )
        else:
            payload_json = [r.model_dump(mode="json") for r in approved]
            content = json.dumps(payload_json, indent=2, ensure_ascii=False)

        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(content, encoding="utf-8")
        return content
