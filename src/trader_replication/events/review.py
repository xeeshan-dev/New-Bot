"""Human review workflow and separate persistence for candidate vs reviewed events."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from trader_replication.events.base import EventReviewError
from trader_replication.schemas.events import (
    EventExtractionRun,
    EventReviewDecision,
    ReviewDecisionType,
    ReviewedEventRecord,
    ReviewedEventsBundle,
    TradeEvent,
)

_IMMUTABLE_REVIEW_FIELDS = frozenset({"event_id", "video_id", "review_status", "created_at"})


class EventReviewService:
    """Persist candidate events, apply human decisions, and export verified events."""

    @staticmethod
    def save_candidates(run: EventExtractionRun, output_dir: Path) -> tuple[Path, Path]:
        """Write raw model output and candidate events to separate JSON files."""
        output_dir.mkdir(parents=True, exist_ok=True)
        raw_path = output_dir / "raw_model_output.json"
        candidates_path = output_dir / "candidate_events.json"

        raw_path.write_text(
            json.dumps(run.raw_model_output, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        # Keep candidate_events.json cleanly separated from raw_model_output
        sanitized_run = run.model_copy(update={"raw_model_output": None})
        candidates_path.write_text(sanitized_run.model_dump_json(indent=2), encoding="utf-8")
        return candidates_path, raw_path

    @staticmethod
    def load_candidates(candidates_path: Path) -> EventExtractionRun:
        """Load candidate events from disk."""
        if not candidates_path.exists():
            raise EventReviewError(f"Candidate events file not found: {candidates_path}")
        try:
            return EventExtractionRun.model_validate_json(
                candidates_path.read_text(encoding="utf-8")
            )
        except ValidationError as exc:
            raise EventReviewError(f"Invalid candidate events JSON: {exc}") from exc

    @staticmethod
    def apply_review_decision(
        candidate: TradeEvent,
        *,
        decision: ReviewDecisionType,
        reviewer: str,
        corrections: dict[str, Any] | None = None,
        rationale: str = "",
    ) -> ReviewedEventRecord:
        """Apply a human review decision without mutating the original candidate."""
        if not reviewer.strip():
            raise EventReviewError("reviewer name cannot be empty.")

        corr = dict(corrections or {})
        if decision == "corrected" and not corr:
            raise EventReviewError("decision='corrected' requires non-empty corrections.")

        forbidden = _IMMUTABLE_REVIEW_FIELDS.intersection(corr.keys())
        if forbidden:
            raise EventReviewError(
                f"Cannot override immutable fields during review: {sorted(forbidden)}"
            )

        unknown_fields = set(corr.keys()) - set(TradeEvent.model_fields.keys())
        if unknown_fields:
            raise EventReviewError(
                f"Unknown TradeEvent field(s) in corrections: {sorted(unknown_fields)}"
            )

        updated_payload = candidate.model_dump(mode="python")
        updated_payload.update(corr)
        updated_payload["review_status"] = decision
        if corr:
            uncertain = [f for f in updated_payload.get("uncertain_fields", []) if f not in corr]
            updated_payload["uncertain_fields"] = uncertain

        try:
            reviewed_event = TradeEvent.model_validate(updated_payload)
        except ValidationError as exc:
            raise EventReviewError(f"Invalid corrections for TradeEvent: {exc}") from exc

        dec_seed = f"{candidate.video_id}:{candidate.event_id}:{decision}:{reviewer}"
        decision_id = "rev_" + hashlib.sha1(dec_seed.encode("utf-8")).hexdigest()[:12]
        review_record = EventReviewDecision(
            decision_id=decision_id,
            event_id=candidate.event_id,
            video_id=candidate.video_id,
            decision=decision,
            reviewer=reviewer.strip(),
            corrections=corr,
            rationale=rationale.strip(),
        )
        return ReviewedEventRecord(
            original_candidate_id=candidate.event_id,
            event=reviewed_event,
            decision=review_record,
        )

    @staticmethod
    def upsert_reviewed_record(
        bundle: ReviewedEventsBundle,
        record: ReviewedEventRecord,
    ) -> ReviewedEventsBundle:
        """Insert or replace a reviewed event record and keep chronological order."""
        remaining = [
            r
            for r in bundle.reviewed_events
            if r.original_candidate_id != record.original_candidate_id
        ]
        remaining.append(record)
        remaining.sort(key=lambda r: (r.event.timestamp_seconds, r.event.event_id))
        return bundle.model_copy(update={"reviewed_events": remaining})

    @staticmethod
    def save_reviewed_events(bundle: ReviewedEventsBundle, output_path: Path) -> Path:
        """Persist human-reviewed events separately from candidate_events.json."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(bundle.model_dump_json(indent=2), encoding="utf-8")
        return output_path

    @staticmethod
    def load_reviewed_events(reviewed_path: Path) -> ReviewedEventsBundle:
        """Load a persisted ReviewedEventsBundle."""
        if not reviewed_path.exists():
            raise EventReviewError(f"Reviewed events file not found: {reviewed_path}")
        try:
            return ReviewedEventsBundle.model_validate_json(
                reviewed_path.read_text(encoding="utf-8")
            )
        except ValidationError as exc:
            raise EventReviewError(f"Invalid reviewed events JSON: {exc}") from exc

    @staticmethod
    def export_verified_events(bundle: ReviewedEventsBundle) -> list[TradeEvent]:
        """Return only human-accepted or human-corrected events in chronological order."""
        verified = [
            rec.event
            for rec in bundle.reviewed_events
            if rec.event.review_status in {"accepted", "corrected"}
        ]
        verified.sort(key=lambda e: (e.timestamp_seconds, e.event_type, e.event_id))
        return verified
