"""Helpers for creating and validating human reference transcripts."""

from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError

from trader_replication.ingestion.service import compute_sha256
from trader_replication.schemas.transcription import ReferenceSegment, ReferenceTranscript


class ReferenceTranscriptError(ValueError):
    """Raised when a human reference transcript is invalid or incomplete."""


def create_reference_template(
    *,
    video_id: str,
    audio_path: Path,
    output_path: Path,
    annotator: str = "",
) -> ReferenceTranscript:
    """Create a blank human-correction template for an extracted audio artifact.

    Never fabricates transcript words, numbers, or claims.
    """
    audio_sha256 = compute_sha256(audio_path) if audio_path.exists() else None
    template = ReferenceTranscript(
        video_id=video_id,
        audio_path=str(audio_path),
        audio_sha256=audio_sha256,
        annotator=annotator,
        language_notes="Urdu / Urdu-English code-mixed trading clip",
        annotation_status="template",
        segments=[
            ReferenceSegment(
                segment_id=f"{video_id}_ref_00000",
                start_seconds=0.0,
                end_seconds=0.0,
                text="",
                speaker="trader",
                language_tags=["ur", "en"],
                critical_terms=[],
                numbers=[],
                has_negation=None,
                notes=(
                    "Replace text with exact human transcription. Add one segment per utterance; "
                    "set annotation_status to 'verified' when complete."
                ),
            )
        ],
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(template.model_dump_json(indent=2), encoding="utf-8")
    return template


def load_reference_transcript(path: Path) -> ReferenceTranscript:
    """Load and validate a human reference transcript JSON file."""
    if not path.exists() or not path.is_file():
        raise ReferenceTranscriptError(f"Reference transcript file not found: {path}")
    try:
        ref = ReferenceTranscript.model_validate_json(path.read_text(encoding="utf-8"))
    except ValidationError as exc:
        raise ReferenceTranscriptError(f"Invalid reference transcript schema: {exc}") from exc

    if ref.annotation_status == "template":
        raise ReferenceTranscriptError(
            "Reference transcript still has annotation_status='template'. "
            "Complete human correction and set annotation_status to 'verified' (or 'draft')."
        )
    if not ref.segments or not ref.full_text.strip():
        raise ReferenceTranscriptError(
            "Reference transcript contains no non-empty segments to evaluate against."
        )
    return ref
