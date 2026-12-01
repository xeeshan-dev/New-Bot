"""Timeline service: associates video metadata, frames, OCR observations, and transcripts.

Design constraints
------------------
- Associations rely strictly on timestamp proximity within a configurable tolerance.
- No trade event inference happens here; that belongs to later reviewed stages.
- Missing frame files are logged as warnings and recorded with ``missing`` alignment
  confidence rather than raising errors.
- Duplicate frames, observations, or transcript segments are skipped deterministically.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from trader_replication.logging import get_logger
from trader_replication.schemas.media import SourceVideo
from trader_replication.schemas.transcription import ASRResult, TranscriptSegment
from trader_replication.schemas.vision import (
    AlignmentConfidence,
    ScreenObservation,
    TimelineRecord,
    VideoTimeline,
)

logger = get_logger("trader_replication.alignment.timeline")


def _make_record_id(source_id: str, record_type: str) -> str:
    return "tl_" + hashlib.sha1(f"{source_id}:{record_type}".encode()).hexdigest()[:12]


def _point_to_interval_distance(point: float, start: float, end: float | None) -> float:
    if end is None or end <= start:
        return abs(point - start)
    if start <= point <= end:
        return 0.0
    return min(abs(point - start), abs(point - end))


class TimelineService:
    """Build a time-ordered evidence timeline for a single source video.

    Parameters
    ----------
    video_id:
        Source video identifier from the catalog.
    tolerance_seconds:
        Maximum time difference allowed when associating artifacts across modalities.
    video:
        Optional catalog ``SourceVideo`` record so video metadata is bundled with
        the resulting ``VideoTimeline``.
    """

    def __init__(
        self,
        video_id: str,
        *,
        tolerance_seconds: float = 2.0,
        video: SourceVideo | None = None,
    ) -> None:
        self.video_id = video_id
        self.tolerance_seconds = tolerance_seconds
        self._video = video
        self._records: list[TimelineRecord] = []
        self._untimed_segments: list[TranscriptSegment] = []
        self._seen_source_ids: set[str] = set()
        self._seen_untimed_ids: set[str] = set()
        self._seen_obs_frame_providers: set[tuple[str, str]] = set()

    def set_video_metadata(self, video: SourceVideo) -> None:
        """Attach catalog metadata for the video represented by this timeline."""
        self._video = video

    def add_frame(
        self,
        frame_id: str,
        timestamp_seconds: float,
        frame_path: Path | None = None,
    ) -> TimelineRecord | None:
        """Register an extracted frame.

        Duplicate ``frame_id`` entries are skipped. Missing frame files emit a
        warning and are tagged with ``alignment_confidence='missing'``.
        """
        if frame_id in self._seen_source_ids:
            logger.debug("timeline_duplicate_frame_skipped", extra={"frame_id": frame_id})
            return None

        confidence: AlignmentConfidence = "exact"
        if frame_path is not None and not frame_path.exists():
            logger.warning(
                "timeline_frame_file_missing",
                extra={"frame_id": frame_id, "frame_path": str(frame_path)},
            )
            confidence = "missing"

        self._seen_source_ids.add(frame_id)
        record = TimelineRecord(
            record_id=_make_record_id(frame_id, "frame"),
            video_id=self.video_id,
            timestamp_seconds=timestamp_seconds,
            record_type="frame",
            source_id=frame_id,
            evidence_ids=[frame_id],
            alignment_confidence=confidence,
        )
        self._records.append(record)
        return record

    def add_observation(
        self,
        observation: ScreenObservation,
    ) -> TimelineRecord | None:
        """Register a ScreenObservation.

        Skips duplicate observations matching either an existing ``observation_id``
        or an existing ``(frame_id, provider)`` pair.
        """
        obs_id = observation.observation_id
        if obs_id in self._seen_source_ids:
            logger.warning(
                "timeline_duplicate_observation_skipped",
                extra={"observation_id": obs_id},
            )
            return None

        if observation.frame_id is not None:
            key = (observation.frame_id, observation.provider)
            if key in self._seen_obs_frame_providers:
                logger.warning(
                    "timeline_duplicate_frame_observation_skipped",
                    extra={
                        "observation_id": obs_id,
                        "frame_id": observation.frame_id,
                        "provider": observation.provider,
                    },
                )
                return None
            self._seen_obs_frame_providers.add(key)

        self._seen_source_ids.add(obs_id)
        evidence: list[str] = [obs_id]
        if observation.frame_id:
            evidence.append(observation.frame_id)
        if observation.ocr_result_id:
            evidence.append(observation.ocr_result_id)

        record = TimelineRecord(
            record_id=_make_record_id(obs_id, "observation"),
            video_id=self.video_id,
            timestamp_seconds=observation.timestamp_seconds,
            record_type="observation",
            source_id=obs_id,
            evidence_ids=evidence,
            alignment_confidence="exact",
        )
        self._records.append(record)
        return record

    def add_transcript_segment(
        self,
        segment_id: str,
        start_seconds: float,
        *,
        end_seconds: float | None = None,
        evidence_ids: list[str] | None = None,
    ) -> TimelineRecord | None:
        """Register a transcript segment at its start/end timestamp range."""
        dedup_key = f"transcript_segment:{segment_id}"
        if dedup_key in self._seen_source_ids:
            logger.warning(
                "timeline_duplicate_transcript_segment_skipped",
                extra={"segment_id": segment_id},
            )
            return None
        self._seen_source_ids.add(dedup_key)

        record = TimelineRecord(
            record_id=_make_record_id(segment_id, "transcript_segment"),
            video_id=self.video_id,
            timestamp_seconds=start_seconds,
            end_timestamp_seconds=end_seconds,
            record_type="transcript_segment",
            source_id=segment_id,
            evidence_ids=list(evidence_ids) if evidence_ids else [segment_id],
            alignment_confidence="exact",
        )
        self._records.append(record)
        return record

    def add_transcript_result(self, asr_result: ASRResult) -> int:
        """Add timed segments to timeline and preserve untimed segments separately."""
        added = 0
        for seg in asr_result.segments:
            if seg.is_untimed:
                if seg.segment_id not in self._seen_untimed_ids:
                    self._seen_untimed_ids.add(seg.segment_id)
                    self._untimed_segments.append(seg)
                    logger.info(
                        "timeline_untimed_segment_preserved",
                        extra={"segment_id": seg.segment_id},
                    )
                continue
            rec = self.add_transcript_segment(
                seg.segment_id,
                seg.start_seconds,
                end_seconds=seg.end_seconds,
                evidence_ids=[seg.segment_id],
            )
            if rec is not None:
                added += 1
        return added

    def align_observations_to_frames(self) -> None:
        """Associate observation and transcript records with nearest available frames."""
        frame_records = [
            r
            for r in self._records
            if r.record_type == "frame" and r.alignment_confidence != "missing"
        ]
        target_records = [
            r
            for r in self._records
            if r.record_type in {"observation", "transcript_segment"}
        ]

        for item in target_records:
            best: TimelineRecord | None = None
            best_delta = float("inf")
            for frame in frame_records:
                delta = _point_to_interval_distance(
                    frame.timestamp_seconds,
                    item.timestamp_seconds,
                    item.end_timestamp_seconds,
                )
                if delta < best_delta:
                    best_delta = delta
                    best = frame

            if best is not None and best_delta <= 1e-6:
                confidence: AlignmentConfidence = "exact"
                tolerance_used = 0.0
                if best.source_id not in item.evidence_ids:
                    item.evidence_ids.append(best.source_id)
            elif best is not None and best_delta <= self.tolerance_seconds:
                confidence = "within_tolerance"
                tolerance_used = self.tolerance_seconds
                if best.source_id not in item.evidence_ids:
                    item.evidence_ids.append(best.source_id)
            else:
                confidence = "inferred"
                tolerance_used = 0.0

            item.alignment_confidence = confidence
            item.alignment_tolerance_seconds = tolerance_used

    def build(self) -> list[TimelineRecord]:
        """Return a time-sorted copy of all timeline records."""
        return sorted(self._records, key=lambda r: (r.timestamp_seconds, r.record_type))

    def build_timeline(self) -> VideoTimeline:
        """Return a full VideoTimeline associating video metadata and sorted records."""
        records = self.build()
        metadata: dict[str, Any] = {}
        if self._video is not None:
            metadata = {
                "title": self._video.title,
                "channel": self._video.channel,
                "duration_seconds": self._video.duration_seconds,
                "source_type": self._video.source_type,
                "access_basis": self._video.access_basis,
                "sha256": self._video.sha256,
                "processing_status": self._video.processing_status,
            }
        return VideoTimeline(
            video_id=self.video_id,
            video_metadata=metadata,
            tolerance_seconds=self.tolerance_seconds,
            frame_count=sum(1 for r in records if r.record_type == "frame"),
            observation_count=sum(1 for r in records if r.record_type == "observation"),
            transcript_segment_count=sum(
                1 for r in records if r.record_type == "transcript_segment"
            ),
            untimed_transcript_count=len(self._untimed_segments),
            records=records,
            untimed_transcript_segments=list(self._untimed_segments),
        )

    def clear(self) -> None:
        """Reset all stored records and deduplication state."""
        self._records.clear()
        self._untimed_segments.clear()
        self._seen_source_ids.clear()
        self._seen_untimed_ids.clear()
        self._seen_obs_frame_providers.clear()
