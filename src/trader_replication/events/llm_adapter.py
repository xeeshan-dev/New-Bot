"""Opt-in LLM event extraction adapter with raw-output preservation."""

from __future__ import annotations

import hashlib
from typing import Any

from trader_replication.events.base import EventExtractor, EventProviderError
from trader_replication.schemas.events import EventExtractionRun, TradeEvent
from trader_replication.schemas.transcription import TranscriptSegment
from trader_replication.schemas.vision import ScreenObservation, VideoTimeline


class LLMEventExtractor(EventExtractor):
    """Provider-agnostic LLM trade-event extractor.

    Blocked by default unless ``allow_paid_api=True`` and an explicit ``client``
    are provided. Preserves ``raw_model_output`` verbatim and enforces
    ``review_status='unreviewed'`` on all returned candidates.
    """

    def __init__(
        self,
        *,
        provider: str = "llm_event_extractor",
        model: str | None = None,
        allow_paid_api: bool = False,
        client: Any = None,
    ) -> None:
        self._provider = provider
        self._model = model
        self._allow_paid_api = allow_paid_api
        self._client = client

    def _check_permitted(self) -> None:
        if not self._allow_paid_api:
            raise EventProviderError(
                f"LLM event extractor '{self._provider}' is blocked by default. "
                "Pass allow_paid_api=True explicitly to authorize paid requests."
            )
        if self._client is None:
            raise EventProviderError(
                f"No client configured for LLM event extractor '{self._provider}'."
            )

    def extract_events(
        self,
        *,
        video_id: str,
        segments: list[TranscriptSegment],
        observations: list[ScreenObservation],
        timeline: VideoTimeline | None = None,
    ) -> EventExtractionRun:
        self._check_permitted()

        try:
            if hasattr(self._client, "extract_events"):
                raw_payload = self._client.extract_events(
                    video_id=video_id,
                    segments=segments,
                    observations=observations,
                    timeline=timeline,
                )
            elif callable(self._client):
                raw_payload = self._client(
                    video_id=video_id,
                    segments=segments,
                    observations=observations,
                    timeline=timeline,
                )
            else:
                raise EventProviderError("Injected LLM client is not callable.")
        except EventProviderError:
            raise
        except Exception as exc:
            raise EventProviderError(
                f"LLM event extractor '{self._provider}' failed: {exc}"
            ) from exc

        raw_events = (
            raw_payload.get("events", [])
            if isinstance(raw_payload, dict)
            else raw_payload
            if isinstance(raw_payload, list)
            else []
        )

        validated: list[TradeEvent] = []
        seen_ids: set[str] = set()
        for item in raw_events:
            evt = TradeEvent.model_validate(item).model_copy(
                update={
                    "video_id": video_id,
                    "review_status": "unreviewed",
                    "extractor_provider": self._provider,
                }
            )
            if evt.event_id in seen_ids:
                continue
            seen_ids.add(evt.event_id)
            validated.append(evt)

        validated.sort(key=lambda e: (e.timestamp_seconds, e.event_type, e.event_id))
        run_id = "evrun_" + hashlib.sha1(f"{video_id}:{self._provider}".encode()).hexdigest()[:12]
        return EventExtractionRun(
            run_id=run_id,
            video_id=video_id,
            provider=self._provider,
            provider_config=self.provider_config(),
            raw_model_output=raw_payload,
            candidate_events=validated,
        )

    def provider_name(self) -> str:
        return self._provider

    def provider_config(self) -> dict[str, Any]:
        return {
            "provider": self._provider,
            "model": self._model,
            "allow_paid_api": self._allow_paid_api,
        }
