"""Abstract base class and exceptions for trade event extraction."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from trader_replication.schemas.events import EventExtractionRun
from trader_replication.schemas.transcription import TranscriptSegment
from trader_replication.schemas.vision import ScreenObservation, VideoTimeline


class EventExtractionError(RuntimeError):
    """Base error for trade event extraction failures."""


class EventProviderError(EventExtractionError):
    """Raised when an event extraction provider fails or is not permitted."""


class EventReviewError(RuntimeError):
    """Raised when event review operations fail or receive invalid inputs."""


class EventExtractor(ABC):
    """Provider-agnostic interface for extracting candidate TradeEvents."""

    @abstractmethod
    def extract_events(
        self,
        *,
        video_id: str,
        segments: list[TranscriptSegment],
        observations: list[ScreenObservation],
        timeline: VideoTimeline | None = None,
    ) -> EventExtractionRun:
        """Extract candidate events from transcript segments and screen observations."""

    @abstractmethod
    def provider_name(self) -> str:
        """Return stable provider identifier."""

    @abstractmethod
    def provider_config(self) -> dict[str, Any]:
        """Return non-secret provider configuration."""
