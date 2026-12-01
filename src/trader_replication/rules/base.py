"""Abstract base class and exceptions for strategy rule extraction."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from trader_replication.schemas.events import TradeEvent
from trader_replication.schemas.rules import RuleExtractionRun, RuleKnowledgeBase
from trader_replication.schemas.transcription import TranscriptSegment
from trader_replication.schemas.vision import ScreenObservation


class RuleExtractionError(RuntimeError):
    """Base error for strategy rule extraction failures."""


class RuleProviderError(RuleExtractionError):
    """Raised when a rule extraction provider fails or is not permitted."""


class RuleReviewError(RuntimeError):
    """Raised when rule review operations fail or receive invalid inputs."""


class RuleExtractor(ABC):
    """Provider-agnostic interface for extracting candidate StrategyRules."""

    @abstractmethod
    def extract_rules(
        self,
        *,
        video_id: str,
        reviewed_events: list[TradeEvent],
        segments: list[TranscriptSegment],
        observations: list[ScreenObservation],
        existing_kb: RuleKnowledgeBase | None = None,
    ) -> RuleExtractionRun:
        """Extract candidate rules from reviewed events and evidence."""

    @abstractmethod
    def provider_name(self) -> str:
        """Return stable provider identifier."""

    @abstractmethod
    def provider_config(self) -> dict[str, Any]:
        """Return non-secret provider configuration."""
