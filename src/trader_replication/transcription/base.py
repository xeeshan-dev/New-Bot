"""Provider-agnostic ASR interface and typed exception hierarchy."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from trader_replication.schemas.transcription import ASRResult, TranscriptSegment


class ASRError(RuntimeError):
    """Base exception for transcription provider failures."""


class ASRCredentialError(ASRError):
    """Raised when required provider credentials are missing, unreadable, or rejected."""


class ASRDependencyError(ASRError):
    """Raised when an optional ASR provider package is not installed."""


class ASRRateLimitError(ASRError):
    """Raised when an ASR provider rejects a request due to rate or quota limits."""


class ASRMalformedResponseError(ASRError):
    """Raised when a provider returns invalid, incomplete, or inconsistent payload data."""


class ASRPaidAPIBlockedError(ASRError):
    """Raised when a paid cloud ASR request is attempted without explicit opt-in."""


class Transcriber(ABC):
    """Abstract base interface for replaceable ASR providers."""

    provider_name: str
    model_name: str
    is_paid_api: bool = False

    @abstractmethod
    def provider_config(self) -> dict[str, Any]:
        """Return a sanitized, non-secret snapshot of provider configuration."""

    @abstractmethod
    def transcribe_result(
        self,
        audio_path: Path | str,
        *,
        video_id: str = "unknown",
        language: str | None = None,
    ) -> ASRResult:
        """Transcribe an audio file and return raw response, config, and typed segments."""

    def transcribe(
        self,
        audio_path: str | Path,
        language: str | None = None,
        *,
        video_id: str = "unknown",
    ) -> list[TranscriptSegment]:
        """Return timestamped transcript segments matching PROJECT_SPEC Section 5.3."""
        return self.transcribe_result(
            audio_path,
            video_id=video_id,
            language=language,
        ).segments
