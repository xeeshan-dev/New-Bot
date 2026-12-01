"""Abstract base class for frame analyzers (OCR and multimodal vision adapters)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from trader_replication.schemas.vision import ScreenObservation


class VisionError(RuntimeError):
    """Base error for all vision-package failures."""


class VisionDependencyError(VisionError):
    """Raised when a required optional dependency is not installed."""


class VisionProviderError(VisionError):
    """Raised when a provider call fails or is not permitted."""


class FrameAnalyzer(ABC):
    """Provider-agnostic interface for single-frame screen analysis.

    Implementations must:
    - Preserve raw provider output separately from structured output.
    - Never infer trading intent; return only factual screen observations.
    - Raise VisionDependencyError if a required optional package is absent.
    - Raise VisionProviderError if a paid API call is not explicitly authorised.
    """

    @abstractmethod
    def analyze_frame(
        self,
        frame_path: Path,
        video_id: str,
        timestamp_seconds: float,
        frame_id: str | None = None,
    ) -> ScreenObservation:
        """Analyse one frame and return a ScreenObservation.

        Parameters
        ----------
        frame_path:
            Absolute path to the extracted frame image.
        video_id:
            ID of the source video (for provenance).
        timestamp_seconds:
            Presentation timestamp of the frame in the source video.
        frame_id:
            Optional stable frame identifier from the catalog.
        """

    @abstractmethod
    def provider_name(self) -> str:
        """Human-readable provider identifier (e.g. 'rapidocr_onnx')."""

    @abstractmethod
    def provider_config(self) -> dict[str, object]:
        """Return non-secret provider configuration for audit logging."""
