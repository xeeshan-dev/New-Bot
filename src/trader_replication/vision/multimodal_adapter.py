"""Provider-agnostic multimodal vision adapter (opt-in cloud/LLM chart analysis).

This adapter defines the provider boundary and safety guardrails:
1. ``allow_paid_api=True`` must be explicitly passed; paid requests are blocked by default.
2. No API request is ever executed without an explicit client and opt-in flag.
3. Outputs are typed ``ScreenObservation`` records marked ``unreviewed`` and
   never become confirmed trading rules or live trades automatically.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from trader_replication.schemas.vision import ScreenObservation
from trader_replication.vision.base import FrameAnalyzer, VisionError, VisionProviderError


class MultimodalVisionAdapter(FrameAnalyzer):
    """Provider-agnostic multimodal chart analysis adapter.

    Parameters
    ----------
    provider:
        Human-readable provider name (e.g. ``'gemini_vision'`` or ``'openai_vision'``).
    allow_paid_api:
        Must be ``True`` for any external or mocked paid request; blocked by default.
    client:
        Injectable provider client (primarily for unit tests).
    model:
        Optional model identifier.
    """

    def __init__(
        self,
        *,
        provider: str = "multimodal_placeholder",
        allow_paid_api: bool = False,
        client: Any = None,
        model: str | None = None,
    ) -> None:
        self._provider = provider
        self._allow_paid_api = allow_paid_api
        self._client = client
        self._model = model

    def _check_permitted(self) -> None:
        if not self._allow_paid_api:
            raise VisionProviderError(
                f"Multimodal vision provider '{self._provider}' is blocked by default. "
                "Pass allow_paid_api=True explicitly to authorize requests."
            )
        if self._client is None:
            raise VisionProviderError(
                f"No client configured for multimodal provider '{self._provider}'. "
                "Inject a configured client via the 'client' parameter."
            )

    def analyze_frame(
        self,
        frame_path: Path,
        video_id: str,
        timestamp_seconds: float,
        frame_id: str | None = None,
    ) -> ScreenObservation:
        """Analyze one frame using the injected multimodal client."""
        self._check_permitted()
        if not frame_path.exists():
            raise VisionError(f"Frame image not found: {frame_path}")

        try:
            if hasattr(self._client, "analyze_frame"):
                obs = self._client.analyze_frame(
                    frame_path,
                    video_id=video_id,
                    timestamp_seconds=timestamp_seconds,
                    frame_id=frame_id,
                )
            elif callable(self._client):
                obs = self._client(
                    frame_path,
                    video_id=video_id,
                    timestamp_seconds=timestamp_seconds,
                    frame_id=frame_id,
                )
            else:
                raise VisionProviderError(
                    f"Injected client for '{self._provider}' is neither callable "
                    "nor provides an analyze_frame method."
                )
        except VisionError:
            raise
        except Exception as exc:
            raise VisionProviderError(
                f"Multimodal vision provider '{self._provider}' failed: {exc}"
            ) from exc

        if not isinstance(obs, ScreenObservation):
            return ScreenObservation.model_validate(obs)
        return obs

    def provider_name(self) -> str:
        return self._provider

    def provider_config(self) -> dict[str, object]:
        return {
            "provider": self._provider,
            "model": self._model,
            "allow_paid_api": self._allow_paid_api,
        }
