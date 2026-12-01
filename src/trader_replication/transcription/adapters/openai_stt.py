"""OpenAI speech-to-text adapter with strict validation and secret hygiene."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from trader_replication.config.settings import OpenAIASRConfig
from trader_replication.ingestion.service import compute_sha256
from trader_replication.schemas.transcription import ASRResult, TranscriptSegment
from trader_replication.transcription.base import (
    ASRCredentialError,
    ASRDependencyError,
    ASRError,
    ASRMalformedResponseError,
    ASRPaidAPIBlockedError,
    ASRRateLimitError,
    Transcriber,
)


def _to_plain_dict(response: Any) -> dict[str, Any]:
    if isinstance(response, dict):
        return response
    if hasattr(response, "model_dump") and callable(response.model_dump):
        dumped = response.model_dump()
        if isinstance(dumped, dict):
            return dumped
    raise ASRMalformedResponseError(
        f"Expected OpenAI transcription response dict or model, got {type(response).__name__}."
    )


def _extract_status_code(exc: Exception) -> int | None:
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status
    resp = getattr(exc, "response", None)
    resp_status = getattr(resp, "status_code", None)
    return resp_status if isinstance(resp_status, int) else None


def _map_openai_exception(exc: Exception) -> ASRError:
    name = type(exc).__name__
    status_code = _extract_status_code(exc)
    if status_code == 429 or "RateLimit" in name:
        return ASRRateLimitError(f"OpenAI ASR rate limit exceeded: {exc}")
    if status_code in (401, 403) or "Authentication" in name or "Permission" in name:
        return ASRCredentialError(f"OpenAI ASR authentication failed: {exc}")
    return ASRError(f"OpenAI ASR request failed ({name}): {exc}")


class OpenAITranscriber(Transcriber):
    """Replaceable OpenAI transcription provider (whisper-1 / gpt-4o-transcribe)."""

    provider_name = "whisper_cloud"
    is_paid_api = True

    def __init__(
        self,
        config: OpenAIASRConfig | None = None,
        *,
        api_key: str | None = None,
        client: Any | None = None,
        client_factory: Callable[[str, float], Any] | None = None,
        allow_paid_api: bool = False,
        languages: list[str] | None = None,
    ) -> None:
        self.config = config or OpenAIASRConfig()
        self.model_name = self.config.model
        self._explicit_api_key = api_key
        self._injected_client = client
        self._client_factory = client_factory
        self.allow_paid_api = allow_paid_api
        self.languages = languages or ["ur", "en"]

    def provider_config(self) -> dict[str, Any]:
        """Return non-secret OpenAI ASR configuration."""
        return {
            "provider": self.provider_name,
            "model": self.config.model,
            "response_format": self.config.response_format,
            "temperature": self.config.temperature,
            "timeout_seconds": self.config.timeout_seconds,
            "languages": list(self.languages),
        }

    def _get_client(self) -> Any:
        if self._injected_client is not None:
            return self._injected_client

        resolved_key = self._explicit_api_key or os.getenv("OPENAI_API_KEY")
        if not resolved_key or not resolved_key.strip():
            raise ASRCredentialError(
                "OPENAI_API_KEY is not configured. Set it in .env or environment variables."
            )

        if self._client_factory is not None:
            return self._client_factory(resolved_key, self.config.timeout_seconds)

        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ASRDependencyError(
                "The 'openai' package is required for OpenAI ASR. "
                "Install with: pip install -e '.[asr-cloud]'"
            ) from exc

        return OpenAI(api_key=resolved_key, timeout=self.config.timeout_seconds)

    def _parse_segments(
        self,
        payload: dict[str, Any],
        *,
        video_id: str,
        language_tags: list[str],
    ) -> tuple[str, list[TranscriptSegment]]:
        raw_text = payload.get("text")
        if not isinstance(raw_text, str):
            raise ASRMalformedResponseError("OpenAI response missing string 'text' field.")

        if self.config.response_format == "json":
            if not raw_text.strip():
                return raw_text, []
            return raw_text, [
                TranscriptSegment(
                    segment_id=f"{video_id}_openai_00000",
                    video_id=video_id,
                    start_seconds=0.0,
                    end_seconds=0.0,
                    text_raw=raw_text,
                    language_tags=language_tags,
                    asr_provider=self.provider_name,
                    asr_model=self.model_name,
                    confidence=None,
                    is_untimed=True,
                    review_status="unreviewed",
                )
            ]

        raw_segments = payload.get("segments")
        if raw_segments is None:
            raise ASRMalformedResponseError(
                "OpenAI verbose_json response is missing 'segments' list."
            )
        if not isinstance(raw_segments, list):
            raise ASRMalformedResponseError("OpenAI response 'segments' must be a list.")

        segments: list[TranscriptSegment] = []
        for idx, item in enumerate(raw_segments):
            if not isinstance(item, dict):
                raise ASRMalformedResponseError(
                    f"OpenAI segment at index {idx} must be a mapping."
                )
            start = item.get("start")
            end = item.get("end")
            text = item.get("text")
            if not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
                raise ASRMalformedResponseError(
                    f"OpenAI segment {idx} has missing or non-numeric start/end timestamps."
                )
            if not isinstance(text, str):
                raise ASRMalformedResponseError(
                    f"OpenAI segment {idx} is missing string 'text'."
                )
            start_f = float(start)
            end_f = float(end)
            if start_f < 0.0 or end_f < start_f:
                raise ASRMalformedResponseError(
                    f"OpenAI segment {idx} has invalid timestamps ({start_f}..{end_f})."
                )
            segments.append(
                TranscriptSegment(
                    segment_id=f"{video_id}_openai_{idx:05d}",
                    video_id=video_id,
                    start_seconds=start_f,
                    end_seconds=end_f,
                    text_raw=text,
                    language_tags=language_tags,
                    asr_provider=self.provider_name,
                    asr_model=self.model_name,
                    confidence=None,
                )
            )
        return raw_text, segments

    def transcribe_result(
        self,
        audio_path: Path | str,
        *,
        video_id: str = "unknown",
        language: str | None = None,
    ) -> ASRResult:
        if not self.allow_paid_api:
            raise ASRPaidAPIBlockedError(
                "Paid OpenAI ASR API call blocked. Explicit user confirmation "
                "(--confirm-paid-api) is required."
            )

        resolved_audio = Path(audio_path)
        if not resolved_audio.exists() or not resolved_audio.is_file():
            raise ASRError(f"Audio file does not exist: {resolved_audio}")

        client = self._get_client()
        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "response_format": self.config.response_format,
            "temperature": self.config.temperature,
        }
        if self.config.response_format == "verbose_json":
            kwargs["timestamp_granularities"] = ["segment"]
        if language:
            kwargs["language"] = language

        try:
            with resolved_audio.open("rb") as audio_file:
                raw_resp = client.audio.transcriptions.create(file=audio_file, **kwargs)
        except ASRError:
            raise
        except Exception as exc:
            raise _map_openai_exception(exc) from exc

        payload = _to_plain_dict(raw_resp)
        lang_tags = [language] if language else list(self.languages)
        raw_text, segments = self._parse_segments(
            payload, video_id=video_id, language_tags=lang_tags
        )

        return ASRResult(
            video_id=video_id,
            audio_path=resolved_audio,
            audio_sha256=compute_sha256(resolved_audio),
            asr_provider=self.provider_name,
            asr_model=self.model_name,
            provider_config=self.provider_config(),
            raw_response=payload,
            segments=segments,
            full_text_raw=raw_text,
        )
