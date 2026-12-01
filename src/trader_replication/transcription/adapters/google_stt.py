"""Google Cloud Speech-to-Text adapter with strict validation and secret hygiene."""

from __future__ import annotations

import os
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from typing import Any

from trader_replication.config.settings import GoogleCloudSTTConfig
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


def _parse_google_duration(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, timedelta):
        return value.total_seconds()
    if isinstance(value, str):
        cleaned = value.strip()
        if cleaned.endswith("s"):
            try:
                return float(cleaned[:-1])
            except ValueError as exc:
                raise ASRMalformedResponseError(f"Invalid Google duration string: {value}") from exc
        raise ASRMalformedResponseError(f"Invalid Google duration string: {value}")
    if isinstance(value, dict):
        seconds = value.get("seconds", 0)
        nanos = value.get("nanos", 0)
        if not isinstance(seconds, (int, float)) or not isinstance(nanos, (int, float)):
            raise ASRMalformedResponseError(f"Invalid Google duration dict: {value}")
        return float(seconds) + float(nanos) / 1_000_000_000.0
    seconds_attr = getattr(value, "seconds", None)
    nanos_attr = getattr(value, "nanos", None)
    if isinstance(seconds_attr, (int, float)) and isinstance(nanos_attr, (int, float)):
        return float(seconds_attr) + float(nanos_attr) / 1_000_000_000.0
    raise ASRMalformedResponseError(f"Unsupported Google duration type: {type(value).__name__}")


def _response_to_dict(response: Any) -> dict[str, Any]:
    if isinstance(response, dict):
        return response
    if hasattr(response, "model_dump") and callable(response.model_dump):
        dumped = response.model_dump()
        if isinstance(dumped, dict):
            return dumped
    try:
        from google.protobuf.json_format import MessageToDict

        pb = getattr(response, "_pb", response)
        converted = MessageToDict(pb, preserving_proto_field_name=True)
        if isinstance(converted, dict):
            return converted
    except Exception:
        pass

    results = getattr(response, "results", None)
    if isinstance(results, list):
        serialized_results: list[dict[str, Any]] = []
        for res in results:
            alts = getattr(res, "alternatives", None)
            if not isinstance(alts, list):
                raise ASRMalformedResponseError(
                    "Google STT result missing 'alternatives' list."
                )
            serialized_alts: list[dict[str, Any]] = []
            for alt in alts:
                words_raw = getattr(alt, "words", None)
                words_list: list[dict[str, Any]] = []
                if words_raw is not None:
                    if not isinstance(words_raw, list):
                        raise ASRMalformedResponseError("Google STT 'words' must be a list.")
                    for w in words_raw:
                        words_list.append(
                            {
                                "word": getattr(w, "word", None),
                                "start_time": _parse_google_duration(
                                    getattr(w, "start_time", None)
                                ),
                                "end_time": _parse_google_duration(
                                    getattr(w, "end_time", None)
                                ),
                            }
                        )
                serialized_alts.append(
                    {
                        "transcript": getattr(alt, "transcript", None),
                        "confidence": getattr(alt, "confidence", None),
                        "words": words_list,
                    }
                )
            serialized_results.append({"alternatives": serialized_alts})
        return {"results": serialized_results}

    raise ASRMalformedResponseError(
        f"Unable to parse Google STT response of type {type(response).__name__}."
    )


def _map_google_exception(exc: Exception) -> ASRError:
    name = type(exc).__name__
    code = getattr(exc, "code", None)
    if name in {"ResourceExhausted", "TooManyRequests"} or code == 429:
        return ASRRateLimitError(f"Google Cloud STT rate/quota limit exceeded: {exc}")
    if name in {"Unauthenticated", "PermissionDenied", "DefaultCredentialsError"} or code in (
        401,
        403,
    ):
        return ASRCredentialError(f"Google Cloud STT credential/permission failure: {exc}")
    return ASRError(f"Google Cloud STT request failed ({name}): {exc}")


class GoogleCloudTranscriber(Transcriber):
    """Replaceable Google Cloud Speech-to-Text adapter."""

    provider_name = "google_cloud_stt"
    is_paid_api = True

    def __init__(
        self,
        config: GoogleCloudSTTConfig | None = None,
        *,
        credentials_path: Path | str | None = None,
        client: Any | None = None,
        client_factory: Callable[[], Any] | None = None,
        allow_paid_api: bool = False,
    ) -> None:
        self.config = config or GoogleCloudSTTConfig()
        self.model_name = self.config.model
        self._explicit_credentials_path = Path(credentials_path) if credentials_path else None
        self._injected_client = client
        self._client_factory = client_factory
        self.allow_paid_api = allow_paid_api

    def provider_config(self) -> dict[str, Any]:
        """Return non-secret Google Cloud STT configuration."""
        return {
            "provider": self.provider_name,
            "model": self.config.model,
            "language_code": self.config.language_code,
            "alternative_language_codes": list(self.config.alternative_language_codes),
            "sample_rate_hertz": self.config.sample_rate_hertz,
            "audio_channel_count": self.config.audio_channel_count,
            "encoding": self.config.encoding,
            "enable_word_time_offsets": self.config.enable_word_time_offsets,
            "enable_automatic_punctuation": self.config.enable_automatic_punctuation,
            "timeout_seconds": self.config.timeout_seconds,
        }

    def _validate_credentials_env(self) -> Path:
        raw_path = (
            str(self._explicit_credentials_path)
            if self._explicit_credentials_path is not None
            else os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
        )
        if not raw_path or not raw_path.strip():
            raise ASRCredentialError(
                "GOOGLE_APPLICATION_CREDENTIALS is not configured. "
                "Set the service-account JSON path in .env or environment variables."
            )
        cred_file = Path(raw_path).expanduser()
        if not cred_file.exists() or not cred_file.is_file():
            raise ASRCredentialError(
                "GOOGLE_APPLICATION_CREDENTIALS points to a missing or invalid file."
            )
        return cred_file

    def _get_client(self) -> tuple[Any, Any | None]:
        if self._injected_client is not None:
            return self._injected_client, None

        self._validate_credentials_env()
        if self._client_factory is not None:
            return self._client_factory(), None

        try:
            from google.cloud import speech
        except ImportError as exc:
            raise ASRDependencyError(
                "The 'google-cloud-speech' package is required for Google Cloud STT. "
                "Install with: pip install -e '.[asr-cloud]'"
            ) from exc

        return speech.SpeechClient(), speech

    def _parse_payload(
        self,
        payload: dict[str, Any],
        *,
        video_id: str,
        language_tags: list[str],
    ) -> tuple[str, list[TranscriptSegment]]:
        results = payload.get("results")
        if results is None or not isinstance(results, list):
            raise ASRMalformedResponseError("Google STT response missing 'results' list.")

        segments: list[TranscriptSegment] = []
        transcript_parts: list[str] = []

        for idx, res in enumerate(results):
            if not isinstance(res, dict):
                raise ASRMalformedResponseError(f"Google STT result {idx} must be a mapping.")
            alts = res.get("alternatives")
            if not isinstance(alts, list) or not alts:
                raise ASRMalformedResponseError(
                    f"Google STT result {idx} missing non-empty 'alternatives'."
                )
            top = alts[0]
            if not isinstance(top, dict):
                raise ASRMalformedResponseError(
                    f"Google STT alternative 0 at result {idx} must be a mapping."
                )
            transcript = top.get("transcript")
            if not isinstance(transcript, str):
                raise ASRMalformedResponseError(
                    f"Google STT result {idx} missing string 'transcript'."
                )

            raw_conf = top.get("confidence")
            confidence: float | None = None
            if raw_conf is not None:
                if not isinstance(raw_conf, (int, float)) or not (0.0 <= float(raw_conf) <= 1.0):
                    raise ASRMalformedResponseError(
                        f"Google STT result {idx} has invalid confidence: {raw_conf}"
                    )
                confidence = float(raw_conf)

            words = top.get("words")
            start_sec = 0.0
            end_sec = 0.0
            if words is not None:
                if not isinstance(words, list):
                    raise ASRMalformedResponseError(
                        f"Google STT result {idx} 'words' field must be a list."
                    )
                parsed_starts: list[float] = []
                parsed_ends: list[float] = []
                for w in words:
                    if not isinstance(w, dict):
                        raise ASRMalformedResponseError(
                            f"Google STT word entry in result {idx} must be a mapping."
                        )
                    ws = _parse_google_duration(w.get("start_time"))
                    we = _parse_google_duration(w.get("end_time"))
                    if ws is not None:
                        parsed_starts.append(ws)
                    if we is not None:
                        parsed_ends.append(we)
                if parsed_starts and parsed_ends:
                    start_sec = min(parsed_starts)
                    end_sec = max(parsed_ends)
                    if start_sec < 0.0 or end_sec < start_sec:
                        raise ASRMalformedResponseError(
                            f"Google STT result {idx} has invalid word timestamps "
                            f"({start_sec}..{end_sec})."
                        )

            transcript_parts.append(transcript.strip())
            segments.append(
                TranscriptSegment(
                    segment_id=f"{video_id}_google_{idx:05d}",
                    video_id=video_id,
                    start_seconds=start_sec,
                    end_seconds=end_sec,
                    text_raw=transcript,
                    language_tags=language_tags,
                    asr_provider=self.provider_name,
                    asr_model=self.model_name,
                    confidence=confidence,
                )
            )

        full_text = " ".join(part for part in transcript_parts if part)
        return full_text, segments

    def transcribe_result(
        self,
        audio_path: Path | str,
        *,
        video_id: str = "unknown",
        language: str | None = None,
    ) -> ASRResult:
        if not self.allow_paid_api:
            raise ASRPaidAPIBlockedError(
                "Paid Google Cloud STT API call blocked. Explicit user confirmation "
                "(--confirm-paid-api) is required."
            )

        resolved_audio = Path(audio_path)
        if not resolved_audio.exists() or not resolved_audio.is_file():
            raise ASRError(f"Audio file does not exist: {resolved_audio}")

        client, speech_mod = self._get_client()
        audio_bytes = resolved_audio.read_bytes()
        primary_lang = language or self.config.language_code

        if speech_mod is not None:
            encoding_enum = getattr(
                speech_mod.RecognitionConfig.AudioEncoding,
                self.config.encoding,
                speech_mod.RecognitionConfig.AudioEncoding.LINEAR16,
            )
            rec_config: Any = speech_mod.RecognitionConfig(
                encoding=encoding_enum,
                sample_rate_hertz=self.config.sample_rate_hertz,
                audio_channel_count=self.config.audio_channel_count,
                language_code=primary_lang,
                alternative_language_codes=list(self.config.alternative_language_codes),
                model=self.config.model,
                enable_word_time_offsets=self.config.enable_word_time_offsets,
                enable_automatic_punctuation=self.config.enable_automatic_punctuation,
            )
            rec_audio: Any = speech_mod.RecognitionAudio(content=audio_bytes)
        else:
            rec_config = {
                "encoding": self.config.encoding,
                "sample_rate_hertz": self.config.sample_rate_hertz,
                "audio_channel_count": self.config.audio_channel_count,
                "language_code": primary_lang,
                "alternative_language_codes": list(self.config.alternative_language_codes),
                "model": self.config.model,
                "enable_word_time_offsets": self.config.enable_word_time_offsets,
                "enable_automatic_punctuation": self.config.enable_automatic_punctuation,
            }
            rec_audio = {"content": audio_bytes}

        try:
            raw_resp = client.recognize(
                config=rec_config,
                audio=rec_audio,
                timeout=self.config.timeout_seconds,
            )
        except ASRError:
            raise
        except Exception as exc:
            raise _map_google_exception(exc) from exc

        payload = _response_to_dict(raw_resp)
        lang_tags = [primary_lang, *self.config.alternative_language_codes]
        full_text, segments = self._parse_payload(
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
            full_text_raw=full_text,
        )
