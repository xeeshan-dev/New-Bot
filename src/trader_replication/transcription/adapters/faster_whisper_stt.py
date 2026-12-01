"""Optional local CPU fallback adapter using faster-whisper."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from trader_replication.config.settings import LocalASRFallbackConfig
from trader_replication.ingestion.service import compute_sha256
from trader_replication.schemas.transcription import ASRResult, TranscriptSegment
from trader_replication.transcription.base import (
    ASRDependencyError,
    ASRError,
    ASRMalformedResponseError,
    Transcriber,
)


class FasterWhisperTranscriber(Transcriber):
    """Optional local CPU transcription adapter (not required for install or tests)."""

    provider_name = "faster_whisper"
    is_paid_api = False

    def __init__(
        self,
        config: LocalASRFallbackConfig | None = None,
        *,
        model: Any | None = None,
        model_factory: Callable[[str, str, str], Any] | None = None,
        languages: list[str] | None = None,
    ) -> None:
        self.config = config or LocalASRFallbackConfig()
        self.model_name = f"{self.config.model_size}-{self.config.compute_type}"
        self._injected_model = model
        self._model_factory = model_factory
        self.languages = languages or ["ur", "en"]

    def provider_config(self) -> dict[str, Any]:
        """Return local faster-whisper configuration."""
        return {
            "provider": self.provider_name,
            "model_size": self.config.model_size,
            "compute_type": self.config.compute_type,
            "device": self.config.device,
            "languages": list(self.languages),
        }

    def _get_model(self) -> Any:
        if self._injected_model is not None:
            return self._injected_model
        if self._model_factory is not None:
            return self._model_factory(
                self.config.model_size,
                self.config.device,
                self.config.compute_type,
            )

        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise ASRDependencyError(
                "The optional 'faster-whisper' package is not installed. "
                "Install with: pip install -e '.[asr-local]'"
            ) from exc

        return WhisperModel(
            self.config.model_size,
            device=self.config.device,
            compute_type=self.config.compute_type,
        )

    def transcribe_result(
        self,
        audio_path: Path | str,
        *,
        video_id: str = "unknown",
        language: str | None = None,
    ) -> ASRResult:
        resolved_audio = Path(audio_path)
        if not resolved_audio.exists() or not resolved_audio.is_file():
            raise ASRError(f"Audio file does not exist: {resolved_audio}")

        model = self._get_model()
        raw_segments_iter, info = model.transcribe(
            str(resolved_audio),
            language=language,
            vad_filter=True,
        )

        segments: list[TranscriptSegment] = []
        raw_dump: list[dict[str, Any]] = []
        text_parts: list[str] = []

        detected_lang = getattr(info, "language", None)
        lang_tags = [detected_lang] if isinstance(detected_lang, str) else list(self.languages)

        for idx, seg in enumerate(raw_segments_iter):
            start = getattr(seg, "start", None)
            end = getattr(seg, "end", None)
            text = getattr(seg, "text", None)
            if (
                not isinstance(start, (int, float))
                or not isinstance(end, (int, float))
                or not isinstance(text, str)
            ):
                raise ASRMalformedResponseError(
                    f"faster-whisper segment {idx} returned invalid fields."
                )
            start_f = float(start)
            end_f = float(end)
            if start_f < 0.0 or end_f < start_f:
                raise ASRMalformedResponseError(
                    f"faster-whisper segment {idx} has invalid timestamps ({start_f}..{end_f})."
                )
            raw_dump.append({"id": idx, "start": start_f, "end": end_f, "text": text})
            text_parts.append(text.strip())
            segments.append(
                TranscriptSegment(
                    segment_id=f"{video_id}_fw_{idx:05d}",
                    video_id=video_id,
                    start_seconds=start_f,
                    end_seconds=end_f,
                    text_raw=text,
                    language_tags=lang_tags,
                    asr_provider=self.provider_name,
                    asr_model=self.model_name,
                    confidence=None,
                )
            )

        return ASRResult(
            video_id=video_id,
            audio_path=resolved_audio,
            audio_sha256=compute_sha256(resolved_audio),
            asr_provider=self.provider_name,
            asr_model=self.model_name,
            provider_config=self.provider_config(),
            raw_response={"language": detected_lang, "segments": raw_dump},
            segments=segments,
            full_text_raw=" ".join(p for p in text_parts if p),
        )
