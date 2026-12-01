"""Mocked unit tests for OpenAI, Google Cloud STT, and optional faster-whisper adapters."""

from __future__ import annotations

import builtins
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from trader_replication.config.settings import GoogleCloudSTTConfig, OpenAIASRConfig
from trader_replication.transcription import (
    ASRCredentialError,
    ASRDependencyError,
    ASRMalformedResponseError,
    ASRPaidAPIBlockedError,
    ASRRateLimitError,
    FasterWhisperTranscriber,
    GoogleCloudTranscriber,
    OpenAITranscriber,
)


def _dummy_audio(tmp_path: Path) -> Path:
    audio = tmp_path / "clip_16k.wav"
    audio.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")
    return audio


class _FakeRateLimitError(Exception):
    status_code = 429


class _FakeAuthError(Exception):
    status_code = 401


class _FakeGoogleResourceExhausted(Exception):
    pass


_FakeGoogleResourceExhausted.__name__ = "ResourceExhausted"


class _FakeGoogleUnauthenticated(Exception):
    pass


_FakeGoogleUnauthenticated.__name__ = "Unauthenticated"


def test_openai_blocks_paid_api_without_opt_in(tmp_path: Path) -> None:
    audio = _dummy_audio(tmp_path)
    adapter = OpenAITranscriber(allow_paid_api=False)
    with pytest.raises(ASRPaidAPIBlockedError):
        adapter.transcribe_result(audio, video_id="vid_1")


def test_openai_missing_credentials_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    audio = _dummy_audio(tmp_path)
    adapter = OpenAITranscriber(allow_paid_api=True)
    with pytest.raises(ASRCredentialError, match="OPENAI_API_KEY"):
        adapter.transcribe_result(audio, video_id="vid_1")


def test_openai_success_preserves_raw_and_redacts_config(tmp_path: Path) -> None:
    audio = _dummy_audio(tmp_path)

    class FakeTranscriptions:
        def create(self, **_kwargs: Any) -> dict[str, Any]:
            return {
                "text": "BTC par entry nahi leni, stop loss 64500 hai.",
                "segments": [
                    {"start": 0.0, "end": 2.4, "text": "BTC par entry nahi leni,"},
                    {"start": 2.4, "end": 4.8, "text": "stop loss 64500 hai."},
                ],
            }

    fake_client = SimpleNamespace(audio=SimpleNamespace(transcriptions=FakeTranscriptions()))
    adapter = OpenAITranscriber(
        OpenAIASRConfig(model="whisper-1", response_format="verbose_json"),
        api_key="sk-secret-do-not-expose",
        client=fake_client,
        allow_paid_api=True,
    )

    cfg = adapter.provider_config()
    assert "api_key" not in cfg
    assert "sk-secret" not in str(cfg)

    res = adapter.transcribe_result(audio, video_id="vid_abc", language="ur")
    assert res.asr_provider == "whisper_cloud"
    assert res.asr_model == "whisper-1"
    assert len(res.segments) == 2
    assert res.segments[0].text_raw == "BTC par entry nahi leni,"
    assert res.segments[1].start_seconds == 2.4
    assert res.segments[1].end_seconds == 4.8
    assert isinstance(res.raw_response, dict)


def test_openai_rate_limit_and_auth_errors(tmp_path: Path) -> None:
    audio = _dummy_audio(tmp_path)

    class RateLimitClient:
        class _Tx:
            def create(self, **_kwargs: Any) -> Any:
                raise _FakeRateLimitError("Too many requests")

        audio = SimpleNamespace(transcriptions=_Tx())

    adapter_rl = OpenAITranscriber(client=RateLimitClient(), allow_paid_api=True)
    with pytest.raises(ASRRateLimitError):
        adapter_rl.transcribe_result(audio)

    class AuthFailClient:
        class _Tx:
            def create(self, **_kwargs: Any) -> Any:
                raise _FakeAuthError("Invalid API key")

        audio = SimpleNamespace(transcriptions=_Tx())

    adapter_auth = OpenAITranscriber(client=AuthFailClient(), allow_paid_api=True)
    with pytest.raises(ASRCredentialError):
        adapter_auth.transcribe_result(audio)


@pytest.mark.parametrize(
    "bad_payload",
    [
        "not-a-dict",
        {"segments": []},  # missing text
        {"text": "hello"},  # missing segments for verbose_json
        {"text": "hello", "segments": [{"start": 5.0, "end": 2.0, "text": "bad order"}]},
        {"text": "hello", "segments": [{"start": -1.0, "end": 1.0, "text": "negative"}]},
    ],
)
def test_openai_malformed_responses_raise(tmp_path: Path, bad_payload: Any) -> None:
    audio = _dummy_audio(tmp_path)

    class BadClient:
        class _Tx:
            def create(self, **_kwargs: Any) -> Any:
                return bad_payload

        audio = SimpleNamespace(transcriptions=_Tx())

    adapter = OpenAITranscriber(client=BadClient(), allow_paid_api=True)
    with pytest.raises(ASRMalformedResponseError):
        adapter.transcribe_result(audio)


def test_google_blocks_paid_api_without_opt_in(tmp_path: Path) -> None:
    audio = _dummy_audio(tmp_path)
    adapter = GoogleCloudTranscriber(allow_paid_api=False)
    with pytest.raises(ASRPaidAPIBlockedError):
        adapter.transcribe_result(audio)


def test_google_missing_or_invalid_credentials_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio = _dummy_audio(tmp_path)
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    adapter = GoogleCloudTranscriber(allow_paid_api=True)
    with pytest.raises(ASRCredentialError, match="GOOGLE_APPLICATION_CREDENTIALS"):
        adapter.transcribe_result(audio)

    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(tmp_path / "nonexistent.json"))
    with pytest.raises(ASRCredentialError, match="missing or invalid"):
        adapter.transcribe_result(audio)


def test_google_success_extracts_word_offsets(tmp_path: Path) -> None:
    audio = _dummy_audio(tmp_path)

    class FakeClient:
        def recognize(self, **_kwargs: Any) -> Any:
            return SimpleNamespace(
                results=[
                    SimpleNamespace(
                        alternatives=[
                            SimpleNamespace(
                                transcript="اسٹاپ لاس 64500 پر رکھیں",
                                confidence=0.91,
                                words=[
                                    SimpleNamespace(
                                        word="اسٹاپ",
                                        start_time=timedelta(seconds=0.2),
                                        end_time=timedelta(seconds=0.8),
                                    ),
                                    SimpleNamespace(
                                        word="رکھیں",
                                        start_time=timedelta(seconds=1.5),
                                        end_time=timedelta(seconds=2.1),
                                    ),
                                ],
                            )
                        ]
                    )
                ]
            )

    adapter = GoogleCloudTranscriber(
        GoogleCloudSTTConfig(),
        client=FakeClient(),
        allow_paid_api=True,
    )
    res = adapter.transcribe_result(audio, video_id="vid_g1")
    assert res.asr_provider == "google_cloud_stt"
    assert len(res.segments) == 1
    assert res.segments[0].start_seconds == pytest.approx(0.2)
    assert res.segments[0].end_seconds == pytest.approx(2.1)
    assert res.segments[0].confidence == pytest.approx(0.91)
    assert "64500" in res.full_text_raw


def test_google_rate_limit_auth_and_malformed(tmp_path: Path) -> None:
    audio = _dummy_audio(tmp_path)

    class RateLimitClient:
        def recognize(self, **_kwargs: Any) -> Any:
            raise _FakeGoogleResourceExhausted("Quota exceeded")

    with pytest.raises(ASRRateLimitError):
        GoogleCloudTranscriber(client=RateLimitClient(), allow_paid_api=True).transcribe_result(
            audio
        )

    class AuthClient:
        def recognize(self, **_kwargs: Any) -> Any:
            raise _FakeGoogleUnauthenticated("Invalid service account")

    with pytest.raises(ASRCredentialError):
        GoogleCloudTranscriber(client=AuthClient(), allow_paid_api=True).transcribe_result(audio)

    class MalformedClient:
        def recognize(self, **_kwargs: Any) -> Any:
            return {"results": [{"alternatives": []}]}

    with pytest.raises(ASRMalformedResponseError):
        GoogleCloudTranscriber(client=MalformedClient(), allow_paid_api=True).transcribe_result(
            audio
        )


def test_faster_whisper_optional_dependency_and_mocked_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio = _dummy_audio(tmp_path)

    # Simulate missing optional faster_whisper dependency
    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "faster_whisper":
            raise ImportError("No module named 'faster_whisper'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ASRDependencyError, match="asr-local"):
        FasterWhisperTranscriber().transcribe_result(audio)

    class FakeModel:
        def transcribe(self, *_args: Any, **_kwargs: Any) -> tuple[list[Any], Any]:
            segs = [SimpleNamespace(start=0.0, end=1.5, text="Long entry above 65000")]
            info = SimpleNamespace(language="ur")
            return segs, info

    adapter = FasterWhisperTranscriber(model=FakeModel())
    segs = adapter.transcribe(audio, video_id="vid_fw")
    assert len(segs) == 1
    assert segs[0].asr_provider == "faster_whisper"
    assert segs[0].text_raw == "Long entry above 65000"
