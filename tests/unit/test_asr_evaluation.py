"""Unit tests for ASR normalization, metrics, reference validation, evaluator, and CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from trader_replication.cli import app
from trader_replication.ingestion.service import compute_sha256
from trader_replication.schemas.transcription import (
    ASRResult,
    ReferenceSegment,
    ReferenceTranscript,
    TranscriptSegment,
)
from trader_replication.transcription import (
    ASREvaluator,
    ASRPaidAPIBlockedError,
    EvaluationNormalizer,
    ReferenceTranscriptError,
    Transcriber,
    compute_cer,
    compute_negation_accuracy,
    compute_numeric_accuracy,
    compute_timestamp_quality,
    compute_trading_term_accuracy,
    compute_wer,
    create_reference_template,
    load_reference_transcript,
    safe_populate_segment_normalized,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
runner = CliRunner()


class _MockTranscriber(Transcriber):
    def __init__(
        self,
        provider_name: str,
        model_name: str,
        segments: list[tuple[float, float, str]],
        *,
        is_paid_api: bool = False,
    ) -> None:
        self.provider_name = provider_name
        self.model_name = model_name
        self._segments = segments
        self.is_paid_api = is_paid_api

    def provider_config(self) -> dict[str, Any]:
        return {"provider": self.provider_name, "model": self.model_name}

    def transcribe_result(
        self,
        audio_path: Path | str,
        *,
        video_id: str = "unknown",
        language: str | None = None,
    ) -> ASRResult:
        path = Path(audio_path)
        segs = [
            TranscriptSegment(
                segment_id=f"{video_id}_{self.provider_name}_{idx:03d}",
                video_id=video_id,
                start_seconds=s,
                end_seconds=e,
                text_raw=txt,
                asr_provider=self.provider_name,
                asr_model=self.model_name,
            )
            for idx, (s, e, txt) in enumerate(self._segments)
        ]
        return ASRResult(
            video_id=video_id,
            audio_path=path,
            audio_sha256=compute_sha256(path),
            asr_provider=self.provider_name,
            asr_model=self.model_name,
            provider_config=self.provider_config(),
            raw_response={"mock": True, "segments": len(segs)},
            segments=segs,
            full_text_raw=" ".join(t for _, _, t in self._segments),
        )


def test_normalization_rules_and_raw_preservation() -> None:
    normalizer = EvaluationNormalizer()
    raw = "اسٹاپ لاس 65,400.5 پر رکھیں، Entry نہیں لینی! BTC ۶۵۴۰۰"
    normalized = normalizer.normalize_text(raw)
    assert "65400.5" in normalized
    assert "65400" in normalized
    assert "entry" in normalized
    assert "!" not in normalized
    assert "،" not in normalized

    # Arabic kaf/yeh/heh canonicalized to Urdu forms
    assert normalizer.normalize_text("ك ي ه") == normalizer.normalize_text("ک ی ہ")

    seg = TranscriptSegment(
        segment_id="s1",
        video_id="v1",
        start_seconds=0.0,
        end_seconds=1.0,
        text_raw="  Stop loss   65,000  nahi lagana  ",
        asr_provider="mock",
        asr_model="m1",
    )
    updated = safe_populate_segment_normalized(seg)
    assert updated.text_raw == seg.text_raw
    assert updated.text_normalized == "Stop loss 65,000 nahi lagana"


def test_wer_cer_and_domain_metrics() -> None:
    ref_segs = [
        ReferenceSegment(
            segment_id="r1",
            start_seconds=0.0,
            end_seconds=3.0,
            text="BTC stop loss 64500 entry nahi leni",
            critical_terms=["stop loss", "entry"],
            numbers=["64500"],
            has_negation=True,
        ),
        ReferenceSegment(
            segment_id="r2",
            start_seconds=3.0,
            end_seconds=6.0,
            text="take profit 1.5% rakho",
            critical_terms=["take profit"],
            numbers=["1.5%"],
            has_negation=False,
        ),
    ]
    ref_full = " ".join(s.text for s in ref_segs)
    hyp_full = "BTC stop loss 64500 entry leni take profit 2.0% rakho"

    wer = compute_wer(ref_full, hyp_full)
    # 1 deletion ("nahi") + 1 substitution ("1.5%" -> "2.0%") over 11 ref words = 2/11
    assert wer.rate == pytest.approx(round(2 / 11, 6))
    assert wer.deletions == 1
    assert wer.substitutions == 1

    cer = compute_cer(ref_full, hyp_full)
    assert cer.rate is not None and cer.rate > 0.0

    term_acc = compute_trading_term_accuracy(
        ref_segs, hyp_full, ["stop loss", "take profit", "entry"]
    )
    assert term_acc.accuracy == pytest.approx(1.0)

    num_acc = compute_numeric_accuracy(ref_segs, hyp_full)
    assert num_acc.accuracy == pytest.approx(0.5)
    assert num_acc.missed_items == ["1.5%"]

    neg_acc = compute_negation_accuracy(ref_segs, hyp_full)
    assert neg_acc.accuracy == pytest.approx(0.0)
    assert neg_acc.missed_items == ["nahi"]


def test_timestamp_quality_metrics() -> None:
    ref_segs = [
        ReferenceSegment(segment_id="r1", start_seconds=0.0, end_seconds=2.0, text="one"),
        ReferenceSegment(segment_id="r2", start_seconds=2.0, end_seconds=4.0, text="two"),
    ]
    hyp_segs = [
        TranscriptSegment(
            segment_id="h1",
            video_id="v1",
            start_seconds=0.1,
            end_seconds=1.9,
            text_raw="one",
            asr_provider="p",
            asr_model="m",
        ),
        TranscriptSegment(
            segment_id="h2",
            video_id="v1",
            start_seconds=2.2,
            end_seconds=4.0,
            text_raw="two",
            asr_provider="p",
            asr_model="m",
        ),
    ]
    ts = compute_timestamp_quality(ref_segs, hyp_segs, iou_threshold=0.3)
    assert ts.applicable is True
    assert ts.monotonic_timestamps is True
    assert ts.non_negative_timestamps is True
    assert ts.matched_segment_count == 2
    assert ts.reference_coverage_ratio is not None and ts.reference_coverage_ratio > 0.8
    assert ts.mean_abs_start_error_seconds == pytest.approx(0.15)
    assert ts.mean_abs_end_error_seconds == pytest.approx(0.05)

    untimed_ref = [ReferenceSegment(segment_id="u1", text="no times")]
    ts_untimed = compute_timestamp_quality(untimed_ref, hyp_segs)
    assert ts_untimed.applicable is False


def test_reference_template_rejects_unverified_and_evaluator_stores_separately(
    tmp_path: Path,
) -> None:
    audio = tmp_path / "audio_16k_mono.wav"
    audio.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")
    tpl_path = tmp_path / "ref_template.json"

    create_reference_template(
        video_id="vid_1", audio_path=audio, output_path=tpl_path, annotator="Z"
    )
    with pytest.raises(ReferenceTranscriptError, match="template"):
        load_reference_transcript(tpl_path)

    verified_path = tmp_path / "ref_verified.json"
    verified = ReferenceTranscript(
        video_id="vid_1",
        audio_path=str(audio),
        audio_sha256=compute_sha256(audio),
        annotator="Z",
        annotation_status="verified",
        segments=[
            ReferenceSegment(
                segment_id="r1",
                start_seconds=0.0,
                end_seconds=2.5,
                text="long entry 65000 stop loss nahi lagana",
            )
        ],
    )
    verified_path.write_text(verified.model_dump_json(indent=2), encoding="utf-8")

    paid_mock = _MockTranscriber(
        "whisper_cloud",
        "whisper-1",
        [(0.0, 2.5, "long entry 65000 stop loss nahi lagana")],
        is_paid_api=True,
    )
    local_mock = _MockTranscriber(
        "faster_whisper",
        "small-int8",
        [(0.0, 2.5, "long entry 65000 stop loss lagana")],
        is_paid_api=False,
    )

    evaluator = ASREvaluator()
    with pytest.raises(ASRPaidAPIBlockedError):
        evaluator.evaluate(
            audio_path=audio,
            reference_path=verified_path,
            providers=[paid_mock],
            output_dir=tmp_path / "evals",
            allow_paid_api=False,
        )

    report = evaluator.evaluate(
        audio_path=audio,
        reference_path=verified_path,
        providers=[paid_mock, local_mock],
        output_dir=tmp_path / "evals",
        allow_paid_api=True,
        eval_run_id="eval_test_run",
    )
    assert len(report.provider_results) == 2
    assert report.provider_results[0].wer.rate == pytest.approx(0.0)
    assert report.provider_results[1].negation_accuracy.accuracy == pytest.approx(0.0)

    for item in report.provider_results:
        assert item.provider_config_path.exists()
        assert item.raw_response_path.exists()
        assert item.transcript_raw_path.exists()
        assert item.transcript_normalized_path.exists()
        raw_payload = json.loads(item.transcript_raw_path.read_text(encoding="utf-8"))
        assert raw_payload["raw_response"] is None
        assert "text_raw" in raw_payload["segments"][0]

    assert (tmp_path / "evals" / "eval_test_run" / "evaluation_report.json").exists()
    assert (tmp_path / "evals" / "eval_test_run" / "evaluation_report.md").exists()


def test_cli_opt_in_guards_and_template_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio = tmp_path / "sample.wav"
    audio.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")
    tpl_out = tmp_path / "tpl.json"

    res_tpl = runner.invoke(
        app,
        [
            "init-reference-transcript",
            "--video-id",
            "vid_cli",
            "--audio-path",
            str(audio),
            "--output",
            str(tpl_out),
            "--project-root",
            str(tmp_path),
            "--config-dir",
            str(REPO_ROOT / "configs"),
            "--json",
        ],
    )
    assert res_tpl.exit_code == 0, res_tpl.stderr
    assert tpl_out.exists()

    ref_verified = tmp_path / "verified.json"
    ref_verified.write_text(
        ReferenceTranscript(
            video_id="vid_cli",
            audio_path=str(audio),
            annotation_status="verified",
            segments=[ReferenceSegment(segment_id="s0", text="entry 65000")],
        ).model_dump_json(indent=2),
        encoding="utf-8",
    )

    # Without --confirm-paid-api in non-interactive CliRunner, paid providers must be blocked
    blocked_eval = runner.invoke(
        app,
        [
            "evaluate-asr",
            "--video-id",
            "vid_cli",
            "--audio-path",
            str(audio),
            "--reference",
            str(ref_verified),
            "--provider",
            "whisper_cloud",
            "--project-root",
            str(tmp_path),
            "--config-dir",
            str(REPO_ROOT / "configs"),
        ],
    )
    assert blocked_eval.exit_code == 1
    assert "--confirm-paid-api" in blocked_eval.stderr

    blocked_tx = runner.invoke(
        app,
        [
            "transcribe",
            "--video-id",
            "vid_cli",
            "--audio-path",
            str(audio),
            "--provider",
            "google_cloud_stt",
            "--project-root",
            str(tmp_path),
            "--config-dir",
            str(REPO_ROOT / "configs"),
        ],
    )
    assert blocked_tx.exit_code == 1
    assert "--confirm-paid-api" in blocked_tx.stderr

    # Explicit opt-in with mocked adapter succeeds via CLI
    monkeypatch.setattr(
        "trader_replication.cli._build_transcriber",
        lambda name, _settings, allow_paid_api: _MockTranscriber(
            name, "mock-v1", [(0.0, 1.0, "entry 65000")], is_paid_api=True
        ),
    )
    ok_eval = runner.invoke(
        app,
        [
            "evaluate-asr",
            "--video-id",
            "vid_cli",
            "--audio-path",
            str(audio),
            "--reference",
            str(ref_verified),
            "--provider",
            "whisper_cloud",
            "--confirm-paid-api",
            "--project-root",
            str(tmp_path),
            "--config-dir",
            str(REPO_ROOT / "configs"),
            "--json",
        ],
    )
    assert ok_eval.exit_code == 0, ok_eval.stderr
    report = json.loads(ok_eval.stdout)
    assert report["provider_results"][0]["wer"]["rate"] == 0.0
