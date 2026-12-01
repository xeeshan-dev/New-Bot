"""Reproducible multi-provider ASR evaluation runner and report writer."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from trader_replication.config.settings import ASRConfig
from trader_replication.ingestion.service import compute_sha256
from trader_replication.logging import get_logger
from trader_replication.schemas.transcription import (
    AccuracyMetric,
    ASREvaluationReport,
    ASRResult,
    ErrorRateBreakdown,
    NormalizationRulesSummary,
    NormalizedTranscriptOutput,
    ProviderEvaluationResult,
    ReferenceTranscript,
    TimestampQualityMetrics,
)
from trader_replication.transcription.base import ASRError, ASRPaidAPIBlockedError, Transcriber
from trader_replication.transcription.metrics import (
    compute_cer,
    compute_negation_accuracy,
    compute_numeric_accuracy,
    compute_timestamp_quality,
    compute_trading_term_accuracy,
    compute_wer,
)
from trader_replication.transcription.normalization import (
    EvaluationNormalizer,
    safe_populate_segment_normalized,
)
from trader_replication.transcription.reference import load_reference_transcript


def _format_rate(rate: float | None) -> str:
    return f"{rate:.2%}" if rate is not None else "n/a"


def _format_float(val: float | None) -> str:
    return f"{val:.3f}s" if val is not None else "n/a"


def render_evaluation_markdown(report: ASREvaluationReport) -> str:
    """Render an objective Markdown comparison report from evaluation metrics."""
    lines = [
        f"# ASR Evaluation Report — `{report.eval_run_id}`",
        "",
        f"- **Video ID:** `{report.video_id}`",
        f"- **Audio Path:** `{report.audio_path}`",
        f"- **Audio SHA-256:** `{report.audio_sha256}`",
        f"- **Reference Path:** `{report.reference_path}`",
        f"- **Reference SHA-256:** `{report.reference_sha256}`",
        f"- **Reference Status:** `{report.reference_status}`",
        f"- **Created (UTC):** `{report.created_at.isoformat()}`",
        "",
        "## Provider Comparison",
        "",
        "| Provider | Model | WER | CER | Trading Terms | Numbers | Negation | Coverage | Status |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for item in report.provider_results:
        status = "error" if item.error_message else "ok"
        lines.append(
            "| "
            f"`{item.asr_provider}` | `{item.asr_model}` | "
            f"{_format_rate(item.wer.rate)} | {_format_rate(item.cer.rate)} | "
            f"{_format_rate(item.trading_term_accuracy.accuracy)} | "
            f"{_format_rate(item.numeric_accuracy.accuracy)} | "
            f"{_format_rate(item.negation_accuracy.accuracy)} | "
            f"{_format_rate(item.timestamp_quality.reference_coverage_ratio)} | "
            f"{status} |"
        )

    lines.extend(["", "## Provider Details", ""])
    for item in report.provider_results:
        lines.append(f"### `{item.asr_provider}` (`{item.asr_model}`)")
        if item.error_message:
            lines.append(f"- **Error:** {item.error_message}")
        lines.extend(
            [
                f"- **Raw Response:** `{item.raw_response_path}`",
                f"- **Raw Transcript:** `{item.transcript_raw_path}`",
                f"- **Normalized Eval Output:** `{item.transcript_normalized_path}`",
                f"- **Provider Config:** `{item.provider_config_path}`",
                f"- **Missed Trading Terms:** {item.trading_term_accuracy.missed_items}",
                f"- **Missed Numbers:** {item.numeric_accuracy.missed_items}",
                f"- **Missed Negations:** {item.negation_accuracy.missed_items}",
                (
                    "- **Timestamps:** "
                    f"monotonic={item.timestamp_quality.monotonic_timestamps}, "
                    "mean_start_err="
                    f"{_format_float(item.timestamp_quality.mean_abs_start_error_seconds)}, "
                    "mean_end_err="
                    f"{_format_float(item.timestamp_quality.mean_abs_end_error_seconds)}"
                ),
                "",
            ]
        )

    if report.notes:
        lines.append("## Notes")
        lines.append("")
        for note in report.notes:
            lines.append(f"- {note}")

    return "\n".join(lines)


class ASREvaluator:
    """Evaluate one or more ASR providers against a verified reference transcript."""

    def __init__(
        self,
        asr_config: ASRConfig | None = None,
        normalizer: EvaluationNormalizer | None = None,
    ) -> None:
        self.asr_config = asr_config or ASRConfig()
        self.normalizer = normalizer or EvaluationNormalizer(NormalizationRulesSummary())
        self.logger = get_logger("trader_replication.transcription")

    def evaluate(
        self,
        *,
        audio_path: Path,
        reference_path: Path,
        providers: Sequence[Transcriber],
        output_dir: Path,
        video_id: str | None = None,
        language: str | None = None,
        allow_paid_api: bool = False,
        eval_run_id: str | None = None,
    ) -> ASREvaluationReport:
        """Run reproducible ASR evaluation and persist all artifacts separately."""
        if not audio_path.exists() or not audio_path.is_file():
            raise ASRError(f"Audio artifact not found: {audio_path}")
        if not providers:
            raise ValueError("At least one Transcriber provider must be supplied.")

        for provider in providers:
            if provider.is_paid_api and not allow_paid_api:
                raise ASRPaidAPIBlockedError(
                    f"Provider '{provider.provider_name}' uses a paid cloud API. "
                    "Pass explicit confirmation (--confirm-paid-api) before running."
                )

        reference: ReferenceTranscript = load_reference_transcript(reference_path)
        resolved_video_id = video_id or reference.video_id
        audio_sha = compute_sha256(audio_path)
        ref_sha = compute_sha256(reference_path)

        run_id = eval_run_id or (
            f"eval_{resolved_video_id}_{datetime.now(tz=UTC).strftime('%Y%m%dT%H%M%SZ')}_"
            f"{audio_sha[:8]}"
        )
        run_dir = output_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        ref_text = reference.full_text
        critical_terms = self.asr_config.evaluation.critical_terms
        iou_threshold = self.asr_config.evaluation.timestamp_iou_threshold

        provider_results: list[ProviderEvaluationResult] = []
        notes: list[str] = []
        if reference.annotation_status != "verified":
            notes.append(
                f"Reference transcript status is '{reference.annotation_status}' "
                "(not yet 'verified')."
            )

        for provider in providers:
            p_dir = run_dir / "providers" / provider.provider_name
            p_dir.mkdir(parents=True, exist_ok=True)

            cfg_path = p_dir / "provider_config.json"
            raw_resp_path = p_dir / "raw_response.json"
            raw_tx_path = p_dir / "transcript_raw.json"
            norm_tx_path = p_dir / "transcript_normalized.json"

            cfg_path.write_text(
                json.dumps(provider.provider_config(), indent=2),
                encoding="utf-8",
            )

            try:
                result: ASRResult = provider.transcribe_result(
                    audio_path,
                    video_id=resolved_video_id,
                    language=language,
                )
            except ASRError as exc:
                self.logger.error(
                    "asr_provider_evaluation_failed",
                    extra={"provider": provider.provider_name, "error": str(exc)},
                )
                raw_resp_path.write_text(
                    json.dumps({"error": str(exc)}, indent=2),
                    encoding="utf-8",
                )
                raw_tx_path.write_text(json.dumps({"segments": []}, indent=2), encoding="utf-8")
                norm_tx_path.write_text(
                    json.dumps({"full_text_normalized": ""}, indent=2),
                    encoding="utf-8",
                )
                provider_results.append(
                    ProviderEvaluationResult(
                        asr_provider=provider.provider_name,
                        asr_model=provider.model_name,
                        wer=ErrorRateBreakdown(
                            rate=None,
                            substitutions=0,
                            deletions=0,
                            insertions=0,
                            reference_count=len(self.normalizer.tokenize_words(ref_text)),
                            hypothesis_count=0,
                        ),
                        cer=ErrorRateBreakdown(
                            rate=None,
                            substitutions=0,
                            deletions=0,
                            insertions=0,
                            reference_count=len(self.normalizer.tokenize_chars(ref_text)),
                            hypothesis_count=0,
                        ),
                        trading_term_accuracy=AccuracyMetric(
                            accuracy=None,
                            matched_count=0,
                            expected_count=0,
                            hypothesis_count=0,
                        ),
                        numeric_accuracy=AccuracyMetric(
                            accuracy=None,
                            matched_count=0,
                            expected_count=0,
                            hypothesis_count=0,
                        ),
                        negation_accuracy=AccuracyMetric(
                            accuracy=None,
                            matched_count=0,
                            expected_count=0,
                            hypothesis_count=0,
                        ),
                        timestamp_quality=TimestampQualityMetrics(
                            applicable=False,
                            reason=str(exc),
                            segment_count_hypothesis=0,
                            segment_count_reference=len(reference.segments),
                        ),
                        raw_response_path=raw_resp_path,
                        transcript_raw_path=raw_tx_path,
                        transcript_normalized_path=norm_tx_path,
                        provider_config_path=cfg_path,
                        error_message=str(exc),
                    )
                )
                continue

            # Persist raw provider response separately
            raw_resp_path.write_text(
                json.dumps(
                    {
                        "asr_provider": result.asr_provider,
                        "asr_model": result.asr_model,
                        "audio_sha256": result.audio_sha256,
                        "raw_response": result.raw_response,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            # Persist raw ASR segments separately (preserving text_raw untouched)
            raw_only_result = result.model_copy(
                update={
                    "raw_response": None,
                    "segments": [safe_populate_segment_normalized(s) for s in result.segments],
                }
            )
            raw_tx_path.write_text(
                raw_only_result.model_dump_json(indent=2),
                encoding="utf-8",
            )

            # Persist normalized evaluation output separately
            hyp_text = result.full_text_raw or " ".join(s.text_raw for s in result.segments)
            norm_output = NormalizedTranscriptOutput(
                video_id=resolved_video_id,
                asr_provider=result.asr_provider,
                asr_model=result.asr_model,
                rules=self.normalizer.rules,
                full_text_normalized=self.normalizer.normalize_text(hyp_text),
                word_tokens=self.normalizer.tokenize_words(hyp_text),
                segment_texts_normalized=[
                    self.normalizer.normalize_text(s.text_raw) for s in result.segments
                ],
            )
            norm_tx_path.write_text(norm_output.model_dump_json(indent=2), encoding="utf-8")

            wer = compute_wer(ref_text, hyp_text, self.normalizer)
            cer = compute_cer(ref_text, hyp_text, self.normalizer)
            term_acc = compute_trading_term_accuracy(
                reference.segments, hyp_text, critical_terms, self.normalizer
            )
            num_acc = compute_numeric_accuracy(reference.segments, hyp_text, self.normalizer)
            neg_acc = compute_negation_accuracy(reference.segments, hyp_text, self.normalizer)
            ts_quality = compute_timestamp_quality(
                reference.segments,
                result.segments,
                iou_threshold=iou_threshold,
            )

            provider_results.append(
                ProviderEvaluationResult(
                    asr_provider=result.asr_provider,
                    asr_model=result.asr_model,
                    wer=wer,
                    cer=cer,
                    trading_term_accuracy=term_acc,
                    numeric_accuracy=num_acc,
                    negation_accuracy=neg_acc,
                    timestamp_quality=ts_quality,
                    raw_response_path=raw_resp_path,
                    transcript_raw_path=raw_tx_path,
                    transcript_normalized_path=norm_tx_path,
                    provider_config_path=cfg_path,
                )
            )

        report = ASREvaluationReport(
            eval_run_id=run_id,
            video_id=resolved_video_id,
            audio_path=audio_path,
            audio_sha256=audio_sha,
            reference_path=reference_path,
            reference_sha256=ref_sha,
            reference_status=reference.annotation_status,
            normalization_rules=self.normalizer.rules,
            provider_results=provider_results,
            notes=notes,
        )
        (run_dir / "evaluation_report.json").write_text(
            report.model_dump_json(indent=2),
            encoding="utf-8",
        )
        (run_dir / "evaluation_report.md").write_text(
            render_evaluation_markdown(report),
            encoding="utf-8",
        )
        self.logger.info(
            "asr_evaluation_completed",
            extra={"eval_run_id": run_id, "provider_count": len(provider_results)},
        )
        return report
