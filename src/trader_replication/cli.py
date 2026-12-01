"""Command-line entry point for the trader_replication research pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated

import typer

from trader_replication import __version__
from trader_replication.alignment import TimelineService
from trader_replication.backtest import BacktestEngine, BacktestError
from trader_replication.config import ConfigurationError, Settings, load_settings
from trader_replication.config.settings import DenseWindowConfig
from trader_replication.events import (
    DeterministicEventExtractor,
    EventExtractionError,
    EventReviewError,
    EventReviewService,
    LLMEventExtractor,
)
from trader_replication.health import run_health_check
from trader_replication.ingestion import (
    IngestionError,
    VideoCatalog,
    download_permitted_video,
    ingest_local_video,
)
from trader_replication.logging import configure_logging, get_logger
from trader_replication.market_data import MarketDataValidationError, MarketDataValidator
from trader_replication.matching import (
    DiscrepancyReporter,
    PaperTradingEngine,
    PaperTradingError,
    TradeMatchingService,
)
from trader_replication.media import MediaProcessingError, MediaProcessor
from trader_replication.rules import (
    DeterministicRuleExtractor,
    LLMRuleExtractor,
    RuleExtractionError,
    RuleReviewError,
    RuleReviewService,
)
from trader_replication.schemas.backtest import (
    BacktestReport,
    BacktestRunConfig,
    CostModelConfig,
    MarketType,
    PositionSizingConfig,
)
from trader_replication.schemas.events import ReviewDecisionType, ReviewedEventsBundle, TradeEvent
from trader_replication.schemas.matching import (
    MatchingConfig,
    MatchingTolerances,
    PaperTradingConfig,
)
from trader_replication.schemas.media import AccessBasis, MediaManifest, SourceType
from trader_replication.schemas.rules import RuleKnowledgeBase, RuleReviewStatus
from trader_replication.schemas.strategy import SignalTiming, StrategyConfig
from trader_replication.schemas.transcription import ASRResult, TranscriptSegment
from trader_replication.schemas.vision import ScreenObservation
from trader_replication.strategy import DeterministicStrategyEngine, StrategyEngineError
from trader_replication.transcription import (
    ASRError,
    ASREvaluator,
    FasterWhisperTranscriber,
    GoogleCloudTranscriber,
    OpenAITranscriber,
    ReferenceTranscriptError,
    Transcriber,
    create_reference_template,
)
from trader_replication.transcription.normalization import safe_populate_segment_normalized
from trader_replication.vision import RapidOCRAdapter, VisionDependencyError, VisionError

app = typer.Typer(
    name="trader-replication",
    help="Evidence-driven trading strategy replication research CLI.",
    no_args_is_help=True,
)


def _load_or_exit(config_dir: Path | None, project_root: Path | None) -> Settings:
    try:
        settings = load_settings(config_dir=config_dir, project_root=project_root)
    except ConfigurationError as exc:
        typer.secho(f"Configuration error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc

    configure_logging(
        level=settings.app.logging.level,
        log_format=settings.app.logging.format,
    )
    return settings


def _open_catalog(settings: Settings) -> VideoCatalog:
    db_path = settings.resolved_paths()["catalog_db"]
    return VideoCatalog(db_path)


def _build_transcriber(
    provider_name: str,
    settings: Settings,
    *,
    allow_paid_api: bool,
) -> Transcriber:
    if provider_name == "whisper_cloud":
        return OpenAITranscriber(
            settings.asr.openai,
            allow_paid_api=allow_paid_api,
            languages=settings.asr.languages,
        )
    if provider_name == "google_cloud_stt":
        return GoogleCloudTranscriber(
            settings.asr.google_cloud_stt,
            allow_paid_api=allow_paid_api,
        )
    if provider_name == "faster_whisper":
        return FasterWhisperTranscriber(
            settings.asr.local_fallback,
            languages=settings.asr.languages,
        )
    raise typer.BadParameter(
        f"Unknown ASR provider '{provider_name}'. "
        "Supported: whisper_cloud, google_cloud_stt, faster_whisper."
    )


def _require_paid_confirmation(
    provider_names: list[str],
    confirm_paid_api: bool,
) -> bool:
    paid = [p for p in provider_names if p in {"whisper_cloud", "google_cloud_stt"}]
    if not paid:
        return False
    if confirm_paid_api:
        return True
    if not sys.stdin.isatty():
        typer.secho(
            f"Paid cloud ASR provider(s) requested ({', '.join(paid)}). "
            "Pass --confirm-paid-api explicitly to authorize API requests.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)
    approved = typer.confirm(
        f"This will send audio to paid cloud ASR API(s): {', '.join(paid)}. Proceed?",
        default=False,
    )
    if not approved:
        typer.secho("Aborted: paid cloud ASR request not confirmed.", err=True)
        raise typer.Exit(code=1)
    return True


def _resolve_audio_for_cli(
    settings: Settings,
    *,
    video_id: str | None,
    audio_path: Path | None,
) -> tuple[str, Path]:
    if audio_path is not None:
        resolved = audio_path.expanduser().resolve()
        return video_id or resolved.stem, resolved
    if video_id is None:
        typer.secho("Provide either --video-id or --audio-path.", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)
    cat = _open_catalog(settings)
    artifact = cat.get_audio_artifact(video_id)
    if artifact is None:
        typer.secho(
            f"No processed audio artifact found for video_id '{video_id}'. "
            "Run 'trader-replication process' first or pass --audio-path.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)
    return video_id, artifact.asr_audio_path


@app.command()
def version() -> None:
    """Print the installed package version."""
    typer.echo(__version__)


@app.command()
def health(
    config_dir: Annotated[
        Path | None,
        typer.Option(
            "--config-dir",
            help="Path to YAML configuration directory (defaults to configs/).",
        ),
    ] = None,
    project_root: Annotated[
        Path | None,
        typer.Option(
            "--project-root",
            help="Project root directory (defaults to current working directory).",
        ),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option(
            "--json",
            help="Output the health report as JSON.",
        ),
    ] = False,
) -> None:
    """Verify configuration, storage paths, external media tools, and safety invariants."""
    settings = _load_or_exit(config_dir=config_dir, project_root=project_root)
    logger = get_logger("trader_replication.cli")
    report = run_health_check(settings)
    logger.info("health_check_completed", extra={"overall_status": report.overall_status})

    if json_output:
        typer.echo(report.model_dump_json(indent=2))
    else:
        typer.echo(f"trader-replication {report.package_version} ({report.overall_status})")
        for item in report.checks:
            typer.echo(f"  [{item.status.upper()}] {item.name}: {item.detail}")

    if report.overall_status == "unhealthy":
        raise typer.Exit(code=1)


@app.command("show-config")
def show_config(
    config_dir: Annotated[
        Path | None,
        typer.Option(
            "--config-dir",
            help="Path to YAML configuration directory (defaults to configs/).",
        ),
    ] = None,
    project_root: Annotated[
        Path | None,
        typer.Option(
            "--project-root",
            help="Project root directory (defaults to current working directory).",
        ),
    ] = None,
) -> None:
    """Print the validated non-secret configuration as JSON."""
    settings = _load_or_exit(config_dir=config_dir, project_root=project_root)
    typer.echo(settings.model_dump_json(indent=2))


@app.command()
def ingest(
    source: Annotated[
        str,
        typer.Argument(help="Local video file path (or authorized URL with permitted_download)."),
    ],
    title: Annotated[str | None, typer.Option("--title", help="Optional video title.")] = None,
    channel: Annotated[
        str, typer.Option("--channel", help="Source channel or author.")
    ] = "unknown",
    source_type: Annotated[
        SourceType,
        typer.Option("--source-type", help="livestream|recording|tutorial|recap|unknown"),
    ] = "unknown",
    access_basis: Annotated[
        AccessBasis,
        typer.Option("--access-basis", help="user_provided|permitted_download|transcript_only"),
    ] = "user_provided",
    published_at: Annotated[
        str | None, typer.Option("--published-at", help="Optional ISO-8601 date.")
    ] = None,
    config_dir: Annotated[
        Path | None,
        typer.Option("--config-dir", help="Path to YAML configuration directory."),
    ] = None,
    project_root: Annotated[
        Path | None,
        typer.Option("--project-root", help="Project root directory."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output the ingestion result as JSON."),
    ] = False,
) -> None:
    """Register a local (or explicitly permitted) source video into the SQLite catalog."""
    settings = _load_or_exit(config_dir=config_dir, project_root=project_root)
    catalog_db = _open_catalog(settings)
    logger = get_logger("trader_replication.cli")

    is_url = source.startswith(("http://", "https://"))
    try:
        if is_url:
            raw_dir = settings.resolved_paths()["raw_dir"]
            local_file = download_permitted_video(
                source,
                raw_dir,
                allow_yt_dlp=settings.media.acquisition.allow_yt_dlp,
                access_basis=access_basis,
            )
            source_url: str | None = source
        else:
            local_file = Path(source)
            source_url = None

        result = ingest_local_video(
            catalog_db,
            local_file,
            title=title,
            channel=channel,
            published_at=published_at,
            source_type=source_type,
            source_url=source_url,
            access_basis=access_basis,
            ffprobe_bin=settings.media.ffprobe_bin,
        )
    except IngestionError as exc:
        logger.error("video_ingest_failed", extra={"source": source, "error": str(exc)})
        typer.secho(f"Ingestion error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    logger.info(
        "video_ingested",
        extra={
            "video_id": result.video.video_id,
            "deduplicated": result.deduplicated,
            "status": result.video.processing_status,
        },
    )
    if json_output:
        typer.echo(result.model_dump_json(indent=2))
    else:
        tag = " (duplicate SHA-256; existing entry)" if result.deduplicated else ""
        typer.echo(
            f"{result.video.video_id}{tag} | status={result.video.processing_status} "
            f"| duration={result.video.duration_seconds:.2f}s | title={result.video.title}"
        )


def _parse_dense_windows(specs: list[str] | None) -> list[DenseWindowConfig] | None:
    if not specs:
        return None
    windows: list[DenseWindowConfig] = []
    for raw in specs:
        parts = raw.split(":")
        if len(parts) not in {2, 3}:
            raise typer.BadParameter(
                f"Invalid --dense-window '{raw}'. Expected START:END or START:END:INTERVAL."
            )
        try:
            start = float(parts[0])
            end = float(parts[1])
            interval = float(parts[2]) if len(parts) == 3 else 1.0
            windows.append(
                DenseWindowConfig(
                    start_seconds=start,
                    end_seconds=end,
                    interval_seconds=interval,
                )
            )
        except Exception as exc:
            raise typer.BadParameter(f"Invalid --dense-window '{raw}': {exc}") from exc
    return windows


@app.command()
def process(
    video_id: Annotated[str, typer.Argument(help="Cataloged video_id to process.")],
    frame_interval: Annotated[
        float | None,
        typer.Option("--frame-interval", help="Override coarse frame sampling interval (seconds)."),
    ] = None,
    dense_window: Annotated[
        list[str] | None,
        typer.Option(
            "--dense-window",
            help="Repeatable dense window START:END[:INTERVAL] in seconds.",
        ),
    ] = None,
    force: Annotated[
        bool,
        typer.Option("--force", help="Re-extract artifacts even if already complete."),
    ] = False,
    config_dir: Annotated[
        Path | None,
        typer.Option("--config-dir", help="Path to YAML configuration directory."),
    ] = None,
    project_root: Annotated[
        Path | None,
        typer.Option("--project-root", help="Project root directory."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output the MediaManifest as JSON."),
    ] = False,
) -> None:
    """Extract 16 kHz mono audio, original audio, and timestamped frames for a cataloged video."""
    settings = _load_or_exit(config_dir=config_dir, project_root=project_root)
    catalog_db = _open_catalog(settings)
    processor = MediaProcessor(settings=settings, catalog=catalog_db)
    parsed_windows = _parse_dense_windows(dense_window)

    try:
        manifest = processor.process_video(
            video_id,
            interval_seconds=frame_interval,
            dense_windows=parsed_windows,
            force=force,
        )
    except MediaProcessingError as exc:
        typer.secho(f"Media processing error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    if json_output:
        typer.echo(manifest.model_dump_json(indent=2))
    else:
        audio_info = str(manifest.audio.asr_audio_path) if manifest.audio else "none"
        typer.echo(
            f"Processed {manifest.video_id} | audio={audio_info} | frames={len(manifest.frames)}"
        )


@app.command()
def catalog(
    config_dir: Annotated[
        Path | None,
        typer.Option("--config-dir", help="Path to YAML configuration directory."),
    ] = None,
    project_root: Annotated[
        Path | None,
        typer.Option("--project-root", help="Project root directory."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output catalog entries as JSON."),
    ] = False,
) -> None:
    """List all registered videos in the SQLite catalog."""
    settings = _load_or_exit(config_dir=config_dir, project_root=project_root)
    cat = _open_catalog(settings)
    videos = cat.list_videos()

    if json_output:
        payload = [v.model_dump(mode="json") for v in videos]
        typer.echo(json.dumps(payload, indent=2))
    elif not videos:
        typer.echo("Catalog is empty.")
    else:
        for v in videos:
            typer.echo(
                f"{v.video_id} | {v.processing_status:<10} | {v.duration_seconds:7.2f}s | "
                f"{v.sha256[:12]} | {v.title}"
            )


@app.command("init-reference-transcript")
def init_reference_transcript(
    video_id: Annotated[
        str | None,
        typer.Option("--video-id", help="Cataloged video_id to generate template for."),
    ] = None,
    audio_path: Annotated[
        Path | None,
        typer.Option("--audio-path", help="Direct audio path if not reading from catalog."),
    ] = None,
    output_path: Annotated[
        Path | None,
        typer.Option("--output", help="Destination JSON path for the reference template."),
    ] = None,
    annotator: Annotated[str, typer.Option("--annotator", help="Human annotator name.")] = "",
    config_dir: Annotated[
        Path | None,
        typer.Option("--config-dir", help="Path to YAML configuration directory."),
    ] = None,
    project_root: Annotated[
        Path | None,
        typer.Option("--project-root", help="Project root directory."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output the generated template as JSON."),
    ] = False,
) -> None:
    """Generate a blank human reference-transcript JSON template without fabricating text."""
    settings = _load_or_exit(config_dir=config_dir, project_root=project_root)
    resolved_vid, resolved_audio = _resolve_audio_for_cli(
        settings, video_id=video_id, audio_path=audio_path
    )
    dest = output_path or (
        settings.resolved_paths()["processed_dir"]
        / resolved_vid
        / "reference_transcript.template.json"
    )
    template = create_reference_template(
        video_id=resolved_vid,
        audio_path=resolved_audio,
        output_path=dest,
        annotator=annotator,
    )
    if json_output:
        typer.echo(template.model_dump_json(indent=2))
    else:
        typer.echo(f"Created reference transcript template: {dest}")


@app.command("transcribe")
def transcribe_cmd(
    video_id: Annotated[
        str | None,
        typer.Option("--video-id", help="Cataloged video_id with extracted ASR audio."),
    ] = None,
    audio_path: Annotated[
        Path | None,
        typer.Option("--audio-path", help="Direct audio path override."),
    ] = None,
    provider: Annotated[
        str | None,
        typer.Option(
            "--provider",
            help="ASR provider: whisper_cloud|google_cloud_stt|faster_whisper",
        ),
    ] = None,
    language: Annotated[
        str | None,
        typer.Option("--language", help="Optional BCP-47/ISO language override."),
    ] = None,
    confirm_paid_api: Annotated[
        bool,
        typer.Option(
            "--confirm-paid-api",
            help="Explicitly authorize paid cloud ASR API request.",
        ),
    ] = False,
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", help="Destination folder for raw transcript artifacts."),
    ] = None,
    config_dir: Annotated[
        Path | None,
        typer.Option("--config-dir", help="Path to YAML configuration directory."),
    ] = None,
    project_root: Annotated[
        Path | None,
        typer.Option("--project-root", help="Project root directory."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output raw ASRResult summary as JSON."),
    ] = False,
) -> None:
    """Opt-in transcription of one audio artifact, preserving raw output and config."""
    settings = _load_or_exit(config_dir=config_dir, project_root=project_root)
    resolved_vid, resolved_audio = _resolve_audio_for_cli(
        settings, video_id=video_id, audio_path=audio_path
    )
    chosen = provider or settings.asr.primary_provider
    allow_paid = _require_paid_confirmation([chosen], confirm_paid_api)
    adapter = _build_transcriber(chosen, settings, allow_paid_api=allow_paid)

    try:
        result = adapter.transcribe_result(
            resolved_audio, video_id=resolved_vid, language=language
        )
    except ASRError as exc:
        typer.secho(f"Transcription error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    dest_dir = output_dir or (
        settings.resolved_paths()["processed_dir"] / resolved_vid / "transcripts" / chosen
    )
    dest_dir.mkdir(parents=True, exist_ok=True)
    (dest_dir / "provider_config.json").write_text(
        json.dumps(adapter.provider_config(), indent=2), encoding="utf-8"
    )
    (dest_dir / "raw_response.json").write_text(
        json.dumps(result.raw_response, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    populated = result.model_copy(
        update={
            "raw_response": None,
            "segments": [safe_populate_segment_normalized(s) for s in result.segments],
        }
    )
    (dest_dir / "transcript_raw.json").write_text(
        populated.model_dump_json(indent=2), encoding="utf-8"
    )

    if json_output:
        typer.echo(populated.model_dump_json(indent=2))
    else:
        typer.echo(
            f"Transcribed {resolved_vid} with {chosen} ({len(populated.segments)} segments) "
            f"-> {dest_dir}"
        )


@app.command("evaluate-asr")
def evaluate_asr(
    reference: Annotated[
        Path,
        typer.Option("--reference", help="Path to verified human reference transcript JSON."),
    ],
    video_id: Annotated[
        str | None,
        typer.Option("--video-id", help="Cataloged video_id with extracted ASR audio."),
    ] = None,
    audio_path: Annotated[
        Path | None,
        typer.Option("--audio-path", help="Direct audio path override."),
    ] = None,
    providers: Annotated[
        list[str] | None,
        typer.Option(
            "--provider",
            help="Repeatable ASR provider name (defaults to asr.comparison_providers).",
        ),
    ] = None,
    language: Annotated[
        str | None,
        typer.Option("--language", help="Optional language override."),
    ] = None,
    confirm_paid_api: Annotated[
        bool,
        typer.Option(
            "--confirm-paid-api",
            help="Explicitly authorize paid cloud ASR API requests.",
        ),
    ] = False,
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", help="Directory for evaluation artifacts."),
    ] = None,
    config_dir: Annotated[
        Path | None,
        typer.Option("--config-dir", help="Path to YAML configuration directory."),
    ] = None,
    project_root: Annotated[
        Path | None,
        typer.Option("--project-root", help="Project root directory."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output ASREvaluationReport as JSON."),
    ] = False,
) -> None:
    """Explicit opt-in ASR comparison against a verified human reference transcript."""
    settings = _load_or_exit(config_dir=config_dir, project_root=project_root)
    resolved_vid, resolved_audio = _resolve_audio_for_cli(
        settings, video_id=video_id, audio_path=audio_path
    )
    provider_names = providers if providers else list(settings.asr.comparison_providers)
    allow_paid = _require_paid_confirmation(provider_names, confirm_paid_api)
    adapters = [
        _build_transcriber(name, settings, allow_paid_api=allow_paid) for name in provider_names
    ]

    eval_dir = output_dir or settings.resolved_paths()["evaluations_dir"]
    evaluator = ASREvaluator(asr_config=settings.asr)
    try:
        report = evaluator.evaluate(
            audio_path=resolved_audio,
            reference_path=reference,
            providers=adapters,
            output_dir=eval_dir,
            video_id=resolved_vid,
            language=language,
            allow_paid_api=allow_paid,
        )
    except (ASRError, ReferenceTranscriptError, ValueError) as exc:
        typer.secho(f"Evaluation error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    if json_output:
        typer.echo(report.model_dump_json(indent=2))
    else:
        typer.echo(f"Evaluation complete: {report.eval_run_id} -> {eval_dir / report.eval_run_id}")
        for item in report.provider_results:
            wer_str = f"{item.wer.rate:.2%}" if item.wer.rate is not None else "n/a"
            cer_str = f"{item.cer.rate:.2%}" if item.cer.rate is not None else "n/a"
            typer.echo(f"  {item.asr_provider} ({item.asr_model}): WER={wer_str}, CER={cer_str}")


@app.command()
def observe(
    video_id: Annotated[str, typer.Argument(help="Cataloged video_id whose frames to analyse.")],
    frame_id: Annotated[
        str | None,
        typer.Option("--frame-id", help="Analyse a single specific frame_id only."),
    ] = None,
    all_frames: Annotated[
        bool,
        typer.Option("--all", help="Analyse all extracted frames for this video."),
    ] = False,
    provider: Annotated[
        str,
        typer.Option("--provider", help="Vision provider: ocr (default) | multimodal."),
    ] = "ocr",
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", help="Destination directory for observation JSON files."),
    ] = None,
    config_dir: Annotated[
        Path | None,
        typer.Option("--config-dir", help="Path to YAML configuration directory."),
    ] = None,
    project_root: Annotated[
        Path | None,
        typer.Option("--project-root", help="Project root directory."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output observations as JSON array."),
    ] = False,
) -> None:
    """Run OCR (or multimodal vision) on extracted frames and save ScreenObservations.

    Raw OCR output is preserved separately from the structured observation JSON.
    Observations are written to data/processed/<video_id>/observations/.
    Use --all to process every extracted frame, or --frame-id for a single frame.
    """
    settings = _load_or_exit(config_dir=config_dir, project_root=project_root)
    logger = get_logger("trader_replication.cli")

    if provider not in {"ocr", "multimodal"}:
        typer.secho(
            f"Unknown provider '{provider}'. Supported: ocr, multimodal.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=2)
    if provider == "multimodal":
        typer.secho(
            "Multimodal provider requires paid API credentials and is not yet implemented. "
            "Use --provider ocr.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)
    if not frame_id and not all_frames:
        typer.secho(
            "Provide either --frame-id FRAME_ID or --all to process frames.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=2)

    # Locate frames from the catalog manifest
    interim_dir = settings.resolved_paths()["interim_dir"] / video_id
    manifest_path = interim_dir / "manifest.json"
    if not manifest_path.exists():
        typer.secho(
            f"No media manifest found for '{video_id}'. Run 'process' first.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    try:
        manifest = MediaManifest.model_validate_json(
            manifest_path.read_text(encoding="utf-8")
        )
    except Exception as exc:
        typer.secho(f"Failed to read manifest: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    frames_to_process = manifest.frames
    if frame_id:
        frames_to_process = [f for f in manifest.frames if f.frame_id == frame_id]
        if not frames_to_process:
            typer.secho(
                f"Frame ID '{frame_id}' not found in manifest for video '{video_id}'.",
                fg=typer.colors.RED,
                err=True,
            )
            raise typer.Exit(code=1)

    obs_dir = output_dir or (
        settings.resolved_paths()["processed_dir"] / video_id / "observations"
    )
    obs_dir.mkdir(parents=True, exist_ok=True)

    adapter = RapidOCRAdapter()
    observations = []
    for frame in frames_to_process:
        if not frame.frame_path.exists():
            logger.warning(
                "observe_frame_missing",
                extra={"frame_id": frame.frame_id, "path": str(frame.frame_path)},
            )
            continue
        try:
            obs, ocr_result = adapter.analyze_frame_with_ocr_result(
                frame.frame_path,
                video_id=frame.video_id,
                timestamp_seconds=frame.timestamp_seconds,
                frame_id=frame.frame_id,
            )
        except VisionDependencyError as exc:
            typer.secho(
                f"OCR dependency error: {exc}\n"
                "Install vision extras: pip install 'trader-replication[vision]'",
                fg=typer.colors.RED,
                err=True,
            )
            raise typer.Exit(code=1) from exc
        except VisionError as exc:
            typer.secho(f"Vision error on {frame.frame_id}: {exc}", fg=typer.colors.RED, err=True)
            continue

        # Save raw OCR output separately from the structured observation
        raw_path = obs_dir / f"{ocr_result.ocr_result_id}_raw.json"
        raw_path.write_text(
            json.dumps(
                {
                    "ocr_result_id": ocr_result.ocr_result_id,
                    "frame_id": ocr_result.frame_id,
                    "video_id": ocr_result.video_id,
                    "timestamp_seconds": ocr_result.timestamp_seconds,
                    "raw_provider_output": ocr_result.raw_provider_output,
                    "provider": ocr_result.provider,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        obs_path = obs_dir / f"{obs.observation_id}.json"
        obs_path.write_text(obs.model_dump_json(indent=2), encoding="utf-8")
        observations.append(obs)
        logger.info(
            "observation_saved",
            extra={
                "observation_id": obs.observation_id,
                "frame_id": frame.frame_id,
                "timestamp_seconds": frame.timestamp_seconds,
            },
        )

    if json_output:
        typer.echo(json.dumps([o.model_dump(mode="json") for o in observations], indent=2))
    else:
        typer.echo(
            f"Processed {len(observations)} frame(s) for '{video_id}' -> {obs_dir}"
        )


@app.command("timeline")
def timeline_cmd(
    video_id: Annotated[str, typer.Argument(help="Cataloged video_id to build timeline for.")],
    output_path: Annotated[
        Path | None,
        typer.Option("--output", help="Optional destination JSON file for the timeline."),
    ] = None,
    config_dir: Annotated[
        Path | None,
        typer.Option("--config-dir", help="Path to YAML configuration directory."),
    ] = None,
    project_root: Annotated[
        Path | None,
        typer.Option("--project-root", help="Project root directory."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output VideoTimeline as JSON."),
    ] = False,
) -> None:
    """Build a time-ordered evidence timeline for a video from frames and observations.

    Associates video metadata, extracted frames, ScreenObservations, and transcript
    segments (when available) within the configured alignment tolerance.
    Trade events are never inferred automatically.
    """
    settings = _load_or_exit(config_dir=config_dir, project_root=project_root)
    logger = get_logger("trader_replication.cli")

    interim_dir = settings.resolved_paths()["interim_dir"] / video_id
    manifest_path = interim_dir / "manifest.json"
    if not manifest_path.exists():
        typer.secho(
            f"No media manifest found for '{video_id}'. Run 'process' first.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    try:
        manifest = MediaManifest.model_validate_json(
            manifest_path.read_text(encoding="utf-8")
        )
    except Exception as exc:
        typer.secho(f"Failed to read manifest: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    catalog_video = _open_catalog(settings).get_video(video_id)
    tolerance = settings.extraction.alignment.tolerance_seconds
    svc = TimelineService(
        video_id=video_id,
        tolerance_seconds=tolerance,
        video=catalog_video,
    )

    for frame in manifest.frames:
        svc.add_frame(
            frame_id=frame.frame_id,
            timestamp_seconds=frame.timestamp_seconds,
            frame_path=frame.frame_path,
        )

    processed_vid_dir = settings.resolved_paths()["processed_dir"] / video_id
    obs_dir = processed_vid_dir / "observations"
    if obs_dir.exists():
        for obs_file in sorted(obs_dir.glob("obs_*.json")):
            try:
                obs = ScreenObservation.model_validate_json(
                    obs_file.read_text(encoding="utf-8")
                )
                svc.add_observation(obs)
            except Exception as exc:
                logger.warning(
                    "timeline_observation_load_error",
                    extra={"file": str(obs_file), "error": str(exc)},
                )

    transcripts_dir = processed_vid_dir / "transcripts"
    if transcripts_dir.exists():
        for tr_file in sorted(transcripts_dir.glob("*/transcript_raw.json")):
            try:
                asr_res = ASRResult.model_validate_json(tr_file.read_text(encoding="utf-8"))
                svc.add_transcript_result(asr_res)
            except Exception as exc:
                logger.warning(
                    "timeline_transcript_load_error",
                    extra={"file": str(tr_file), "error": str(exc)},
                )

    svc.align_observations_to_frames()
    timeline = svc.build_timeline()
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(timeline.model_dump_json(indent=2), encoding="utf-8")

    logger.info(
        "timeline_built",
        extra={
            "video_id": video_id,
            "record_count": len(timeline.records),
            "frames": timeline.frame_count,
            "observations": timeline.observation_count,
            "transcript_segments": timeline.transcript_segment_count,
        },
    )

    if json_output:
        typer.echo(timeline.model_dump_json(indent=2))
    else:
        typer.echo(
            f"Timeline for '{video_id}': {len(timeline.records)} record(s) "
            f"(frames={timeline.frame_count}, observations={timeline.observation_count}, "
            f"transcripts={timeline.transcript_segment_count})"
        )
        for rec in timeline.records:
            typer.echo(
                f"  {rec.timestamp_seconds:8.3f}s  [{rec.record_type:<18}]  "
                f"{rec.alignment_confidence:<16}  {rec.source_id}"
            )


@app.command("extract-events")
def extract_events_cmd(
    video_id: Annotated[str, typer.Argument(help="Cataloged video_id to extract events from.")],
    provider: Annotated[
        str,
        typer.Option("--provider", help="Extractor provider: deterministic | llm"),
    ] = "deterministic",
    confirm_paid_api: Annotated[
        bool,
        typer.Option("--confirm-paid-api", help="Explicitly authorize paid LLM API calls."),
    ] = False,
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", help="Destination folder for event artifacts."),
    ] = None,
    config_dir: Annotated[
        Path | None,
        typer.Option("--config-dir", help="Path to YAML configuration directory."),
    ] = None,
    project_root: Annotated[
        Path | None,
        typer.Option("--project-root", help="Project root directory."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output EventExtractionRun as JSON."),
    ] = False,
) -> None:
    """Extract candidate trade events from synchronized transcripts and observations."""
    settings = _load_or_exit(config_dir=config_dir, project_root=project_root)
    logger = get_logger("trader_replication.cli")

    if provider not in {"deterministic", "llm"}:
        typer.secho(
            f"Unknown event extractor '{provider}'. Supported: deterministic, llm.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=2)

    allow_paid = False
    if provider == "llm":
        if confirm_paid_api:
            allow_paid = True
        elif not sys.stdin.isatty():
            typer.secho(
                "Paid LLM event extraction requires --confirm-paid-api.",
                fg=typer.colors.RED,
                err=True,
            )
            raise typer.Exit(code=1)
        else:
            allow_paid = typer.confirm(
                "This will send evidence to a paid LLM API. Proceed?", default=False
            )
            if not allow_paid:
                typer.secho("Aborted: paid LLM request not confirmed.", err=True)
                raise typer.Exit(code=1)

    processed_vid_dir = settings.resolved_paths()["processed_dir"] / video_id
    observations: list[ScreenObservation] = []
    obs_dir = processed_vid_dir / "observations"
    if obs_dir.exists():
        for obs_file in sorted(obs_dir.glob("obs_*.json")):
            observations.append(
                ScreenObservation.model_validate_json(obs_file.read_text(encoding="utf-8"))
            )

    segments: list[TranscriptSegment] = []
    transcripts_dir = processed_vid_dir / "transcripts"
    if transcripts_dir.exists():
        for tr_file in sorted(transcripts_dir.glob("*/transcript_raw.json")):
            asr_res = ASRResult.model_validate_json(tr_file.read_text(encoding="utf-8"))
            segments.extend(asr_res.segments)

    if not segments and not observations:
        typer.secho(
            f"No transcript segments or screen observations found for '{video_id}'.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    tolerance = settings.extraction.alignment.tolerance_seconds
    extractor = (
        DeterministicEventExtractor(tolerance_seconds=tolerance)
        if provider == "deterministic"
        else LLMEventExtractor(allow_paid_api=allow_paid)
    )

    try:
        run = extractor.extract_events(
            video_id=video_id,
            segments=segments,
            observations=observations,
        )
    except EventExtractionError as exc:
        typer.secho(f"Event extraction error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    events_dir = output_dir or (processed_vid_dir / "events")
    candidates_path, _raw_path = EventReviewService.save_candidates(run, events_dir)
    logger.info(
        "candidate_events_extracted",
        extra={
            "video_id": video_id,
            "provider": provider,
            "candidate_count": len(run.candidate_events),
            "candidates_path": str(candidates_path),
        },
    )

    if json_output:
        typer.echo(run.model_dump_json(indent=2))
    else:
        typer.echo(
            f"Extracted {len(run.candidate_events)} candidate event(s) -> {candidates_path}"
        )


@app.command("review-event")
def review_event_cmd(
    video_id: Annotated[str, typer.Argument(help="Cataloged video_id.")],
    event_id: Annotated[str, typer.Argument(help="Candidate event_id to review.")],
    decision: Annotated[
        ReviewDecisionType,
        typer.Option("--decision", help="accepted|corrected|rejected|uncertain"),
    ],
    reviewer: Annotated[str, typer.Option("--reviewer", help="Human reviewer identifier.")],
    corrections_json: Annotated[
        str | None,
        typer.Option("--corrections-json", help="Optional JSON object of corrected fields."),
    ] = None,
    rationale: Annotated[
        str,
        typer.Option("--rationale", help="Short explanation for the review decision."),
    ] = "",
    config_dir: Annotated[
        Path | None,
        typer.Option("--config-dir", help="Path to YAML configuration directory."),
    ] = None,
    project_root: Annotated[
        Path | None,
        typer.Option("--project-root", help="Project root directory."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output ReviewedEventRecord as JSON."),
    ] = False,
) -> None:
    """Apply a human review decision and save separately from candidate_events.json."""
    settings = _load_or_exit(config_dir=config_dir, project_root=project_root)
    events_dir = settings.resolved_paths()["processed_dir"] / video_id / "events"
    candidates_path = events_dir / "candidate_events.json"
    reviewed_path = events_dir / "reviewed_events.json"

    try:
        run = EventReviewService.load_candidates(candidates_path)
    except EventReviewError as exc:
        typer.secho(f"Review error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    candidate = next((e for e in run.candidate_events if e.event_id == event_id), None)
    if candidate is None:
        typer.secho(
            f"Candidate event '{event_id}' not found in {candidates_path}.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    parsed_corrections: dict[str, object] | None = None
    if corrections_json is not None:
        try:
            loaded = json.loads(corrections_json)
        except json.JSONDecodeError as exc:
            typer.secho(f"Invalid --corrections-json: {exc}", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=2) from exc
        if not isinstance(loaded, dict):
            typer.secho("--corrections-json must be a JSON object.", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=2)
        parsed_corrections = loaded

    try:
        record = EventReviewService.apply_review_decision(
            candidate,
            decision=decision,
            reviewer=reviewer,
            corrections=parsed_corrections,
            rationale=rationale,
        )
    except EventReviewError as exc:
        typer.secho(f"Review validation error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    bundle = (
        EventReviewService.load_reviewed_events(reviewed_path)
        if reviewed_path.exists()
        else ReviewedEventsBundle(
            video_id=video_id,
            source_candidates_path=str(candidates_path),
        )
    )
    updated_bundle = EventReviewService.upsert_reviewed_record(bundle, record)
    EventReviewService.save_reviewed_events(updated_bundle, reviewed_path)

    if json_output:
        typer.echo(record.model_dump_json(indent=2))
    else:
        typer.echo(
            f"Saved {decision} review for {event_id} by {reviewer} -> {reviewed_path}"
        )


@app.command("events")
def list_events_cmd(
    video_id: Annotated[str, typer.Argument(help="Cataloged video_id.")],
    reviewed_only: Annotated[
        bool,
        typer.Option("--reviewed-only", help="List human-reviewed events instead of candidates."),
    ] = False,
    config_dir: Annotated[
        Path | None,
        typer.Option("--config-dir", help="Path to YAML configuration directory."),
    ] = None,
    project_root: Annotated[
        Path | None,
        typer.Option("--project-root", help="Project root directory."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output events as JSON."),
    ] = False,
) -> None:
    """List candidate or human-reviewed trade events for a video."""
    settings = _load_or_exit(config_dir=config_dir, project_root=project_root)
    events_dir = settings.resolved_paths()["processed_dir"] / video_id / "events"

    try:
        if reviewed_only:
            bundle = EventReviewService.load_reviewed_events(events_dir / "reviewed_events.json")
            events = [rec.event for rec in bundle.reviewed_events]
        else:
            run = EventReviewService.load_candidates(events_dir / "candidate_events.json")
            events = run.candidate_events
    except EventReviewError as exc:
        typer.secho(f"Events error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    if json_output:
        typer.echo(json.dumps([e.model_dump(mode="json") for e in events], indent=2))
    elif not events:
        typer.echo(f"No events found for '{video_id}'.")
    else:
        for e in events:
            typer.echo(
                f"{e.timestamp_seconds:8.3f}s | {e.event_id} | {e.event_type:<20} | "
                f"{e.side:<7} | {e.asset:<10} | status={e.review_status}"
            )


@app.command("extract-rules")
def extract_rules_cmd(
    video_id: Annotated[str, typer.Argument(help="Cataloged video_id.")],
    provider: Annotated[
        str,
        typer.Option("--provider", help="Rule extractor: deterministic | llm"),
    ] = "deterministic",
    confirm_paid_api: Annotated[
        bool,
        typer.Option("--confirm-paid-api", help="Authorize paid LLM API calls."),
    ] = False,
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", help="Destination folder for rule artifacts."),
    ] = None,
    config_dir: Annotated[
        Path | None,
        typer.Option("--config-dir", help="Path to YAML configuration directory."),
    ] = None,
    project_root: Annotated[
        Path | None,
        typer.Option("--project-root", help="Project root directory."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output RuleExtractionRun as JSON."),
    ] = False,
) -> None:
    """Extract candidate strategy rules from reviewed events and transcript segments."""
    settings = _load_or_exit(config_dir=config_dir, project_root=project_root)
    logger = get_logger("trader_replication.cli")

    if provider not in {"deterministic", "llm"}:
        typer.secho(
            f"Unknown rule extractor '{provider}'. Supported: deterministic, llm.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=2)

    allow_paid = False
    if provider == "llm":
        if confirm_paid_api:
            allow_paid = True
        elif not sys.stdin.isatty():
            typer.secho(
                "Paid LLM rule extraction requires --confirm-paid-api.",
                fg=typer.colors.RED,
                err=True,
            )
            raise typer.Exit(code=1)
        else:
            allow_paid = typer.confirm(
                "This will send evidence to a paid LLM API. Proceed?", default=False
            )
            if not allow_paid:
                typer.secho("Aborted: paid LLM request not confirmed.", err=True)
                raise typer.Exit(code=1)

    processed_vid_dir = settings.resolved_paths()["processed_dir"] / video_id

    # Load reviewed events
    reviewed_events_path = processed_vid_dir / "events" / "reviewed_events.json"
    reviewed_events_list: list[TradeEvent] = []
    if reviewed_events_path.exists():
        bundle = EventReviewService.load_reviewed_events(reviewed_events_path)
        reviewed_events_list = EventReviewService.export_verified_events(bundle)

    # Load transcript segments
    segments: list[TranscriptSegment] = []
    transcripts_dir = processed_vid_dir / "transcripts"
    if transcripts_dir.exists():
        for tr_file in sorted(transcripts_dir.glob("*/transcript_raw.json")):
            asr_res = ASRResult.model_validate_json(tr_file.read_text(encoding="utf-8"))
            segments.extend(asr_res.segments)

    # Load observations
    observations: list[ScreenObservation] = []
    obs_dir = processed_vid_dir / "observations"
    if obs_dir.exists():
        for obs_file in sorted(obs_dir.glob("obs_*.json")):
            observations.append(
                ScreenObservation.model_validate_json(obs_file.read_text(encoding="utf-8"))
            )

    # Load existing knowledge base if present
    rules_dir = output_dir or (processed_vid_dir / "rules")
    kb_path = rules_dir / "knowledge_base.json"
    existing_kb = None
    if kb_path.exists():
        existing_kb = RuleReviewService.load_knowledge_base(kb_path)

    tolerance = settings.extraction.alignment.tolerance_seconds
    extractor = (
        DeterministicRuleExtractor(tolerance_seconds=tolerance)
        if provider == "deterministic"
        else LLMRuleExtractor(allow_paid_api=allow_paid)
    )

    try:
        run = extractor.extract_rules(
            video_id=video_id,
            reviewed_events=reviewed_events_list,
            segments=segments,
            observations=observations,
            existing_kb=existing_kb,
        )
    except RuleExtractionError as exc:
        typer.secho(f"Rule extraction error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    candidates_path, _raw_path = RuleReviewService.save_candidates(run, rules_dir)
    logger.info(
        "candidate_rules_extracted",
        extra={
            "video_id": video_id,
            "provider": provider,
            "candidate_count": len(run.candidate_rules),
            "candidates_path": str(candidates_path),
        },
    )

    if json_output:
        typer.echo(run.model_dump_json(indent=2))
    else:
        typer.echo(
            f"Extracted {len(run.candidate_rules)} candidate rule(s) -> {candidates_path}"
        )


@app.command("review-rule")
def review_rule_cmd(
    video_id: Annotated[str, typer.Argument(help="Cataloged video_id.")],
    rule_id: Annotated[str, typer.Argument(help="Candidate rule_id to review.")],
    decision: Annotated[
        RuleReviewStatus,
        typer.Option("--decision", help="approved|corrected|rejected|superseded"),
    ],
    reviewer: Annotated[str, typer.Option("--reviewer", help="Human reviewer identifier.")],
    corrections_json: Annotated[
        str | None,
        typer.Option("--corrections-json", help="Optional JSON object of corrected fields."),
    ] = None,
    rationale: Annotated[
        str,
        typer.Option("--rationale", help="Short explanation for the review decision."),
    ] = "",
    config_dir: Annotated[
        Path | None,
        typer.Option("--config-dir", help="Path to YAML configuration directory."),
    ] = None,
    project_root: Annotated[
        Path | None,
        typer.Option("--project-root", help="Project root directory."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output ReviewedRuleRecord as JSON."),
    ] = False,
) -> None:
    """Apply a human review decision to a candidate strategy rule."""
    settings = _load_or_exit(config_dir=config_dir, project_root=project_root)
    rules_dir = settings.resolved_paths()["processed_dir"] / video_id / "rules"
    candidates_path = rules_dir / "candidate_rules.json"
    kb_path = rules_dir / "knowledge_base.json"

    try:
        run = RuleReviewService.load_candidates(candidates_path)
    except RuleReviewError as exc:
        typer.secho(f"Review error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    candidate = next((r for r in run.candidate_rules if r.rule_id == rule_id), None)
    if candidate is None:
        typer.secho(
            f"Candidate rule '{rule_id}' not found in {candidates_path}.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    parsed_corrections: dict[str, object] | None = None
    if corrections_json is not None:
        try:
            loaded = json.loads(corrections_json)
        except json.JSONDecodeError as exc:
            typer.secho(f"Invalid --corrections-json: {exc}", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=2) from exc
        if not isinstance(loaded, dict):
            typer.secho(
                "--corrections-json must be a JSON object.", fg=typer.colors.RED, err=True
            )
            raise typer.Exit(code=2)
        parsed_corrections = loaded

    processed_vid_dir = settings.resolved_paths()["processed_dir"] / video_id
    valid_evidence_ids: set[str] = set()
    obs_dir = processed_vid_dir / "observations"
    if obs_dir.exists():
        for obs_file in obs_dir.glob("obs_*.json"):
            obs_obj = ScreenObservation.model_validate_json(
                obs_file.read_text(encoding="utf-8")
            )
            valid_evidence_ids.add(obs_obj.observation_id)
    tr_dir = processed_vid_dir / "transcripts"
    if tr_dir.exists():
        for tr_file in tr_dir.glob("*/transcript_raw.json"):
            asr_obj = ASRResult.model_validate_json(
                tr_file.read_text(encoding="utf-8")
            )
            valid_evidence_ids.update(s.segment_id for s in asr_obj.segments)
    rev_ev_path = processed_vid_dir / "events" / "reviewed_events.json"
    if rev_ev_path.exists():
        rev_bundle = EventReviewService.load_reviewed_events(rev_ev_path)
        for rec in rev_bundle.reviewed_events:
            valid_evidence_ids.add(rec.event.event_id)
            valid_evidence_ids.update(rec.event.evidence_ids)

    try:
        record = RuleReviewService.apply_review_decision(
            candidate,
            video_id=video_id,
            decision=decision,
            reviewer=reviewer,
            corrections=parsed_corrections,
            rationale=rationale,
            valid_evidence_ids=valid_evidence_ids,
        )
    except RuleReviewError as exc:
        typer.secho(f"Review validation error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    # Version tracking
    version = RuleReviewService.create_version(
        record.rule, change_description=f"Reviewed: {decision} by {reviewer}",
    )

    kb = (
        RuleReviewService.load_knowledge_base(kb_path)
        if kb_path.exists()
        else RuleKnowledgeBase(video_id=video_id)
    )
    kb = RuleReviewService.add_version_to_kb(kb, version)
    kb = RuleReviewService.upsert_reviewed_record(kb, record)
    RuleReviewService.save_knowledge_base(kb, kb_path)

    if json_output:
        typer.echo(record.model_dump_json(indent=2))
    else:
        typer.echo(f"Saved {decision} review for {rule_id} by {reviewer} -> {kb_path}")


@app.command("rules")
def list_rules_cmd(
    video_id: Annotated[str, typer.Argument(help="Cataloged video_id.")],
    approved_only: Annotated[
        bool,
        typer.Option("--approved-only", help="Show only approved/corrected rules."),
    ] = False,
    config_dir: Annotated[
        Path | None,
        typer.Option("--config-dir", help="Path to YAML configuration directory."),
    ] = None,
    project_root: Annotated[
        Path | None,
        typer.Option("--project-root", help="Project root directory."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output rules as JSON."),
    ] = False,
) -> None:
    """List candidate or approved strategy rules for a video."""
    settings = _load_or_exit(config_dir=config_dir, project_root=project_root)
    rules_dir = settings.resolved_paths()["processed_dir"] / video_id / "rules"

    try:
        if approved_only:
            kb = RuleReviewService.load_knowledge_base(rules_dir / "knowledge_base.json")
            rules_list = [
                r for r in kb.rules if r.review_status in {"approved", "corrected"}
            ]
        else:
            run = RuleReviewService.load_candidates(rules_dir / "candidate_rules.json")
            rules_list = run.candidate_rules
    except RuleReviewError as exc:
        typer.secho(f"Rules error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    if json_output:
        typer.echo(
            json.dumps([r.model_dump(mode="json") for r in rules_list], indent=2)
        )
    elif not rules_list:
        typer.echo(f"No rules found for '{video_id}'.")
    else:
        for r in rules_list:
            text_preview = r.rule_text[:60] + "..." if len(r.rule_text) > 60 else r.rule_text
            typer.echo(
                f"{r.rule_id:<25} | {r.category:<18} | {r.source_kind:<22} | "
                f"status={r.review_status:<12} | {text_preview}"
            )


@app.command("export-rules")
def export_rules_cmd(
    video_id: Annotated[str, typer.Argument(help="Cataloged video_id.")],
    fmt: Annotated[
        str,
        typer.Option("--format", help="Export format: json | yaml"),
    ] = "json",
    output: Annotated[
        Path | None,
        typer.Option("--output", help="Destination file path."),
    ] = None,
    config_dir: Annotated[
        Path | None,
        typer.Option("--config-dir", help="Path to YAML configuration directory."),
    ] = None,
    project_root: Annotated[
        Path | None,
        typer.Option("--project-root", help="Project root directory."),
    ] = None,
) -> None:
    """Export only human-approved strategy rules to JSON or YAML."""
    settings = _load_or_exit(config_dir=config_dir, project_root=project_root)
    rules_dir = settings.resolved_paths()["processed_dir"] / video_id / "rules"
    kb_path = rules_dir / "knowledge_base.json"

    try:
        kb = RuleReviewService.load_knowledge_base(kb_path)
    except RuleReviewError as exc:
        typer.secho(f"Export error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    if fmt not in {"json", "yaml"}:
        typer.secho(
            f"Unsupported format '{fmt}'. Supported: json, yaml.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=2)

    dest = output or (rules_dir / f"approved_rules.{fmt}")
    content = RuleReviewService.export_approved_rules(kb, fmt=fmt, output_path=dest)
    approved_count = content.count('"rule_id"') if fmt == "json" else content.count("rule_id:")
    typer.echo(f"Exported {approved_count} approved rule(s) -> {dest}")


@app.command("validate-market-data")
def validate_market_data_cmd(
    file_path: Annotated[Path, typer.Argument(help="Path to OHLCV CSV or JSON file.")],
    asset: Annotated[str, typer.Option("--asset", help="Trading symbol/asset (e.g. BTCUSDT).")],
    timeframe: Annotated[str, typer.Option("--timeframe", help="Candle timeframe (e.g. 15m, 1h).")],
    exchange: Annotated[str, typer.Option("--exchange", help="Exchange name.")] = "unknown",
    config_dir: Annotated[
        Path | None,
        typer.Option("--config-dir", help="Path to YAML configuration directory."),
    ] = None,
    project_root: Annotated[
        Path | None,
        typer.Option("--project-root", help="Project root directory."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output validated MarketDataSeries summary as JSON."),
    ] = False,
) -> None:
    """Validate an OHLCV market data CSV/JSON file without modifying source data."""
    _load_or_exit(config_dir=config_dir, project_root=project_root)
    try:
        series = MarketDataValidator.load_file(
            file_path,
            asset=asset,
            timeframe=timeframe,
            exchange=exchange,
        )
    except MarketDataValidationError as exc:
        typer.secho(f"Market data validation error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    if json_output:
        typer.echo(series.model_dump_json(indent=2))
    else:
        typer.echo(
            f"Validated {len(series.candles)} candle(s) for {series.asset} "
            f"({series.timeframe}, exchange={series.exchange})"
        )


@app.command("run-strategy")
def run_strategy_cmd(
    video_id: Annotated[str, typer.Argument(help="Cataloged video_id with approved rules.")],
    market_data_path: Annotated[
        Path,
        typer.Option("--market-data", help="Path to validated OHLCV CSV or JSON file."),
    ],
    asset: Annotated[str, typer.Option("--asset", help="Trading symbol/asset.")],
    timeframe: Annotated[str, typer.Option("--timeframe", help="Candle timeframe.")],
    exchange: Annotated[str, typer.Option("--exchange", help="Exchange name.")] = "unknown",
    signal_timing: Annotated[
        SignalTiming,
        typer.Option("--signal-timing", help="candle_close | candle_open"),
    ] = "candle_close",
    params_json: Annotated[
        str | None,
        typer.Option("--params-json", help="Optional JSON object of strategy parameters."),
    ] = None,
    output_path: Annotated[
        Path | None,
        typer.Option("--output", help="Destination JSON file for StrategyRunResult."),
    ] = None,
    config_dir: Annotated[
        Path | None,
        typer.Option("--config-dir", help="Path to YAML configuration directory."),
    ] = None,
    project_root: Annotated[
        Path | None,
        typer.Option("--project-root", help="Project root directory."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output StrategyRunResult as JSON."),
    ] = False,
) -> None:
    """Evaluate approved strategy rules over validated OHLCV data (no backtesting/execution)."""
    settings = _load_or_exit(config_dir=config_dir, project_root=project_root)
    logger = get_logger("trader_replication.cli")

    kb_path = (
        settings.resolved_paths()["processed_dir"] / video_id / "rules" / "knowledge_base.json"
    )
    try:
        kb = RuleReviewService.load_knowledge_base(kb_path)
    except RuleReviewError as exc:
        typer.secho(f"Knowledge base error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    approved_rules = DeterministicStrategyEngine.load_approved_rules(kb)
    if not approved_rules:
        typer.secho(
            f"No approved or corrected rules found in {kb_path}.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    parsed_params: dict[str, object] = {}
    if params_json is not None:
        try:
            loaded_params = json.loads(params_json)
        except json.JSONDecodeError as exc:
            typer.secho(f"Invalid --params-json: {exc}", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=2) from exc
        if not isinstance(loaded_params, dict):
            typer.secho("--params-json must be a JSON object.", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=2)
        parsed_params = loaded_params

    try:
        series = MarketDataValidator.load_file(
            market_data_path,
            asset=asset,
            timeframe=timeframe,
            exchange=exchange,
        )
        cfg = StrategyConfig(
            strategy_id=f"strat_{video_id}",
            asset=asset,
            timeframe=timeframe,
            exchange=exchange,
            signal_timing=signal_timing,
            live_trading_enabled=settings.backtest.live_trading_enabled,
            require_approved_only=settings.backtest.require_approved_strategy_only,
            prevent_lookahead=settings.backtest.prevent_lookahead,
            parameters=parsed_params,
        )
        result = DeterministicStrategyEngine().evaluate(
            rules=approved_rules,
            market_data=series,
            config=cfg,
        )
    except (MarketDataValidationError, StrategyEngineError, ValueError) as exc:
        typer.secho(f"Strategy engine error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    dest = output_path or (
        settings.resolved_paths()["processed_dir"] / video_id / "strategy" / "signals.json"
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(result.model_dump_json(indent=2), encoding="utf-8")

    logger.info(
        "strategy_engine_completed",
        extra={
            "video_id": video_id,
            "run_id": result.run_id,
            "signals": len(result.signals),
            "unsupported_rules": len(result.unsupported_rules),
        },
    )

    if json_output:
        typer.echo(result.model_dump_json(indent=2))
    else:
        action_counts: dict[str, int] = {}
        for sig in result.signals:
            action_counts[sig.action] = action_counts.get(sig.action, 0) + 1
        typer.echo(
            f"Strategy run {result.run_id}: {len(result.signals)} candle(s) evaluated -> {dest}"
        )
        typer.echo(f"  Actions: {action_counts}")
        if result.unsupported_rules:
            typer.echo(
                f"  Unsupported rules ({len(result.unsupported_rules)}): "
                f"{[r.rule_id for r in result.unsupported_rules]}"
            )
        if result.unresolved_parameters:
            typer.echo(f"  Unresolved parameters: {result.unresolved_parameters}")


@app.command("backtest")
def backtest_cmd(
    video_id: Annotated[str, typer.Argument(help="Cataloged video_id with approved rules.")],
    market_data_path: Annotated[
        Path,
        typer.Option("--market-data", help="Path to validated OHLCV CSV or JSON file."),
    ],
    asset: Annotated[str, typer.Option("--asset", help="Trading symbol/asset.")],
    timeframe: Annotated[str, typer.Option("--timeframe", help="Candle timeframe.")],
    exchange: Annotated[str, typer.Option("--exchange", help="Exchange name.")] = "unknown",
    market_type: Annotated[
        MarketType,
        typer.Option("--market-type", help="unknown | spot | perpetual_futures"),
    ] = "unknown",
    initial_capital: Annotated[
        float,
        typer.Option("--initial-capital", help="Starting capital."),
    ] = 10000.0,
    fee_bps: Annotated[
        float,
        typer.Option("--fee-bps", help="Trading fee in basis points per side."),
    ] = 10.0,
    slippage_bps: Annotated[
        float,
        typer.Option("--slippage-bps", help="Slippage in basis points per side."),
    ] = 5.0,
    spread_bps: Annotated[
        float,
        typer.Option("--spread-bps", help="Bid-ask spread in basis points."),
    ] = 0.0,
    params_json: Annotated[
        str | None,
        typer.Option("--params-json", help="Optional JSON object of strategy parameters."),
    ] = None,
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", help="Destination directory for backtest artifacts."),
    ] = None,
    config_dir: Annotated[
        Path | None,
        typer.Option("--config-dir", help="Path to YAML configuration directory."),
    ] = None,
    project_root: Annotated[
        Path | None,
        typer.Option("--project-root", help="Project root directory."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output BacktestReport as JSON."),
    ] = False,
) -> None:
    """Run a reproducible, zero-look-ahead backtest on approved strategy rules."""
    settings = _load_or_exit(config_dir=config_dir, project_root=project_root)
    logger = get_logger("trader_replication.cli")

    kb_path = (
        settings.resolved_paths()["processed_dir"] / video_id / "rules" / "knowledge_base.json"
    )
    try:
        kb = RuleReviewService.load_knowledge_base(kb_path)
    except RuleReviewError as exc:
        typer.secho(f"Knowledge base error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    approved_rules = DeterministicStrategyEngine.load_approved_rules(kb)
    if not approved_rules:
        typer.secho(
            f"No approved or corrected rules found in {kb_path}.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    parsed_params: dict[str, object] = {}
    if params_json is not None:
        try:
            loaded_params = json.loads(params_json)
        except json.JSONDecodeError as exc:
            typer.secho(f"Invalid --params-json: {exc}", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=2) from exc
        if not isinstance(loaded_params, dict):
            typer.secho("--params-json must be a JSON object.", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=2)
        parsed_params = loaded_params

    try:
        series = MarketDataValidator.load_file(
            market_data_path,
            asset=asset,
            timeframe=timeframe,
            exchange=exchange,
        )
        strat_cfg = StrategyConfig(
            strategy_id=f"strat_{video_id}",
            asset=asset,
            timeframe=timeframe,
            exchange=exchange,
            live_trading_enabled=settings.backtest.live_trading_enabled,
            require_approved_only=settings.backtest.require_approved_strategy_only,
            prevent_lookahead=settings.backtest.prevent_lookahead,
            parameters=parsed_params,
        )
        strat_res = DeterministicStrategyEngine().evaluate(
            rules=approved_rules,
            market_data=series,
            config=strat_cfg,
        )
        bt_cfg = BacktestRunConfig(
            backtest_id=f"bt_{video_id}",
            initial_capital=initial_capital,
            market_type=market_type,
            exchange=exchange,
            costs=CostModelConfig(
                fee_bps=fee_bps,
                slippage_bps=slippage_bps,
                spread_bps=spread_bps,
            ),
            sizing=PositionSizingConfig(),
            splits=settings.backtest.splits,
            live_trading_enabled=settings.backtest.live_trading_enabled,
            require_approved_strategy_only=settings.backtest.require_approved_strategy_only,
            prevent_lookahead=settings.backtest.prevent_lookahead,
        )
        report = BacktestEngine().run(
            strategy_result=strat_res,
            market_data=series,
            config=bt_cfg,
        )
    except (MarketDataValidationError, StrategyEngineError, BacktestError, ValueError) as exc:
        typer.secho(f"Backtest error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    dest_dir = output_dir or (
        settings.resolved_paths()["reports_dir"] / video_id / report.run_id
    )
    saved = BacktestEngine.save_report(report, dest_dir)
    logger.info(
        "backtest_completed",
        extra={
            "video_id": video_id,
            "run_id": report.run_id,
            "num_trades": report.metrics.num_trades,
            "net_return_pct": report.metrics.net_return_pct,
        },
    )

    if json_output:
        typer.echo(report.model_dump_json(indent=2))
    else:
        typer.echo(f"Backtest {report.run_id} complete -> {saved['backtest_report']}")
        typer.echo(
            f"  Trades={report.metrics.num_trades} | "
            f"Net Return={report.metrics.net_return_pct:.2f}% | "
            f"Max DD={report.metrics.max_drawdown_pct:.2f}%"
        )
        for w in report.warnings:
            typer.echo(f"  [WARNING] {w}")


@app.command("match-trades")
def match_trades_cmd(
    video_id: Annotated[
        str, typer.Argument(help="Cataloged video_id."),
    ],
    signals_path: Annotated[
        Path,
        typer.Option(
            "--signals",
            help="Path to StrategyRunResult JSON.",
        ),
    ],
    timestamp_tol: Annotated[
        float,
        typer.Option(
            "--timestamp-tol",
            help="Timestamp tolerance in seconds.",
        ),
    ] = 300.0,
    price_tol: Annotated[
        float,
        typer.Option(
            "--price-tol",
            help="Price tolerance in percent.",
        ),
    ] = 1.0,
    video_start_ts: Annotated[
        str | None,
        typer.Option(
            "--video-start-ts",
            help="ISO-8601 UTC market timestamp corresponding to video t=0.0s.",
        ),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            help="Destination JSON for MatchingReport.",
        ),
    ] = None,
    config_dir: Annotated[
        Path | None,
        typer.Option(
            "--config-dir",
            help="Path to YAML configuration directory.",
        ),
    ] = None,
    project_root: Annotated[
        Path | None,
        typer.Option(
            "--project-root",
            help="Project root directory.",
        ),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option(
            "--json", help="Output MatchingReport as JSON.",
        ),
    ] = False,
) -> None:
    """Match verified video trade events against strategy signals."""
    settings = _load_or_exit(
        config_dir=config_dir, project_root=project_root,
    )
    logger = get_logger("trader_replication.cli")
    reviewed_path = (
        settings.resolved_paths()["processed_dir"]
        / video_id / "events" / "reviewed_events.json"
    )
    if not reviewed_path.exists():
        typer.secho(
            f"No reviewed events at {reviewed_path}.",
            fg=typer.colors.RED, err=True,
        )
        raise typer.Exit(code=1)
    bundle = EventReviewService.load_reviewed_events(
        reviewed_path,
    )
    ref_events = EventReviewService.export_verified_events(
        bundle,
    )

    if not signals_path.exists():
        typer.secho(
            f"Signals file not found: {signals_path}",
            fg=typer.colors.RED, err=True,
        )
        raise typer.Exit(code=1)
    from trader_replication.schemas.strategy import (
        StrategyRunResult,
    )
    strat_result = StrategyRunResult.model_validate_json(
        signals_path.read_text(encoding="utf-8"),
    )

    from datetime import datetime

    parsed_anchor: datetime | None = None
    if video_start_ts is not None:
        try:
            parsed_anchor = datetime.fromisoformat(video_start_ts.replace("Z", "+00:00"))
        except ValueError as exc:
            typer.secho(f"Invalid --video-start-ts: {exc}", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=2) from exc

    mcfg = MatchingConfig(
        matching_id=f"match_{video_id}",
        strategy_version=strat_result.strategy_version,
        video_start_market_timestamp=parsed_anchor,
        target_asset=strat_result.asset,
        tolerances=MatchingTolerances(
            timestamp_tolerance_seconds=timestamp_tol,
            price_tolerance_pct=price_tol,
        ),
    )
    svc = TradeMatchingService()
    report = svc.match(
        reference_events=ref_events,
        strategy_signals=strat_result.signals,
        config=mcfg,
    )
    dest = output or (
        settings.resolved_paths()["reports_dir"]
        / video_id / "matching_report.json"
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        report.model_dump_json(indent=2), encoding="utf-8",
    )
    logger.info(
        "trade_matching_completed",
        extra={
            "video_id": video_id,
            "matched": report.matched_count,
            "missed": report.missed_count,
            "extra": report.extra_count,
        },
    )
    if json_output:
        typer.echo(report.model_dump_json(indent=2))
    else:
        typer.echo(
            f"Matching report -> {dest}\n"
            f"  Matched={report.matched_count} | "
            f"Missed={report.missed_count} | "
            f"Extra={report.extra_count} | "
            f"Unmatchable={report.unmatchable_count}"
        )


@app.command("paper-trade")
def paper_trade_cmd(
    video_id: Annotated[
        str, typer.Argument(help="Cataloged video_id."),
    ],
    market_data_path: Annotated[
        Path,
        typer.Option(
            "--market-data",
            help="Path to validated OHLCV CSV or JSON.",
        ),
    ],
    asset: Annotated[
        str, typer.Option("--asset", help="Trading symbol."),
    ],
    timeframe: Annotated[
        str, typer.Option("--timeframe", help="Candle timeframe."),
    ],
    exchange: Annotated[
        str,
        typer.Option("--exchange", help="Exchange name."),
    ] = "unknown",
    initial_capital: Annotated[
        float,
        typer.Option(
            "--initial-capital", help="Starting capital.",
        ),
    ] = 10000.0,
    fee_bps: Annotated[
        float,
        typer.Option("--fee-bps", help="Trading fee in bps."),
    ] = 10.0,
    slippage_bps: Annotated[
        float,
        typer.Option("--slippage-bps", help="Slippage in bps."),
    ] = 5.0,
    params_json: Annotated[
        str | None,
        typer.Option(
            "--params-json",
            help="Optional JSON strategy parameters.",
        ),
    ] = None,
    output_dir: Annotated[
        Path | None,
        typer.Option(
            "--output-dir",
            help="Destination for paper-trading artifacts.",
        ),
    ] = None,
    resume: Annotated[
        bool,
        typer.Option(
            "--resume",
            help="Resume from existing session_state.json if present.",
        ),
    ] = False,
    config_dir: Annotated[
        Path | None,
        typer.Option(
            "--config-dir",
            help="Path to YAML configuration directory.",
        ),
    ] = None,
    project_root: Annotated[
        Path | None,
        typer.Option(
            "--project-root", help="Project root directory.",
        ),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option(
            "--json",
            help="Output PaperTradingReport as JSON.",
        ),
    ] = False,
) -> None:
    """Run paper trading on approved strategy rules (no exchange)."""
    settings = _load_or_exit(
        config_dir=config_dir, project_root=project_root,
    )
    logger = get_logger("trader_replication.cli")
    kb_path = (
        settings.resolved_paths()["processed_dir"]
        / video_id / "rules" / "knowledge_base.json"
    )
    try:
        kb = RuleReviewService.load_knowledge_base(kb_path)
    except RuleReviewError as exc:
        typer.secho(
            f"Knowledge base error: {exc}",
            fg=typer.colors.RED, err=True,
        )
        raise typer.Exit(code=1) from exc

    approved_rules = (
        DeterministicStrategyEngine.load_approved_rules(kb)
    )
    if not approved_rules:
        typer.secho(
            f"No approved rules in {kb_path}.",
            fg=typer.colors.RED, err=True,
        )
        raise typer.Exit(code=1)

    parsed_params: dict[str, object] = {}
    if params_json is not None:
        try:
            loaded_params = json.loads(params_json)
        except json.JSONDecodeError as exc:
            typer.secho(
                f"Invalid --params-json: {exc}",
                fg=typer.colors.RED, err=True,
            )
            raise typer.Exit(code=2) from exc
        if not isinstance(loaded_params, dict):
            typer.secho(
                "--params-json must be a JSON object.",
                fg=typer.colors.RED, err=True,
            )
            raise typer.Exit(code=2)
        parsed_params = loaded_params

    try:
        series = MarketDataValidator.load_file(
            market_data_path,
            asset=asset, timeframe=timeframe,
            exchange=exchange,
        )
        strat_cfg = StrategyConfig(
            strategy_id=f"strat_{video_id}",
            asset=asset, timeframe=timeframe,
            exchange=exchange,
            live_trading_enabled=(
                settings.backtest.live_trading_enabled
            ),
            require_approved_only=(
                settings.backtest.require_approved_strategy_only
            ),
            prevent_lookahead=(
                settings.backtest.prevent_lookahead
            ),
            parameters=parsed_params,
        )
        strat_res = DeterministicStrategyEngine().evaluate(
            rules=approved_rules,
            market_data=series, config=strat_cfg,
        )
        dest_dir = output_dir or (
            settings.resolved_paths()["reports_dir"]
            / video_id / "paper_trading"
        )
        checkpoint_path = dest_dir / "session_state.json"
        resume_state = (
            PaperTradingEngine.load_state(checkpoint_path)
            if resume and checkpoint_path.exists()
            else None
        )
        pt_cfg = PaperTradingConfig(
            session_id=f"paper_{video_id}",
            initial_capital=initial_capital,
            fee_bps=fee_bps,
            slippage_bps=slippage_bps,
            strategy_version=strat_res.strategy_version,
        )
        report = PaperTradingEngine().run(
            signals=strat_res.signals,
            market_data=series,
            config=pt_cfg,
            resume_state=resume_state,
            checkpoint_path=checkpoint_path,
        )
    except (
        MarketDataValidationError,
        StrategyEngineError,
        PaperTradingError,
        ValueError,
    ) as exc:
        typer.secho(
            f"Paper trading error: {exc}",
            fg=typer.colors.RED, err=True,
        )
        raise typer.Exit(code=1) from exc

    dest_dir.mkdir(parents=True, exist_ok=True)
    rpt_path = dest_dir / "paper_trading_report.json"
    rpt_path.write_text(
        report.model_dump_json(indent=2), encoding="utf-8",
    )
    logger.info(
        "paper_trading_completed",
        extra={
            "video_id": video_id,
            "session_id": report.session_id,
            "num_trades": (
                report.num_closed_trades
                + report.num_open_trades
            ),
            "return_pct": report.total_return_pct,
        },
    )
    if json_output:
        typer.echo(report.model_dump_json(indent=2))
    else:
        typer.echo(
            f"Paper trading {report.session_id} -> {rpt_path}\n"
            f"  Trades={report.num_closed_trades} closed, "
            f"{report.num_open_trades} open | "
            f"Return={report.total_return_pct:.2f}% | "
            f"Max DD={report.max_drawdown_pct:.2f}%"
        )
        for w in report.warnings:
            typer.echo(f"  [WARNING] {w}")


@app.command("discrepancy-report")
def discrepancy_report_cmd(
    matching_report_path: Annotated[
        Path | None,
        typer.Option(
            "--matching-report",
            help="Path to MatchingReport JSON.",
        ),
    ] = None,
    paper_report_path: Annotated[
        Path | None,
        typer.Option(
            "--paper-report",
            help="Path to PaperTradingReport JSON.",
        ),
    ] = None,
    backtest_report_path: Annotated[
        Path | None,
        typer.Option(
            "--backtest-report",
            help="Path to BacktestReport JSON.",
        ),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            help="Destination JSON for DiscrepancyReport.",
        ),
    ] = None,
    config_dir: Annotated[
        Path | None,
        typer.Option(
            "--config-dir",
            help="Path to YAML configuration directory.",
        ),
    ] = None,
    project_root: Annotated[
        Path | None,
        typer.Option(
            "--project-root", help="Project root directory.",
        ),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option(
            "--json",
            help="Output DiscrepancyReport as JSON.",
        ),
    ] = False,
) -> None:
    """Generate a consolidated discrepancy report."""
    from trader_replication.schemas.matching import (
        MatchingReport,
        PaperTradingReport,
    )

    _load_or_exit(
        config_dir=config_dir, project_root=project_root,
    )

    mr = None
    if matching_report_path and matching_report_path.exists():
        mr = MatchingReport.model_validate_json(
            matching_report_path.read_text(encoding="utf-8"),
        )
    pr = None
    if paper_report_path and paper_report_path.exists():
        pr = PaperTradingReport.model_validate_json(
            paper_report_path.read_text(encoding="utf-8"),
        )
    br = None
    if backtest_report_path and backtest_report_path.exists():
        br = BacktestReport.model_validate_json(
            backtest_report_path.read_text(encoding="utf-8"),
        )

    if mr is None and pr is None and br is None:
        typer.secho(
            "Provide at least one report file.",
            fg=typer.colors.RED, err=True,
        )
        raise typer.Exit(code=2)

    report = DiscrepancyReporter().generate(
        matching_report=mr,
        paper_report=pr,
        backtest_report=br,
    )
    dest = output or Path("discrepancy_report.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        report.model_dump_json(indent=2), encoding="utf-8",
    )
    if json_output:
        typer.echo(report.model_dump_json(indent=2))
    else:
        typer.echo(
            f"Discrepancy report -> {dest}\n"
            f"  {report.summary}"
        )


if __name__ == "__main__":
    app()
