# Trader Replication Research Pipeline

Evidence-driven trading strategy replication research project for processing authorized Urdu / Urdu-English trader videos, extracting synchronized transcripts and chart observations, building an approved deterministic strategy specification, and validating it against observed trades and historical market data.

> **Research & Safety Scope:** Live trading is strictly disabled (`live_trading_enabled: false`). No exchange order execution is implemented or permitted.

## Canonical Documentation

- [PROJECT_SPEC.md](PROJECT_SPEC.md) — Canonical architecture, data schemas, milestones, and prompt specifications.
- [prompts.md](prompts.md) — Concise index into the build and runtime prompt sections of `PROJECT_SPEC.md`.
- [docs/decisions.md](docs/decisions.md) — Recorded architecture and tooling decisions.
- [docs/asr_evaluation.md](docs/asr_evaluation.md) — Milestone 2 clip preparation, manual transcript correction, normalization rules, and opt-in ASR evaluation workflow.
- [docs/vision_ocr.md](docs/vision_ocr.md) — Milestone 3 dense frame sampling, local OCR, timeline assembly, and known OCR limitations.
- [docs/trade_events.md](docs/trade_events.md) — Milestone 4 trade event extraction, evidence separation, and human review workflow.
- [docs/strategy_rules.md](docs/strategy_rules.md) — Milestone 5 strategy rule knowledge base, versioning, human approval gates, and export format.
- [docs/strategy_engine.md](docs/strategy_engine.md) — Milestone 6 deterministic strategy engine, market data validation, and look-ahead prevention.
- [docs/backtesting.md](docs/backtesting.md) — Milestone 7 reproducible backtesting engine, execution/cost models, and performance evaluation.

## Requirements

- Python 3.11+
- `ffmpeg` and `ffprobe` on `PATH` (required for Milestone 1 media processing)
- `yt-dlp` (strictly optional; only needed if `media.acquisition.allow_yt_dlp` is explicitly enabled for authorized downloads)

## Installation (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

Optional environment file:

```powershell
Copy-Item .env.example .env
```

Never commit `.env` or credential files.

## Configuration

YAML configuration files live in `configs/`:

- `configs/app.yaml` — Paths, environment, logging, and safety invariants
- `configs/media.yaml` — FFmpeg/FFprobe paths, 16 kHz mono WAV audio settings, coarse frame sampling interval, and optional acquisition policy
- `configs/asr.yaml` — Primary cloud ASR comparison (`google_cloud_stt`, `whisper_cloud`) and optional CPU fallback (`faster_whisper` small/int8)
- `configs/extraction.yaml` — Local CPU OCR (`rapidocr_onnx`), multimodal vision adapter settings, alignment tolerance, and human review gates
- `configs/market_data.yaml` — Configurable cryptocurrency market data settings (`exchange` and `market_type` remain `unknown` until verified from source videos)
- `configs/backtest.yaml` — Chronological splits, look-ahead prevention, and approved-rule gating

## Catalog & Media Processing Workflow (Milestone 1)

1. **Register a local video** (computes SHA-256, probes metadata via `ffprobe`, deduplicates by hash, and never modifies the source file):

```powershell
trader-replication ingest path\to\video.mp4 --title "Session 1" --channel "TraderName" --source-type recording
```

Re-ingesting the same file returns the existing `video_id` (`vid_<sha256[:12]>`) without creating duplicate catalog rows.

2. **Process media** (extracts mono 16 kHz WAV for ASR, preserves an original audio copy when present, samples timestamped frames via FFmpeg `fps` + `showinfo`, and writes `data/interim/<video_id>/manifest.json`):

```powershell
trader-replication process vid_xxxxxxxxxxxx
```

Processing is resumable and idempotent: re-running `process` on a completed video skips extraction unless `--force` or a different `--frame-interval` is passed.

3. **Inspect catalog**:

```powershell
trader-replication catalog
trader-replication catalog --json
```

## ASR Evaluation Workflow (Milestone 2)

See [docs/asr_evaluation.md](docs/asr_evaluation.md) for full details. Quick overview:

```powershell
# 1. Generate blank reference template for a processed video
trader-replication init-reference-transcript --video-id <VIDEO_ID>

# 2. Manually fill segments and set annotation_status="verified"
# 3. Run explicit opt-in provider comparison (paid APIs require confirmation)
trader-replication evaluate-asr --video-id <VIDEO_ID> --reference path\to\verified.json --confirm-paid-api
```

## Screen Observations & Timeline Workflow (Milestone 3)

See [docs/vision_ocr.md](docs/vision_ocr.md) for full details and OCR limitations. Quick overview:

```powershell
# 1. Optional dense frame sampling around timestamps of interest
trader-replication process <VIDEO_ID> --dense-window 60.0:90.0:1.0

# 2. Local CPU OCR on extracted frames (requires optional [vision] extra)
trader-replication observe <VIDEO_ID> --all

# 3. Build evidence timeline associating frames, observations, and transcripts
trader-replication timeline <VIDEO_ID> --json --output data/processed/<VIDEO_ID>/timeline.json
```

## Trade Event Extraction & Review Workflow (Milestone 4)

See [docs/trade_events.md](docs/trade_events.md) for schema and review details. Quick overview:

```powershell
# 1. Extract candidate events from synchronized transcripts and observations
trader-replication extract-events <VIDEO_ID>

# 2. Review candidate events (stored separately in reviewed_events.json)
trader-replication review-event <VIDEO_ID> <EVENT_ID> --decision accepted --reviewer analyst1

# 3. Inspect candidate or reviewed events
trader-replication events <VIDEO_ID> --reviewed-only
```

## Strategy Rule Knowledge Base Workflow (Milestone 5)

See [docs/strategy_rules.md](docs/strategy_rules.md) for rule schemas, versioning, and approval gates. Quick overview:

```powershell
# 1. Extract candidate rules from reviewed events and transcripts
trader-replication extract-rules <VIDEO_ID>

# 2. Review candidate rules (approved rules are stored in knowledge_base.json)
trader-replication review-rule <VIDEO_ID> <RULE_ID> --decision approved --reviewer analyst1

# 3. List candidate or approved rules
trader-replication rules <VIDEO_ID> --approved-only

# 4. Export only human-approved rules to JSON or YAML
trader-replication export-rules <VIDEO_ID> --format json --output data/processed/<VIDEO_ID>/rules/approved_rules.json
```

## Deterministic Strategy Engine Workflow (Milestone 6)

See [docs/strategy_engine.md](docs/strategy_engine.md) for rule-to-code mappings, market-data validation, and zero-look-ahead guarantees. Quick overview:

```powershell
# 1. Validate OHLCV market data
trader-replication validate-market-data path\to\candles.csv --asset BTCUSDT --timeframe 1h

# 2. Evaluate approved rules deterministically (no backtesting or live trading)
trader-replication run-strategy <VIDEO_ID> --market-data path\to\candles.csv --asset BTCUSDT --timeframe 1h
```

## Backtesting & Performance Evaluation Workflow (Milestone 7)

See [docs/backtesting.md](docs/backtesting.md) for execution timing, cost models, and split details. Quick overview:

```powershell
trader-replication backtest <VIDEO_ID> --market-data path\to\candles.csv --asset BTCUSDT --timeframe 1h
```

## Video Comparison & Paper Trading Workflow (Milestone 8)

See [docs/video_comparison_paper_trading.md](docs/video_comparison_paper_trading.md) for matching tolerances, paper-trading simulation, restart/resume, and discrepancy reporting. Quick overview:

```powershell
# 1. Match verified video trade events against strategy signals
trader-replication match-trades <VIDEO_ID> --signals path\to\signals.json

# 2. Run paper trading (no exchange connection)
trader-replication paper-trade <VIDEO_ID> --market-data path\to\candles.csv --asset BTCUSDT --timeframe 1h

# 3. Generate consolidated discrepancy report
trader-replication discrepancy-report --matching-report path\to\matching_report.json --paper-report path\to\paper_trading_report.json
```

## CLI Health & Config Commands

```powershell
trader-replication --help
trader-replication version
trader-replication health
trader-replication health --json
trader-replication show-config
```

## Development & Testing

```powershell
pytest
ruff check src tests
mypy src
```
