# Urdu Trading Strategy Replication --- Agent Build Specification

**Project type:** Video-to-strategy research pipeline\
**Primary objective:** Extract a trader's documented decision process
from Urdu/Urdu-English YouTube videos, produce an evidence-backed and
machine-readable strategy specification, implement it as deterministic
Python rules where possible, and validate it against observed trades and
historical market data.

**Important scope boundary:** This is a research and strategy-validation
system, not a promise of profitability. Do not place live orders in the
initial project. Use only video content and market data the project
owner is authorized to access and process; respect platform terms,
copyright, and applicable law.

------------------------------------------------------------------------

## 1. Product goals and non-goals

### Goals

1.  Maintain a catalog of source videos and their metadata.
2.  Extract audio, timestamps, and representative chart frames.
3.  Transcribe Urdu speech, including English trading terminology and
    code-mixing.
4.  Align transcript segments and screen observations on a common
    timeline.
5.  Detect and document trade events visible or described in videos.
6.  Convert evidence into explicit, testable rules with provenance and
    confidence.
7.  Track contradictory statements and strategy revisions.
8.  Compile approved rules into a deterministic strategy.
9.  Compare generated signals with observed trades.
10. Backtest with realistic execution assumptions and prevent data
    leakage.
11. Produce reproducible reports and paper-trading comparisons.

### Non-goals for MVP

-   Automatically placing real-money trades.
-   Claiming the extracted strategy is profitable.
-   Treating an LLM's interpretation as ground truth.
-   Training a trading model before a verified decision dataset exists.
-   Automatically resolving uncertain chart prices or conflicting
    evidence without human review.

## 2. Core principles

-   **Evidence first:** Every extracted rule and trade claim must cite a
    video ID and timestamp, plus transcript/frame evidence when
    available.
-   **Unknown is a valid result:** Do not invent values, indicators, or
    conditions. Use `unknown`, `not_observed`, or `needs_review`.
-   **Separate source facts from interpretation:** Preserve the trader's
    statement, the agent's interpretation, and the accepted rule as
    distinct fields.
-   **Human approval gates:** Strategy rules cannot become active in
    backtests until reviewed and approved.
-   **Reproducibility:** Store model name/version, prompt version,
    source hashes, configuration, code commit, data source, and run
    timestamp.
-   **No look-ahead:** Signals may use only information available at
    their decision timestamp.
-   **No silent strategy changes:** Version every strategy specification
    and parameter change.

## 3. Suggested technology stack

  -----------------------------------------------------------------------
  Layer                   Recommended default     Alternatives / notes
  ----------------------- ----------------------- -----------------------
  Language                Python 3.11+            Pin the exact version
                                                  in project
                                                  configuration

  Data validation         Pydantic                JSON Schema generated
                                                  from models

  Tabular data            pandas, PyArrow         Parquet for analytical
                                                  datasets

  Video/audio             FFmpeg, ffprobe         OpenCV for frames

  Transcription           Whisper large-v3 or     Compare Google Cloud
                          turbo baseline          STT and a suitable
                                                  Urdu/code-mixed ASR

  OCR                     PaddleOCR               EasyOCR as an
                                                  alternative

  LLM extraction          Provider-agnostic       Must support JSON
                          structured-output       Schema/Pydantic
                          adapter                 validation

  Database                SQLite for MVP          PostgreSQL when
                                                  multi-user or larger
                                                  scale

  Backtesting             Backtrader for stateful vectorbt for vectorized
                          management              parameter experiments

  Market data             Exchange/API or         Record source, market
                          licensed provider       type, and limitations

  Testing                 pytest                  Add property tests for
                                                  execution/risk logic

  UI (optional)           Streamlit               Build only after core
                                                  pipeline is reliable

  Packaging               uv or pip +             Lock dependencies
                          pyproject.toml          
  -----------------------------------------------------------------------

Do not hard-code one cloud AI provider throughout the codebase. Use
interfaces so ASR and LLM providers can be swapped.

## 4. Repository structure

``` text
trader-replication/
├── README.md
├── pyproject.toml
├── .env.example
├── configs/
│   ├── app.yaml
│   ├── asr.yaml
│   ├── extraction.yaml
│   ├── market_data.yaml
│   └── backtest.yaml
├── docs/
│   ├── architecture.md
│   ├── data_dictionary.md
│   ├── strategy_specification.md
│   ├── validation_protocol.md
│   └── decisions.md
├── data/
│   ├── raw/                 # source video/audio; do not commit
│   ├── interim/             # extracted audio/frames; do not commit
│   ├── processed/            # transcript and observations
│   └── market/               # historical data; do not commit unless licensed
├── artifacts/
│   ├── reports/
│   └── model_evaluations/
├── src/
│   └── trader_replication/
│       ├── config/
│       ├── ingestion/
│       ├── media/
│       ├── transcription/
│       ├── vision/
│       ├── alignment/
│       ├── extraction/
│       ├── knowledge/
│       ├── strategy/
│       ├── market_data/
│       ├── backtesting/
│       ├── validation/
│       ├── reporting/
│       └── cli.py
├── tests/
│   ├── unit/
│   ├── integration/
│   └── fixtures/
└── prompts/
    ├── transcript_cleanup.md
    ├── chart_observation.md
    ├── trade_event_extraction.md
    ├── rule_extraction.md
    ├── contradiction_analysis.md
    └── strategy_review.md
```

## 5. Pipeline and module contracts

### 5.1 Video catalog and ingestion

Responsibilities: - Accept a video URL or local video path. - Capture
video ID, title, channel, published date, duration, source URL, and
access method. - Avoid downloading duplicate videos. - Record whether
the source is a livestream, recording, tutorial, or recap. - Store
source metadata and a cryptographic hash.

Do not bypass access controls or platform restrictions. If downloading
is unavailable or unauthorized, accept a user-provided local file or
permitted transcript/audio.

### 5.2 Media processing

-   Extract mono 16 kHz audio for ASR (preserve original audio too).
-   Extract an initial frame sample, e.g. one frame every 5--10 seconds.
-   Use scene-change or event-based sampling to increase frame frequency
    near chart changes, trade announcements, or order markers.
-   Keep original timestamps. Never renumber extracted media in a way
    that loses source time.
-   Store frame path, timestamp, image dimensions, and extraction
    parameters.

### 5.3 ASR

Create an interface such as:

``` python
class Transcriber:
    def transcribe(self, audio_path: str, language: str | None = None) -> list["TranscriptSegment"]:
        ...
```

Run an evaluation set through at least two ASR systems. Compare: - Word
error rate where reference transcription exists. - Critical-term
accuracy. - Numeric accuracy (prices, percentages, leverage,
timeframes). - Negation and conditional accuracy. - Urdu-English
code-mixing preservation.

Use a manually corrected reference transcript for a small representative
sample. ASR confidence is not a substitute for human verification.

### 5.4 Screen observation and OCR

Vision output should describe what is visible, not infer hidden trading
intent. Extract: - Symbol/asset if legible. - Chart timeframe. - Visible
indicator names/values. - Candle and level annotations. -
Entry/exit/SL/TP labels. - Order panel values when readable. - Whether
each field is clear, partially legible, or unknown.

Use OCR for text and a multimodal model for contextual description.
Never accept a visually estimated exact price without a confidence value
and review flag.

### 5.5 Timeline alignment

Align transcript segments, frames, OCR observations, and trade events
using video timestamps. Allow a configurable tolerance, e.g. ±2 seconds,
but preserve exact source timestamps. A statement may refer to a chart
state shown earlier; do not assume the nearest frame is the correct
evidence.

### 5.6 Trade event extraction

Extract event types: - `setup_identified` - `watching` -
`entry_intended` - `entry_executed` - `stop_loss_set` -
`take_profit_set` - `position_adjusted` - `partial_exit` -
`exit_executed` - `trade_cancelled` - `no_trade` - `post_trade_review`

Each event must have evidence and an uncertainty status. Distinguish an
example trade, hypothetical setup, replay, backtest, and live trade.

## 6. Data schemas

Use Pydantic models and persist validated JSON. Suggested MVP schemas
follow.

### 6.1 Source video

``` json
{
  "video_id": "string",
  "source_url": "string",
  "title": "string",
  "channel": "string",
  "published_at": "ISO-8601 or null",
  "duration_seconds": 0,
  "source_type": "livestream|recording|tutorial|recap|unknown",
  "access_basis": "user_provided|permitted_download|transcript_only",
  "sha256": "string",
  "processing_status": "queued|processing|complete|failed"
}
```

### 6.2 Transcript segment

``` json
{
  "segment_id": "string",
  "video_id": "string",
  "start_seconds": 0.0,
  "end_seconds": 0.0,
  "text_raw": "original ASR output",
  "text_normalized": "optional corrected text",
  "language_tags": ["ur", "en"],
  "speaker": "trader|guest|unknown",
  "asr_provider": "string",
  "asr_model": "string",
  "confidence": null,
  "review_status": "unreviewed|verified|corrected"
}
```

### 6.3 Screen observation

``` json
{
  "observation_id": "string",
  "video_id": "string",
  "timestamp_seconds": 0.0,
  "frame_path": "string",
  "asset": {"value": null, "confidence": 0.0},
  "timeframes": [],
  "indicators": [],
  "visible_levels": [],
  "order_annotations": [],
  "ocr_text": [],
  "notes": [],
  "review_status": "unreviewed|verified|needs_review"
}
```

### 6.4 Trade event

``` json
{
  "event_id": "string",
  "video_id": "string",
  "trade_id": "string or null",
  "timestamp_seconds": 0.0,
  "event_type": "entry_executed",
  "asset": "unknown",
  "side": "long|short|unknown",
  "price": null,
  "quantity": null,
  "evidence_ids": [],
  "is_live_trade": "yes|no|uncertain",
  "confidence": 0.0,
  "review_status": "unreviewed|verified|rejected"
}
```

### 6.5 Strategy rule

``` json
{
  "rule_id": "entry.breakout.001",
  "version": "0.1.0",
  "category": "market_selection|setup|entry|exit|risk|management|filter",
  "rule_text": "human-readable rule",
  "machine_expression": null,
  "required_inputs": [],
  "timeframe": null,
  "scope": {"assets": [], "market": "unknown"},
  "evidence_ids": [],
  "evidence_type": "explicit|observed|inferred",
  "confidence": 0.0,
  "status": "proposed|needs_review|approved|rejected|deprecated",
  "contradicts": [],
  "reviewer_notes": ""
}
```

## 7. Knowledge extraction procedure

1.  Create transcript segments and screen observations.
2.  Clean ASR only in a separate normalized field; preserve raw output.
3.  Extract trade events from transcript and screen evidence
    independently.
4.  Merge event candidates by video ID and timestamp.
5.  Extract candidate rules from multiple examples.
6.  Link each rule to evidence.
7.  Identify contradictions and missing parameters.
8.  Ask a human reviewer to approve, reject, or mark unresolved.
9.  Export an approved strategy specification.
10. Freeze the specification version before backtesting.

### Evidence hierarchy

1.  Clear, verified chart/order evidence paired with explicit narration.
2.  Explicit trader statement with clear context.
3.  Repeated observed behavior across independent examples.
4.  Single inferred behavior.
5.  LLM-only interpretation.

The lower levels must not silently override higher-quality evidence.

### Contradiction resolution

For each contradiction, record: - Rule and conflicting values. -
Video/timestamp evidence for each side. - Whether timeframe, asset,
market regime, or strategy version differs. - Resolution: conditional
rules, newer rule, unresolved, or human decision. - Reviewer and date.

Do not assume the newest video always supersedes older material; the
trader may be discussing a different setup.

## 8. Strategy specification and execution semantics

The approved strategy must explicitly define:

-   Assets and market type.
-   Timeframe(s) and candle-close requirements.
-   Indicator formulas and parameters.
-   Setup state and invalidation.
-   Entry trigger and order type.
-   Stop-loss logic.
-   Take-profit logic and partial exits.
-   Position sizing and risk per trade.
-   Maximum concurrent positions.
-   Fees, slippage, spread, and funding assumptions.
-   No-trade filters.
-   Trade management and exit conditions.
-   Timezone and session definitions.

Every rule must be either: - Deterministic and implemented. -
Conditional with approved thresholds. - Discretionary and excluded from
automation. - Unknown and blocking implementation.

Do not fill missing rules with arbitrary defaults without documenting
them as experimental assumptions.

## 9. Backtesting protocol

### Data quality

-   Verify timestamps, duplicates, missing candles, and timezone.
-   Use the correct exchange, symbol, spot/futures market, and contract
    specification.
-   Document data provenance and license.
-   Confirm candle boundaries and whether data is exchange-native.

### Execution assumptions

-   Apply fees on every applicable fill.
-   Model spread and slippage.
-   Model funding for perpetual futures.
-   Define stop/target ordering when both are touched in one candle.
    Prefer lower-timeframe data or a conservative assumption.
-   Avoid filling at a candle's close unless the strategy could actually
    submit and fill there.
-   Include exchange constraints: tick size, lot size, minimum notional,
    and leverage limits.

### Train/validation/test

Use chronological splits, not random shuffling: - Development period:
rule and implementation debugging. - Validation period: limited
parameter selection. - Final out-of-sample period: one-time
evaluation. - Walk-forward testing: optional after initial protocol is
stable.

Record every parameter search. Avoid repeatedly optimizing against the
final test period.

### Metrics

Report at minimum: - Net return after costs. - Profit factor. - Maximum
drawdown. - Expectancy per trade. - Number of trades. - Win rate. -
Sharpe or another risk-adjusted metric with assumptions. - Long/short
and regime breakdown. - Exposure and turnover. - Sensitivity to fees and
slippage.

A small number of trades or a single favorable market regime is not
sufficient evidence of robustness.

## 10. Signal-to-video matching

For each verified observed trade: 1. Identify the earliest time the
trader's entry conditions were satisfied. 2. Record the observed entry
timestamp and price. 3. Run the bot on the same market data and strategy
version. 4. Match signals within a predeclared time/price tolerance. 5.
Classify as matched, missed, extra, or unmatchable due to missing
evidence. 6. Investigate differences without tuning on the test set.

Report precision, recall, timing error, price error, and management
agreement. Keep hypothetical trades separate from actual executions.

## 11. Testing requirements

### Unit tests

-   Indicator calculations against known values.
-   Entry/exit conditions.
-   Position sizing.
-   Fee and slippage calculations.
-   Stop-loss and take-profit behavior.
-   Candle-close timing.
-   Data validation and timezone handling.

### Integration tests

-   Video metadata → media processing.
-   Audio → transcript.
-   Frame → observation.
-   Transcript/observation → trade event.
-   Approved rule → strategy signal.
-   Strategy signal → backtest trade.

### Safety tests

-   No signal uses future data.
-   No unapproved rule enters a production backtest.
-   No order can be sent by the MVP.
-   Missing or invalid market data causes a clear failure, not a silent
    fill.
-   Every extracted rule has evidence or is marked as an explicit
    assumption.

## 12. CLI and workflow

Suggested commands:

``` bash
trader-replication ingest VIDEO_URL
trader-replication process VIDEO_ID
trader-replication transcribe VIDEO_ID
trader-replication extract-events VIDEO_ID
trader-replication extract-rules --video-ids ID1 ID2
trader-replication review --strategy-version 0.1.0
trader-replication build-strategy --strategy-version 0.1.0
trader-replication backtest --config configs/backtest.yaml
trader-replication compare-video-trades --video-id VIDEO_ID
trader-replication report --run-id RUN_ID
```

The exact CLI can change, but each command should be independently
testable and resumable.

## 13. Agent operating rules

The coding agent must: - Inspect the repository before modifying it. -
Read project docs and existing code first. - Implement one milestone at
a time. - State assumptions and unresolved questions. - Avoid large
unreviewable rewrites. - Add tests with each feature. - Never fabricate
video evidence or market data. - Never claim a test passed unless it was
actually run. - Never enable live trading. - Keep secrets in environment
variables; never commit `.env`. - Provide a summary of files changed,
commands run, results, and next blockers.

## 14. Build milestones and acceptance criteria

### Milestone 0 --- Project skeleton

-   Create package, configuration, logging, and test setup.
-   Add README, `.env.example`, and data directories.
-   Add a CLI health check.
-   Acceptance: clean environment installs; unit tests pass.

### Milestone 1 --- Video catalog and media processing

-   Register local/permitted source video.
-   Extract audio and frames with timestamps.
-   Persist metadata and hashes.
-   Acceptance: process one sample video twice without duplicate catalog
    entries; outputs are reproducible.

### Milestone 2 --- ASR evaluation

-   Implement provider adapter for Whisper.
-   Add second provider behind same interface.
-   Create human reference transcript for a small sample.
-   Acceptance: evaluation report includes
    critical-term/numeric/negation errors; provider choice is
    documented.

### Milestone 3 --- Screen observations and timeline

-   Extract frames and OCR.
-   Add multimodal observation prompt.
-   Align transcript and observations.
-   Acceptance: each observation has a source timestamp and review
    status.

### Milestone 4 --- Trade-event extraction

-   Implement schema and structured extraction.
-   Deduplicate and merge event candidates.
-   Acceptance: human can review/export trade events with linked
    evidence.

### Milestone 5 --- Rule knowledge base

-   Extract candidate rules.
-   Detect contradictions and missing inputs.
-   Add review and approval states.
-   Acceptance: strategy export contains only approved rules, plus
    clearly labeled experimental assumptions.

### Milestone 6 --- Strategy engine

-   Implement indicators, entry, exit, and risk modules.
-   Add deterministic strategy configuration.
-   Acceptance: unit tests cover signal timing, sizing, exits, and
    invalid data.

### Milestone 7 --- Backtesting

-   Integrate historical data and realistic costs.
-   Add chronological splits and reports.
-   Acceptance: backtest is reproducible and passes look-ahead checks.

### Milestone 8 --- Video comparison and paper trading

-   Match signals to observed trades.
-   Run paper trading without exchange order permissions.
-   Acceptance: discrepancy report and paper-trading report are
    generated; no live trading.

------------------------------------------------------------------------

# 15. Agent prompt pack

Use the prompts below in order. Do not ask the agent to build the entire
system in one pass.

## Prompt 0 --- Project architect

``` text
You are the senior software architect for an evidence-driven trading-strategy
replication research project.

Goal:
Build a pipeline that processes authorized Urdu/Urdu-English trader videos,
extracts synchronized transcripts and chart observations, creates an
evidence-backed rule specification, implements approved deterministic rules,
and validates them against observed trades and historical market data.

Before coding:
1. Inspect the repository and environment.
2. Read all existing project documentation.
3. Identify existing code, dependencies, and constraints.
4. Propose a modular architecture and milestone plan.
5. Identify risks, missing requirements, and decisions requiring my approval.

Principles:
- Evidence and timestamps are mandatory for extracted claims.
- Never invent trading rules, prices, or video observations.
- Preserve raw ASR and separate normalized/corrected text.
- Use typed schemas and structured outputs.
- Keep ASR/LLM providers replaceable.
- Do not implement live trading.
- Do not use future data in signals.
- Implement one milestone at a time and add tests.

First response: provide the repository assessment and a concise implementation
plan. Do not begin a large code change until I approve the plan.
```

## Prompt 1 --- Repository foundation

``` text
Implement Milestone 0 only: project skeleton.

Create a maintainable Python package with:
- pyproject.toml and pinned/controlled dependencies
- configuration loading and validation
- structured logging
- CLI entry point
- .env.example and .gitignore
- unit-test setup
- README with installation and development commands

Do not implement video processing yet.

Requirements:
- Use type hints.
- Keep secrets out of source control.
- Add tests for configuration and CLI startup.
- Run the tests and report exact results.
- List changed files and any assumptions.
```

## Prompt 2 --- Media ingestion

``` text
Implement Milestone 1: source-video catalog and media processing.

Support user-provided local files and authorized/permitted video acquisition.
Use ffprobe/FFmpeg to:
- read metadata
- extract mono 16 kHz audio
- extract configurable timestamped frames
- preserve original timestamps
- calculate a source hash
- register processing status

Make processing resumable and idempotent. Do not bypass access controls
or platform restrictions.

Add tests using small local fixtures or mocked subprocesses.
Do not invent a video URL or process a source I have not supplied.
```

## Prompt 3 --- Urdu ASR

``` text
Implement the transcription module using a provider-independent interface.

Requirements:
- Preserve raw ASR output.
- Return timestamped segments.
- Support Urdu and Urdu-English code-mixing.
- Store provider/model/version and configuration.
- Allow a second ASR provider to be added without changing downstream modules.
- Add transcript normalization as a separate, optional step.
- Never silently correct trading terms, prices, negation, or numbers.

Create an ASR evaluation workflow that compares providers against a
human-corrected reference sample. Report WER where applicable, plus
critical-term, numeric, and negation accuracy.

Do not claim one provider is best without evaluation on our sample.
```

## Prompt 4 --- Chart vision and OCR

``` text
Implement screen-frame observation.

Use OCR for visible text and a multimodal model adapter for contextual
chart descriptions. Each observation must include:
- video ID and timestamp
- frame path
- asset/timeframe if legible
- visible indicators and annotations
- OCR text and confidence
- uncertainty/review status

Do not infer a trade merely because a chart pattern appears.
Do not invent exact prices from unclear pixels.
Create a review interface or export format that lets a human correct
observations and preserve the original model output.
Add tests for schema validation and timestamp preservation.
```

## Prompt 5 --- Trade event extraction

``` text
Implement structured trade-event extraction from transcript segments and
screen observations.

Support event types:
setup_identified, watching, entry_intended, entry_executed,
stop_loss_set, take_profit_set, position_adjusted, partial_exit,
exit_executed, trade_cancelled, no_trade, post_trade_review.

For each event:
- attach video ID and timestamp
- attach evidence IDs
- distinguish live, hypothetical, replay, and uncertain trades
- record side/price/quantity only when supported
- assign confidence and review status

Extract transcript and visual candidates independently, then merge them
using timestamp proximity and evidence—not unsupported assumptions.

Add tests for duplicate events, conflicting prices, and uncertain events.
```

## Prompt 6 --- Strategy knowledge base

``` text
Implement the strategy-rule knowledge base.

Extract candidate rules into typed records with:
rule ID, category, readable statement, machine expression if known,
required inputs, timeframe, asset scope, evidence IDs, evidence type,
confidence, status, contradictions, and reviewer notes.

Detect conflicting rules across videos. Do not resolve conflicts silently.
Support statuses proposed, needs_review, approved, rejected, and deprecated.

Create an export that contains approved rules only, with experimental
assumptions explicitly separated.

Add tests proving that a rule without evidence cannot be marked as
source-supported and that unapproved rules cannot enter the strategy engine.
```

## Prompt 7 --- Strategy implementation

``` text
Implement the approved strategy specification as deterministic Python modules.

Separate:
- market filters
- indicator calculations
- setup state
- entry logic
- stop-loss/take-profit
- position sizing
- trade management

Do not add rules that are absent from the approved specification.
If a required parameter is missing, raise a validation error or mark
the strategy incomplete rather than guessing.

Define signal timing precisely: candle-open, intrabar, or candle-close.
Add unit tests for every rule and for risk calculations.
Do not connect to a live exchange or place orders.
```

## Prompt 8 --- Backtesting and validation

``` text
Implement historical backtesting and validation.

Requirements:
- correct exchange/symbol/market data
- chronological train/validation/test splits
- realistic fees, spread, slippage, and funding where applicable
- exchange tick/lot constraints
- conservative handling of candles where stop and target both trigger
- no future data in indicators or signals
- reproducible configuration and run metadata

Report net return, profit factor, drawdown, expectancy, trade count,
win rate, exposure, turnover, and regime breakdown.

Add tests for look-ahead bias, fill assumptions, and missing data.
Do not optimize on the final out-of-sample test period.
```

## Prompt 9 --- Video trade matching

``` text
Implement a comparison tool between verified video trade events and
strategy-generated signals.

Match using predeclared timestamp and price tolerances.
Classify each observed trade as matched, missed, extra, or unmatchable.
Measure entry timing/price error and management agreement.

Do not tune strategy rules automatically to improve matching.
Generate a discrepancy report with links to the video timestamp and
strategy rule version.
```

## Prompt 10 --- Final audit

``` text
Perform a technical and research audit of the repository.

Check:
1. Every source-derived rule has evidence and timestamps.
2. Raw transcript is preserved.
3. Unknown values are not fabricated.
4. Unapproved rules are excluded.
5. Strategy signals do not use future data.
6. Fees and execution assumptions are explicit.
7. Backtests are reproducible.
8. Train/validation/test separation is respected.
9. No live trading or exchange order capability is enabled.
10. Tests cover the critical logic.

Run the relevant tests. Report:
- findings by severity
- files and functions involved
- tests run and exact results
- unresolved risks
- recommended next milestone

Do not claim the strategy is profitable or production-ready merely
because the code runs.
```

------------------------------------------------------------------------

# 16. LLM extraction prompts

These prompts are for the project's runtime extraction pipeline, not the
coding agent.

## A. Transcript cleanup

``` text
You are correcting an Urdu-English code-mixed trading transcript.

Preserve the original meaning and language. Do not translate the entire
transcript unless asked.

Correct only clear ASR errors. Preserve:
- trading terms in English when spoken in English
- numbers, prices, percentages, timeframes, and indicator names
- negation and conditional statements
- uncertainty and incomplete sentences

If a word or number is ambiguous, keep the raw text and mark it
uncertain. Never infer a trade direction from context alone.

Return:
segment_id, raw_text, normalized_text, corrections, uncertainty_notes.
```

## B. Chart observation

``` text
Describe only information visibly present in this chart frame.

Extract:
asset, timeframe, visible indicators, visible price levels, annotations,
order/position markers, and readable OCR text.

For every field provide:
value, confidence, and visual evidence/region if available.

Do not infer the trader's intention, future price direction, or an
unseen indicator setting. Use null/unknown when illegible.
```

## C. Trade event extraction

``` text
Given timestamped transcript segments and chart observations, identify
trade-related events.

Distinguish:
- actual executed trade
- intended entry
- hypothetical example
- chart replay
- backtest discussion
- uncertain event

Extract only values supported by evidence. Attach evidence IDs and
timestamps to every event. Preserve uncertainty. Do not merge separate
trades unless the evidence supports that they share one trade ID.

Return valid JSON matching the TradeEvent schema. No prose outside JSON.
```

## D. Candidate rule extraction

``` text
You are extracting candidate rules from a trader's statements and
verified trade evidence.

Identify rules for:
market selection, timeframe, setup, entry, stop loss, take profit,
position sizing, risk, no-trade filters, and open-trade management.

For each candidate rule:
- state it in precise, testable language
- identify required inputs
- specify exact thresholds only if stated or verified
- classify as explicit, observed, or inferred
- attach evidence IDs and timestamps
- assign confidence
- list missing parameters
- identify possible contradictions

Do not convert vague terms such as "strong move" into arbitrary
thresholds. Suggest measurable alternatives separately as hypotheses.
Return schema-valid JSON only.
```

## E. Contradiction analysis

``` text
Compare these candidate rules and evidence records.

Identify:
- direct contradictions
- context-dependent differences
- possible strategy-version changes
- differences caused by timeframe or asset
- insufficient evidence

Do not decide that a later statement supersedes an earlier one unless
the evidence clearly indicates a correction or strategy change.

Return each conflict with both evidence references, possible explanation,
recommended reviewer decision, and whether it blocks implementation.
```

## F. Strategy review

``` text
Review the proposed strategy specification as a skeptical quant
researcher and software reviewer.

Check:
- whether every rule is operationally defined
- whether required inputs are available at decision time
- whether rules conflict
- whether risk and execution are complete
- whether assumptions are clearly labeled
- whether any condition introduces look-ahead bias
- whether the strategy can be tested against observed trades

Do not judge profitability from the specification alone.
Return blockers, ambiguities, test cases, and approval status.
```

------------------------------------------------------------------------

## 17. Definition of done

The MVP is complete when:

-   One or more source videos can be processed reproducibly.
-   Transcript and screen observations are timestamped.
-   Trade events can be reviewed and corrected.
-   Candidate rules retain evidence provenance.
-   Contradictions and unknowns are visible.
-   Approved rules compile into a deterministic strategy.
-   The strategy reproduces a documented set of video trades within
    defined tolerances.
-   Backtests include realistic costs and out-of-sample evaluation.
-   Paper-trading results can be compared with expected signals.
-   No live order placement is enabled.

**Recommended first task for your agent:** Run Prompt 0, review the
architecture, then approve Milestone 0. Build and test the pipeline
incrementally; do not start by asking the agent to analyze the entire
YouTube channel.
