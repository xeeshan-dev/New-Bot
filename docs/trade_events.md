# Trade Event Extraction & Evidence Review (Milestone 4)

Milestone 4 extracts structured, evidence-backed candidate trade events from synchronized transcript segments and screen observations, then requires explicit human review before events are considered verified.

## Separation & Safety Principles

1. **Candidate vs. reviewed storage:**
   - `data/processed/<video_id>/events/raw_model_output.json` — verbatim extractor output.
   - `data/processed/<video_id>/events/candidate_events.json` — unreviewed `TradeEvent` candidates (`review_status: "unreviewed"`).
   - `data/processed/<video_id>/events/reviewed_events.json` — human-reviewed events (`accepted`, `corrected`, `rejected`, or `uncertain`) with audit decisions (`EventReviewDecision`), stored separately so original candidates remain immutable.
2. **Separated evidence layers:** Every `TradeEvent.evidence_items` entry explicitly distinguishes:
   - `explicit_statement`: verbatim spoken transcript segment (`transcript_segment_ids`).
   - `visual_observation`: timestamp-aligned frame / OCR observation (`frame_ids`, `observation_ids`).
   - `inferred_interpretation`: classification cue or interpretation note requiring human confirmation.
3. **No invented fields or rule conversion:** Missing `price`, `quantity`, `side`, or `asset` values stay `null`/`"unknown"` and are listed in `uncertain_fields`. Visual chart patterns alone never generate `entry_executed` or `entry_intended` events. Events are **not** converted into strategy rules in Milestone 4.
4. **Opt-in paid LLM extraction:** `LLMEventExtractor` is blocked unless `allow_paid_api=True` (via `--confirm-paid-api`). The offline `deterministic` extractor provides a zero-cost baseline and test path.

## CLI Workflow

### 1. Extract Candidate Trade Events

```powershell
# Offline deterministic baseline
trader-replication extract-events <VIDEO_ID>

# Optional paid LLM extractor (requires explicit confirmation)
trader-replication extract-events <VIDEO_ID> --provider llm --confirm-paid-api
```

### 2. Review Candidate Events

```powershell
# Accept a candidate event as-is
trader-replication review-event <VIDEO_ID> <EVENT_ID> --decision accepted --reviewer analyst1

# Correct missing/uncertain fields while preserving original candidate_events.json
trader-replication review-event <VIDEO_ID> <EVENT_ID> --decision corrected --reviewer analyst1 --corrections-json '{"price": 62500.0, "side": "long", "is_live_trade": "yes"}' --rationale "Verified on 15m order box at 00:42"

# Reject a false positive or mark uncertain
trader-replication review-event <VIDEO_ID> <EVENT_ID> --decision rejected --reviewer analyst1 --rationale "Hypothetical example only"
```

### 3. Inspect Events

```powershell
trader-replication events <VIDEO_ID>
trader-replication events <VIDEO_ID> --reviewed-only --json
```
