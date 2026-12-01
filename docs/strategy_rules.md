# Strategy Rule Knowledge Base (Milestone 5)

## Overview

The strategy rule knowledge base extracts, versions, and manages trading strategy rules from reviewed trade events and explicit statements in source videos. Rules are **never automatically converted** into deterministic trading conditions; every rule requires explicit human review and approval.

## Rule Schema

### Categories

| Category | Description |
|---|---|
| `market_selection` | Market, pair, or asset filters |
| `timeframe` | Trading timeframe selection |
| `indicators` | Indicator names and settings |
| `setup` | Chart pattern or setup conditions |
| `entry` | Entry trigger conditions |
| `stop_loss` | Stop-loss placement logic |
| `take_profit` | Take-profit or target logic |
| `position_sizing` | Lot size, leverage, quantity |
| `risk_management` | Risk per trade, risk-reward |
| `trade_management` | Trailing stops, breakeven, scaling |
| `no_trade` | Conditions to avoid trading |
| `filter` | Additional trade filters |

### Source Kind

Every rule is tagged with how it was identified:

- **`explicit_statement`** — The trader explicitly stated this as a rule.
- **`repeated_observation`** — The behavior was observed repeatedly across multiple trades.
- **`inferred_hypothesis`** — The extractor inferred a possible rule; requires extra scrutiny.

> [!IMPORTANT]
> Inferred hypotheses must not be treated as confirmed rules. They require human review and additional evidence before approval.

### Evidence Separation

Each rule links to exact source evidence:

- **Transcript segment IDs** — Which spoken segments support the rule
- **Event IDs** — Which reviewed trade events demonstrate the rule
- **Observation IDs** — Which screen observations corroborate the rule
- **Video ID and timestamp** — Exact video location for verification

## Version Tracking

Rules are versioned; modifications create new version snapshots without deleting history:

```
entry.det.001 v0.1.0 → entry.det.001 v0.2.0 (corrected after review)
```

The `RuleVersion` schema stores:
- `rule_id`, `version`, `previous_version`
- `change_description`
- `rule_snapshot` (complete rule state at that version)
- `created_at`

## Review Workflow

### Review Decisions

| Decision | Meaning |
|---|---|
| `approved` | Rule is accepted as stated |
| `corrected` | Rule is accepted with modifications (corrections required) |
| `rejected` | Rule is not valid or is fabricated |
| `superseded` | Rule has been replaced by a newer version |

### Approval Gate

The configuration enforces `require_human_approval_for_rules: true`. Rules with `review_status != approved|corrected` are excluded from strategy export.

### CLI Commands

```powershell
# Extract candidate rules from reviewed events
trader-replication extract-rules <VIDEO_ID>

# Review a candidate rule
trader-replication review-rule <VIDEO_ID> <RULE_ID> --decision approved --reviewer analyst1

# List candidate or approved rules
trader-replication rules <VIDEO_ID> --approved-only

# Export approved rules to JSON or YAML
trader-replication export-rules <VIDEO_ID> --format json --output path/to/rules.json
```

## Export Format

Approved rules are exported as a validated JSON array (or YAML) suitable for later deterministic strategy implementation:

```json
[
  {
    "rule_id": "entry.det.001",
    "version": "0.1.0",
    "category": "entry",
    "rule_text": "Enter on breakout above resistance",
    "conditions": [],
    "evidence_items": [],
    "review_status": "approved",
    "reviewer": "analyst1",
    "approved_at": "2024-01-15T10:30:00Z"
  }
]
```

## Safety Constraints

> [!CAUTION]
> - Do not convert subjective statements into deterministic conditions without documenting the interpretation.
> - Do not assume a rule is universal merely because it appears in one trade.
> - Do not invent indicator settings, timeframe, exchange, asset, or risk parameters.
> - Paid LLM rule extraction requires explicit opt-in (`--confirm-paid-api`).
> - `require_approved_strategy_only: true` prevents unapproved rules from reaching backtesting.

## Known Limitations

1. **Deterministic extractor** uses keyword matching and cannot understand context, sarcasm, or conditional statements.
2. **Single-video rules** may not generalise to the trader's full strategy across multiple sessions.
3. **Urdu/English code-switching** in rule statements may cause missed or partial extractions.
4. **Indicator parameters** (e.g., EMA period, RSI threshold) are never invented by the extractor; they must be explicitly stated or manually filled during review.
