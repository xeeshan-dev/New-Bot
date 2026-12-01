# Video Comparison and Paper Trading (Milestone 8)

## Overview

Milestone 8 implements three integrated capabilities:

1. **Video Trade Matching (`TradeMatchingService`)**: Compares human-verified video trade events (`accepted` or `corrected` `TradeEvent` records) against deterministic `StrategySignal` outputs using pre-declared, versioned tolerances.
2. **Paper Trading (`PaperTradingEngine`)**: Simulates order submission, fills, fees, slippage, spread, funding, SL/TP exits, duplicate-signal filtering, data-gap detection, and checkpointed restart/resume without any exchange API client or real order submission.
3. **Consolidated Discrepancy Reporting (`DiscrepancyReporter`)**: Aggregates discrepancies across video-vs-strategy matching, backtest-vs-paper execution, unsupported rules, data quality, and safety invariants.

---

## 1. Video Trade Matching

### Reference Data Gate
- Only `TradeEvent` records with `review_status in {"accepted", "corrected"}` are eligible for matching.
- Unreviewed, rejected, uncertain, hypothetical, chart-replay, or backtest-discussion events are classified as `unmatchable`.
- Events with `side == "unknown"` (when `direction_must_agree=True`) or missing `price` (when `require_price_for_match=True`) are also classified as `unmatchable` rather than forcing an ambiguous match.

### Classifications
- `matched`: Reference event paired one-to-one with the closest eligible `StrategySignal` within declared timestamp, price, and direction tolerances.
- `missed`: Eligible reference event with no matching strategy signal within tolerances.
- `unmatchable`: Reference event excluded due to review status, non-live context, or missing required fields.
- `extra`: Matchable `StrategySignal` (`enter_long`, `enter_short`, `exit`) not paired with any reference event.

### One-to-One Matching Objective & Tie-Breaking
All valid `(event, signal)` pairs within declared timestamp, price, and direction tolerances are scored and sorted globally by:
1. Ascending entry timestamp error (`|signal.timestamp - event.timestamp|`)
2. Ascending entry price error percentage (`0.0` if price unavailable when `require_price_for_match=False`)
3. Event `(timestamp_seconds, event_id)`
4. Signal `(timestamp, signal_id)`

Pairs are assigned greedily in ascending score order so each `event_id` and each `signal_id` is matched at most once, independent of input list ordering.

### Measured Metrics (`MatchDetail`)
- `entry_timestamp_error_seconds`
- `entry_price_error_pct`
- `direction_agrees`
- `stop_loss_agrees` / `take_profit_agrees` (when both event and signal provide levels)
- `exit_comparison_status`: Explicitly `"unavailable"` when exit pairing is not present (never treated as agreement); `exit_unavailable_reason` documents why.

---

## 2. Paper Trading

### Execution & Safety Rules
- **No exchange connection**: No exchange API clients, credentials, or real order submission exist anywhere in the codebase.
- `live_trading_enabled` is strictly enforced as `False` by Pydantic validators on `MatchingConfig` and `PaperTradingConfig`.
- Candle-close signals queue for next-candle-open execution (consistent with Milestone 7 backtesting).
- Conservative intrabar SL/TP ordering: stop-loss triggers before take-profit when both are reachable in one bar.
- Duplicate `signal_id` values are skipped by default (`allow_duplicate_signals=False`) and logged in `operational_discrepancies`.
- Market data gaps (> 2.5x expected candle step) emit a `data_gap` `PaperEvent` and a warning.

### Restart / Resume
- `PaperTradingEngine.save_state()` persists a `PaperSessionState` JSON checkpoint (`session_state.json`).
- `PaperTradingEngine.load_state()` and `run(..., resume_state=...)` skip already-processed timestamps (`<= last_processed_timestamp`) while preserving cash, open positions, seen signal IDs, orders, trades, and snapshots.

---

## 3. CLI Commands

```bash
# Match verified video trade events against strategy signals
trader-replication match-trades <video_id> --signals path/to/signals.json --timestamp-tol 300 --price-tol 1.0

# Run paper trading on approved strategy rules (with optional --resume)
trader-replication paper-trade <video_id> --market-data path/to/ohlcv.csv --asset BTCUSDT --timeframe 1h --resume

# Generate consolidated discrepancy report
trader-replication discrepancy-report \
  --matching-report path/to/matching_report.json \
  --paper-report path/to/paper_trading_report.json \
  --backtest-report path/to/backtest_report.json
```

---

## 4. Known Limitations & Non-Claims

- Matching or paper-trading performance is **not** evidence of future profitability.
- Paper trading reuses `PositionSizingConfig` (matching `BacktestEngine` across `fixed_fraction`, `fixed_quantity`, and `risk_per_trade`, with `leverage > 1.0` restricted to `perpetual_futures`). Any configuration difference between a backtest and a paper-trading run is explicitly flagged as non-equivalent in `DiscrepancyReporter`.
- Exit timing/price agreement in `MatchDetail` is explicitly marked `exit_comparison_status="unavailable"` when exit evidence is not paired; missing exit comparisons are never treated as agreement.
