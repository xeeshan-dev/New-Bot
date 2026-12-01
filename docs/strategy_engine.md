# Deterministic Strategy Engine (Milestone 6)

## Overview

The deterministic strategy engine evaluates human-approved strategy rules over validated OHLCV market data and emits reproducible, explained signals with zero look-ahead. It does **not** perform backtesting or live order execution.

## Rule-to-Code Mapping

`DeterministicStrategyEngine.load_approved_rules(kb)` loads only rules with `review_status` in `{"approved", "corrected"}`. Passing an unreviewed or rejected rule directly raises `StrategyEngineError`.

Supported deterministic `condition_kind` mappings (declared via `RuleCondition.parameter_name` / `StrategyConfig.parameters`):

| `condition_kind` | Required Parameters | Evaluation |
|---|---|---|
| `breakout_above_n_high` | `lookback_period` | `close > max(prior N highs)` |
| `breakdown_below_n_low` | `lookback_period` | `close < min(prior N lows)` |
| `ema_crossover_long` | `fast_period`, `slow_period` | `ema(fast) > ema(slow)` |
| `ema_crossover_short` | `fast_period`, `slow_period` | `ema(fast) < ema(slow)` |
| `price_above_sma` | `sma_period` | `close > sma(period)` |
| `price_below_sma` | `sma_period` | `close < sma(period)` |
| `rsi_below` / `rsi_above` | `rsi_period`, `rsi_threshold` | Wilder RSI comparison |
| `stop_loss_pct` | `stop_loss_pct` | Percentage stop-loss from entry price |
| `take_profit_pct` | `take_profit_pct` | Percentage take-profit from entry price |
| `risk_reward_ratio` | `risk_reward_ratio` | R:R multiple of SL distance |
| `min_volume` | `min_volume` | Minimum candle volume filter |
| `max_atr_pct` | `atr_period`, `max_atr_pct` | Max ATR as % of close |
| `exit_on_rsi_above` / `below` | `rsi_period`, `rsi_exit_threshold` | Exit signal on RSI threshold |

### Handling Unsupported or Subjective Rules

- **Subjective rules** (e.g., *"enter when momentum looks clean"*) without a deterministic `condition_kind` and exact parameters are recorded in `StrategyRunResult.unsupported_rules` with `mapping_status="unsupported"`. They are never approximated.
- **Missing parameters** are recorded in `StrategyRunResult.unresolved_parameters` and `RuleCodeMapping.missing_parameters` with `mapping_status="missing_parameters"`. Defaults are never silently filled.

## Market Data Validation & Look-Ahead Prevention

`MarketDataValidator` validates CSV/JSON OHLCV data for required columns (`timestamp`, `open`, `high`, `low`, `close`, `volume`), UTC timestamps, strict chronological order, duplicate timestamps, finite numeric values, and OHLC bounds (`high >= max(open, close)`, `low <= min(open, close)`).

At candle index `i`, the engine passes only `candles[:i + 1]` to indicator calculations and rule evaluators. Future candles (`candles[i + 1:]`) cannot influence any signal or indicator value at `i`.

## CLI Usage

```powershell
# Validate market data
trader-replication validate-market-data data\market\btcusdt_1h.csv --asset BTCUSDT --timeframe 1h

# Run deterministic strategy engine on approved rules
trader-replication run-strategy <VIDEO_ID> --market-data data\market\btcusdt_1h.csv --asset BTCUSDT --timeframe 1h
```
