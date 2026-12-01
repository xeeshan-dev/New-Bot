# Backtesting & Performance Evaluation (Milestone 7)

## Overview

The backtesting engine evaluates deterministic strategy signals (`StrategyRunResult`) against validated historical OHLCV market data (`MarketDataSeries`) with realistic cost modeling, strict look-ahead prevention, and chronological dataset splits.

## Execution Model

- **Signal vs. Execution Timing**: Signals generated at candle `i` close are queued and executed at **candle `i + 1` open** (`execution_timing="next_candle_open"`). Same-bar close fills are disabled unless `allow_same_bar_close_fill=True` is explicitly set.
- **Stop-Loss & Take-Profit**: Evaluated on each bar after entry, including gap handling (if a bar opens beyond SL/TP, the fill occurs at the bar's open).
- **Conservative Intrabar Conflict Policy**: When both SL and TP fall within a single candle's `[low, high]` range, `conservative_stop_first` assumes the stop-loss was hit first.
- **Partial Exits**: Configured via `partial_exit_fraction`, closing a fraction of open quantity on an `exit` signal while keeping the remainder open.

## Cost & Market Type Assumptions

- Configurable `fee_bps`, `slippage_bps`, `spread_bps`, and `funding_rate_bps_per_interval` (`CostModelConfig`).
- `market_type` defaults to `"unknown"`. Funding costs and `leverage > 1.0` are disabled unless `market_type == "perpetual_futures"` is explicitly verified and configured.

## Performance Metrics & Splits

- Computes total/net return, win rate, profit factor, max drawdown, average win/loss, expectancy, exposure %, average holding duration, and per-candle Sharpe ratio (`risk_free_rate=0.0`, unannualized).
- Undefined metrics (e.g., `profit_factor` when there are 0 losing trades, `win_rate` when there are 0 closed trades) are safely returned as `null`/`None`.
- Dataset splits (`development`, `validation`, `test`) are strictly chronological with zero random shuffling.

## CLI Usage

```powershell
trader-replication backtest <VIDEO_ID> --market-data path\to\candles.csv --asset BTCUSDT --timeframe 1h
```
