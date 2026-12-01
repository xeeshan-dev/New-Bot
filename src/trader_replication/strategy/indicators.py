"""Causal (zero-look-ahead) technical indicator calculations.

Every function operates exclusively on the visible prefix ``candles[:t + 1]``
so future candles can never influence current or past indicator values.
Indicators are computed only when explicitly required by approved strategy rules.
"""

from __future__ import annotations

from collections.abc import Sequence

from trader_replication.schemas.strategy import MarketCandle


def compute_sma(closes: Sequence[float], period: int) -> float | None:
    """Simple moving average of the last ``period`` closes in ``closes``."""
    if period <= 0:
        raise ValueError(f"SMA period must be > 0 (got {period}).")
    if len(closes) < period:
        return None
    window = closes[-period:]
    return sum(window) / float(period)


def compute_ema(closes: Sequence[float], period: int) -> float | None:
    """Causal exponential moving average at the final element of ``closes``."""
    if period <= 0:
        raise ValueError(f"EMA period must be > 0 (got {period}).")
    if len(closes) < period:
        return None
    alpha = 2.0 / (period + 1.0)
    ema_val = sum(closes[:period]) / float(period)
    for price in closes[period:]:
        ema_val = alpha * price + (1.0 - alpha) * ema_val
    return ema_val


def compute_rsi(closes: Sequence[float], period: int) -> float | None:
    """Causal Wilder RSI at the final element of ``closes``."""
    if period <= 0:
        raise ValueError(f"RSI period must be > 0 (got {period}).")
    if len(closes) < period + 1:
        return None

    gains: list[float] = []
    losses: list[float] = []
    for i in range(1, len(closes)):
        delta = closes[i] - closes[i - 1]
        gains.append(max(delta, 0.0))
        losses.append(max(-delta, 0.0))

    avg_gain = sum(gains[:period]) / float(period)
    avg_loss = sum(losses[:period]) / float(period)

    for i in range(period, len(gains)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / float(period)
        avg_loss = (avg_loss * (period - 1) + losses[i]) / float(period)

    if avg_loss == 0.0:
        return 100.0 if avg_gain > 0.0 else 50.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def compute_atr(candles: Sequence[MarketCandle], period: int) -> float | None:
    """Causal Wilder Average True Range at the final candle of ``candles``."""
    if period <= 0:
        raise ValueError(f"ATR period must be > 0 (got {period}).")
    if len(candles) < period + 1:
        return None

    true_ranges: list[float] = []
    for i in range(1, len(candles)):
        cur = candles[i]
        prev_close = candles[i - 1].close
        tr = max(
            cur.high - cur.low,
            abs(cur.high - prev_close),
            abs(cur.low - prev_close),
        )
        true_ranges.append(tr)

    atr_val = sum(true_ranges[:period]) / float(period)
    for tr in true_ranges[period:]:
        atr_val = (atr_val * (period - 1) + tr) / float(period)
    return atr_val


def compute_prior_rolling_high(
    candles: Sequence[MarketCandle], lookback_period: int
) -> float | None:
    """Highest high over the ``lookback_period`` candles strictly prior to current."""
    if lookback_period <= 0:
        raise ValueError(f"lookback_period must be > 0 (got {lookback_period}).")
    if len(candles) < lookback_period + 1:
        return None
    prior_window = candles[-(lookback_period + 1) : -1]
    return max(c.high for c in prior_window)


def compute_prior_rolling_low(
    candles: Sequence[MarketCandle], lookback_period: int
) -> float | None:
    """Lowest low over the ``lookback_period`` candles strictly prior to current."""
    if lookback_period <= 0:
        raise ValueError(f"lookback_period must be > 0 (got {lookback_period}).")
    if len(candles) < lookback_period + 1:
        return None
    prior_window = candles[-(lookback_period + 1) : -1]
    return min(c.low for c in prior_window)
