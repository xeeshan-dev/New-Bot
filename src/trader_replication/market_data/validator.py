"""Strict OHLCV market data validation with zero silent imputation."""

from __future__ import annotations

import csv
import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from trader_replication.schemas.strategy import MarketCandle, MarketDataSeries

REQUIRED_OHLCV_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "open",
    "high",
    "low",
    "close",
    "volume",
)


class MarketDataValidationError(RuntimeError):
    """Raised when market data fails schema, ordering, or integrity checks."""


def _parse_timestamp(raw: Any) -> datetime:
    if isinstance(raw, datetime):
        dt = raw
    elif isinstance(raw, int | float) and not isinstance(raw, bool):
        if not math.isfinite(float(raw)):
            raise MarketDataValidationError(f"Non-finite numeric timestamp: {raw}")
        dt = datetime.fromtimestamp(float(raw), tz=UTC)
    elif isinstance(raw, str):
        text = raw.strip()
        if not text:
            raise MarketDataValidationError("Empty timestamp string.")
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(text)
        except ValueError as exc:
            raise MarketDataValidationError(f"Invalid ISO timestamp '{raw}': {exc}") from exc
    else:
        raise MarketDataValidationError(f"Unsupported timestamp value: {raw!r}")

    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _parse_finite_float(raw: Any, field_name: str, row_idx: int) -> float:
    if raw is None or isinstance(raw, bool):
        raise MarketDataValidationError(f"Row {row_idx}: missing '{field_name}' value.")
    if isinstance(raw, str) and not raw.strip():
        raise MarketDataValidationError(f"Row {row_idx}: empty '{field_name}' value.")
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise MarketDataValidationError(
            f"Row {row_idx}: non-numeric '{field_name}' value {raw!r}."
        ) from exc
    if not math.isfinite(val):
        raise MarketDataValidationError(
            f"Row {row_idx}: non-finite '{field_name}' value {raw!r}."
        )
    return val


class MarketDataValidator:
    """Validate OHLCV candles from rows, CSV, or JSON without modifying source data."""

    @staticmethod
    def validate_rows(
        rows: list[dict[str, Any]],
        *,
        asset: str,
        timeframe: str,
        exchange: str = "unknown",
        source: str = "configurable",
    ) -> MarketDataSeries:
        """Validate a sequence of OHLCV mapping rows into a MarketDataSeries."""
        if not asset.strip():
            raise MarketDataValidationError("asset must be non-empty.")
        if not timeframe.strip():
            raise MarketDataValidationError("timeframe must be non-empty.")
        if not rows:
            raise MarketDataValidationError("Market data contains zero candles.")

        first_keys = set(rows[0].keys())
        missing_cols = [c for c in REQUIRED_OHLCV_COLUMNS if c not in first_keys]
        if missing_cols:
            raise MarketDataValidationError(
                f"Missing required OHLCV column(s): {missing_cols}"
            )

        candles: list[MarketCandle] = []
        seen_timestamps: set[datetime] = set()
        prev_ts: datetime | None = None

        for idx, row in enumerate(rows):
            row_missing = [c for c in REQUIRED_OHLCV_COLUMNS if c not in row]
            if row_missing:
                raise MarketDataValidationError(
                    f"Row {idx}: missing required column(s): {row_missing}"
                )

            ts = _parse_timestamp(row["timestamp"])
            if ts in seen_timestamps:
                raise MarketDataValidationError(
                    f"Duplicate candle timestamp detected at row {idx}: {ts.isoformat()}"
                )
            if prev_ts is not None and ts <= prev_ts:
                raise MarketDataValidationError(
                    f"Candles are not strictly chronological at row {idx}: "
                    f"{ts.isoformat()} <= {prev_ts.isoformat()}"
                )
            seen_timestamps.add(ts)
            prev_ts = ts

            try:
                candle = MarketCandle(
                    timestamp=ts,
                    open=_parse_finite_float(row["open"], "open", idx),
                    high=_parse_finite_float(row["high"], "high", idx),
                    low=_parse_finite_float(row["low"], "low", idx),
                    close=_parse_finite_float(row["close"], "close", idx),
                    volume=_parse_finite_float(row["volume"], "volume", idx),
                )
            except ValidationError as exc:
                raise MarketDataValidationError(
                    f"Row {idx}: invalid OHLCV candle: {exc}"
                ) from exc

            candles.append(candle)

        return MarketDataSeries(
            asset=asset.strip(),
            timeframe=timeframe.strip(),
            exchange=exchange.strip() or "unknown",
            source=source.strip() or "configurable",
            candles=candles,
        )

    @classmethod
    def load_csv(
        cls,
        csv_path: Path,
        *,
        asset: str,
        timeframe: str,
        exchange: str = "unknown",
        source: str | None = None,
    ) -> MarketDataSeries:
        """Load and validate OHLCV candles from a CSV file."""
        if not csv_path.exists():
            raise MarketDataValidationError(f"Market data file not found: {csv_path}")

        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise MarketDataValidationError(f"CSV file has no header row: {csv_path}")
            missing_cols = [c for c in REQUIRED_OHLCV_COLUMNS if c not in reader.fieldnames]
            if missing_cols:
                raise MarketDataValidationError(
                    f"Missing required OHLCV column(s): {missing_cols}"
                )
            rows = list(reader)

        return cls.validate_rows(
            rows,
            asset=asset,
            timeframe=timeframe,
            exchange=exchange,
            source=source or str(csv_path),
        )

    @classmethod
    def load_json(
        cls,
        json_path: Path,
        *,
        asset: str,
        timeframe: str,
        exchange: str = "unknown",
        source: str | None = None,
    ) -> MarketDataSeries:
        """Load and validate OHLCV candles from a JSON list or {candles: [...]} file."""
        if not json_path.exists():
            raise MarketDataValidationError(f"Market data file not found: {json_path}")
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise MarketDataValidationError(f"Invalid JSON in {json_path}: {exc}") from exc

        if isinstance(payload, dict) and "candles" in payload:
            rows = payload["candles"]
        elif isinstance(payload, list):
            rows = payload
        else:
            raise MarketDataValidationError(
                "Market data JSON must be a list of candle objects or {'candles': [...]}."
            )

        if not isinstance(rows, list):
            raise MarketDataValidationError("Market data 'candles' field must be a list.")

        return cls.validate_rows(
            rows,
            asset=asset,
            timeframe=timeframe,
            exchange=exchange,
            source=source or str(json_path),
        )

    @classmethod
    def load_file(
        cls,
        path: Path,
        *,
        asset: str,
        timeframe: str,
        exchange: str = "unknown",
        source: str | None = None,
    ) -> MarketDataSeries:
        """Dispatch to CSV or JSON loader based on file extension."""
        suffix = path.suffix.lower()
        if suffix == ".csv":
            return cls.load_csv(
                path, asset=asset, timeframe=timeframe, exchange=exchange, source=source
            )
        if suffix == ".json":
            return cls.load_json(
                path, asset=asset, timeframe=timeframe, exchange=exchange, source=source
            )
        raise MarketDataValidationError(
            f"Unsupported market data format '{path.suffix}'. Supported: .csv, .json."
        )
