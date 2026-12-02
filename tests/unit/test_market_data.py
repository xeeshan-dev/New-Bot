"""Unit tests for OHLCV market data validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from trader_replication.market_data import (
    MarketDataValidationError,
    MarketDataValidator,
    detect_market_data_gaps,
    timeframe_to_seconds,
)


def _valid_rows() -> list[dict[str, object]]:
    return [
        {
            "timestamp": "2025-01-01T00:00:00Z",
            "open": 100.0,
            "high": 105.0,
            "low": 99.0,
            "close": 104.0,
            "volume": 500.0,
        },
        {
            "timestamp": "2025-01-01T01:00:00Z",
            "open": 104.0,
            "high": 108.0,
            "low": 103.0,
            "close": 107.0,
            "volume": 650.0,
        },
    ]


def test_validate_rows_success() -> None:
    series = MarketDataValidator.validate_rows(
        _valid_rows(),
        asset="BTCUSDT",
        timeframe="1h",
        exchange="configurable_ex",
        source="unit_test",
    )
    assert series.asset == "BTCUSDT"
    assert series.timeframe == "1h"
    assert series.exchange == "configurable_ex"
    assert len(series.candles) == 2


def test_missing_required_columns_rejected() -> None:
    rows = [{"timestamp": "2025-01-01T00:00:00Z", "open": 100.0, "close": 101.0}]
    with pytest.raises(MarketDataValidationError, match="Missing required OHLCV"):
        MarketDataValidator.validate_rows(rows, asset="BTCUSDT", timeframe="1h")


def test_duplicate_timestamp_rejected() -> None:
    rows = _valid_rows()
    rows[1]["timestamp"] = rows[0]["timestamp"]
    with pytest.raises(MarketDataValidationError, match="Duplicate candle timestamp"):
        MarketDataValidator.validate_rows(rows, asset="BTCUSDT", timeframe="1h")


def test_non_chronological_timestamps_rejected() -> None:
    rows = list(reversed(_valid_rows()))
    with pytest.raises(MarketDataValidationError, match="strictly chronological"):
        MarketDataValidator.validate_rows(rows, asset="BTCUSDT", timeframe="1h")


def test_invalid_ohlc_high_below_close_rejected() -> None:
    rows = _valid_rows()
    rows[0]["high"] = 101.0  # close is 104.0
    with pytest.raises(MarketDataValidationError, match="invalid OHLCV candle"):
        MarketDataValidator.validate_rows(rows, asset="BTCUSDT", timeframe="1h")


def test_nan_or_missing_value_rejected() -> None:
    rows = _valid_rows()
    rows[1]["close"] = float("nan")
    with pytest.raises(MarketDataValidationError, match="non-finite"):
        MarketDataValidator.validate_rows(rows, asset="BTCUSDT", timeframe="1h")


def test_load_csv_and_json(tmp_path: Path) -> None:
    csv_path = tmp_path / "candles.csv"
    csv_path.write_text(
        "timestamp,open,high,low,close,volume\n"
        "2025-01-01T00:00:00Z,100,105,99,104,500\n"
        "2025-01-01T01:00:00Z,104,108,103,107,650\n",
        encoding="utf-8",
    )
    csv_series = MarketDataValidator.load_file(csv_path, asset="ETHUSDT", timeframe="1h")
    assert len(csv_series.candles) == 2

    json_path = tmp_path / "candles.json"
    json_path.write_text(json.dumps({"candles": _valid_rows()}), encoding="utf-8")
    json_series = MarketDataValidator.load_file(json_path, asset="ETHUSDT", timeframe="1h")
    assert len(json_series.candles) == 2


def test_timestamp_formats_unix_sec_ms_iso_and_naive_policies() -> None:
    rows = [
        {"timestamp": 1735689600, "open": 100, "high": 101, "low": 99, "close": 100, "volume": 1},
        {
            "timestamp": 1735693200000,  # Unix milliseconds
            "open": 100,
            "high": 101,
            "low": 99,
            "close": 100,
            "volume": 1,
        },
        {
            "timestamp": "2025-01-01T02:00:00Z",
            "open": 100,
            "high": 101,
            "low": 99,
            "close": 100,
            "volume": 1,
        },
        {
            "timestamp": "2025-01-01T08:00:00+05:00",  # 03:00Z
            "open": 100,
            "high": 101,
            "low": 99,
            "close": 100,
            "volume": 1,
        },
        {
            "timestamp": "2025-01-01T04:00:00",  # naive -> UTC under default policy
            "open": 100,
            "high": 101,
            "low": 99,
            "close": 100,
            "volume": 1,
        },
    ]
    series = MarketDataValidator.validate_rows(rows, asset="BTCUSDT", timeframe="1h")
    assert [c.timestamp.hour for c in series.candles] == [0, 1, 2, 3, 4]

    # Reject naive timestamps when naive_timestamp_policy="reject"
    with pytest.raises(MarketDataValidationError, match="Naive timestamp"):
        MarketDataValidator.validate_rows(
            [rows[-1]],
            asset="BTCUSDT",
            timeframe="1h",
            naive_timestamp_policy="reject",
        )


def test_gap_detection_catches_single_and_multiple_missing_candles() -> None:
    # 1m candles: 10:00, 10:02 (1 missing), 10:05 (2 missing)
    rows = [
        {
            "timestamp": "2025-01-01T10:00:00Z",
            "open": 100, "high": 101, "low": 99, "close": 100, "volume": 1,
        },
        {
            "timestamp": "2025-01-01T10:02:00Z",
            "open": 100, "high": 101, "low": 99, "close": 100, "volume": 1,
        },
        {
            "timestamp": "2025-01-01T10:05:00Z",
            "open": 100, "high": 101, "low": 99, "close": 100, "volume": 1,
        },
    ]
    series = MarketDataValidator.validate_rows(rows, asset="BTCUSDT", timeframe="1m")
    gaps = detect_market_data_gaps(series.candles, "1m")
    assert len(gaps) == 2
    assert "1 missing 1m" in gaps[0]
    assert "2 missing 1m" in gaps[1]


def test_csv_numeric_timestamp_strings_seconds_and_milliseconds(tmp_path: Path) -> None:
    csv_sec = tmp_path / "sec.csv"
    csv_sec.write_text(
        "timestamp,open,high,low,close,volume\n"
        "1735689600,100,101,99,100,10\n"
        "1735693200,100,102,99,101,15\n",
        encoding="utf-8",
    )
    s_sec = MarketDataValidator.load_file(csv_sec, asset="BTCUSDT", timeframe="1h")
    assert s_sec.candles[0].timestamp.year == 2025
    assert s_sec.candles[0].timestamp.hour == 0
    assert s_sec.candles[1].timestamp.hour == 1

    csv_ms = tmp_path / "ms.csv"
    csv_ms.write_text(
        "timestamp,open,high,low,close,volume\n"
        "1735689600000,100,101,99,100,10\n"
        "1735693200000,100,102,99,101,15\n",
        encoding="utf-8",
    )
    s_ms = MarketDataValidator.load_csv(
        csv_ms, asset="BTCUSDT", timeframe="1h", timestamp_unit="milliseconds"
    )
    s_ms_auto = MarketDataValidator.load_file(
        csv_ms, asset="BTCUSDT", timeframe="1h", timestamp_unit="auto"
    )
    assert s_ms.candles[0].timestamp == s_sec.candles[0].timestamp
    assert s_ms.candles[1].timestamp == s_sec.candles[1].timestamp
    assert s_ms_auto.candles[0].timestamp == s_sec.candles[0].timestamp
    assert s_ms_auto.candles[1].timestamp == s_sec.candles[1].timestamp

    json_ms = tmp_path / "ms.json"
    json_ms.write_text(
        '[{"timestamp":"1735689600000","open":100,"high":101,"low":99,"close":100,"volume":10},'
        '{"timestamp":"1735693200000","open":100,"high":102,"low":99,"close":101,"volume":15}]',
        encoding="utf-8",
    )
    s_json = MarketDataValidator.load_json(json_ms, asset="BTCUSDT", timeframe="1h")
    assert s_json.candles[0].timestamp == s_sec.candles[0].timestamp
    assert s_json.candles[1].timestamp == s_sec.candles[1].timestamp


def test_timeframe_distinguishes_1m_from_monthly_1M() -> None:
    assert timeframe_to_seconds("1m") == 60.0
    assert timeframe_to_seconds("1M") is None


