"""Unit tests for structured logging and secret redaction."""

from __future__ import annotations

import json
import logging

import pytest

from trader_replication.logging import configure_logging


def test_json_logging_format_and_secret_redaction(capsys: pytest.CaptureFixture[str]) -> None:
    logger = configure_logging(
        level="INFO",
        log_format="json",
        logger_name="trader_replication.test_json",
    )
    logger.info(
        "provider_initialized",
        extra={
            "provider": "whisper_cloud",
            "api_key": "super-secret-value",
            "nested": {"token": "abc"},
        },
    )

    captured = capsys.readouterr().err.strip()
    payload = json.loads(captured)
    assert payload["level"] == "INFO"
    assert payload["message"] == "provider_initialized"
    assert payload["context"]["provider"] == "whisper_cloud"
    assert payload["context"]["api_key"] == "***REDACTED***"
    assert payload["context"]["nested"]["token"] == "***REDACTED***"


def test_reconfiguring_logger_does_not_duplicate_handlers() -> None:
    name = "trader_replication.test_dedup"
    configure_logging(level="INFO", log_format="text", logger_name=name)
    logger = configure_logging(level="DEBUG", log_format="json", logger_name=name)
    assert len(logger.handlers) == 1
    assert logger.level == logging.DEBUG
