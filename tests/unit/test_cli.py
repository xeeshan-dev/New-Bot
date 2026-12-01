"""Unit tests for CLI commands and startup health check."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from trader_replication import __version__
from trader_replication.cli import app

REPO_ROOT = Path(__file__).resolve().parents[2]
runner = CliRunner()


def test_cli_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == __version__


def test_cli_health_json() -> None:
    result = runner.invoke(
        app,
        [
            "health",
            "--project-root",
            str(REPO_ROOT),
            "--config-dir",
            str(REPO_ROOT / "configs"),
            "--json",
        ],
    )
    assert result.exit_code == 0
    report = json.loads(result.stdout)
    assert report["package_version"] == __version__
    assert report["overall_status"] in {"healthy", "degraded"}

    checks = {item["name"]: item for item in report["checks"]}
    assert checks["safety:live_trading_disabled"]["status"] == "ok"
    assert checks["safety:human_approval_gate"]["status"] == "ok"
    assert checks["safety:no_lookahead"]["status"] == "ok"
    assert checks["python_version"]["status"] == "ok"


def test_cli_show_config() -> None:
    result = runner.invoke(
        app,
        [
            "show-config",
            "--project-root",
            str(REPO_ROOT),
            "--config-dir",
            str(REPO_ROOT / "configs"),
        ],
    )
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["app"]["live_trading_enabled"] is False
    assert payload["market_data"]["domain"] == "cryptocurrency"


def test_cli_health_fails_on_missing_config_dir(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        [
            "health",
            "--project-root",
            str(tmp_path),
            "--config-dir",
            str(tmp_path / "does_not_exist"),
        ],
    )
    assert result.exit_code == 2
