"""Environment, configuration, and safety-invariant health checks."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from trader_replication import __version__
from trader_replication.config.settings import Settings


class CheckItem(BaseModel):
    """Single health check result."""

    name: str
    status: Literal["ok", "warn", "fail"]
    detail: str


class HealthCheckResult(BaseModel):
    """Aggregate Milestone 0 health report."""

    package_version: str
    python_version: str
    overall_status: Literal["healthy", "degraded", "unhealthy"]
    checks: list[CheckItem]


def _check_directory(name: str, path: Path) -> CheckItem:
    if path.exists() and path.is_dir():
        return CheckItem(name=name, status="ok", detail=str(path))
    return CheckItem(name=name, status="warn", detail=f"missing directory: {path}")


def _check_executable(name: str) -> CheckItem:
    resolved = shutil.which(name)
    if resolved:
        return CheckItem(name=f"binary:{name}", status="ok", detail=resolved)
    return CheckItem(
        name=f"binary:{name}",
        status="warn",
        detail=f"{name} not found on PATH (needed for Milestone 1 media processing)",
    )


def run_health_check(settings: Settings) -> HealthCheckResult:
    """Run startup diagnostics on Python runtime, paths, binaries, and safety invariants."""
    checks: list[CheckItem] = []

    py_ok = sys.version_info >= (3, 11)
    checks.append(
        CheckItem(
            name="python_version",
            status="ok" if py_ok else "fail",
            detail=sys.version.split()[0],
        )
    )

    live_disabled = (
        not settings.app.live_trading_enabled and not settings.backtest.live_trading_enabled
    )
    checks.append(
        CheckItem(
            name="safety:live_trading_disabled",
            status="ok" if live_disabled else "fail",
            detail="live_trading_enabled=false",
        )
    )

    checks.append(
        CheckItem(
            name="safety:human_approval_gate",
            status="ok"
            if (
                settings.extraction.review.require_human_approval_for_rules
                and settings.backtest.require_approved_strategy_only
            )
            else "fail",
            detail="require_approved_strategy_only=true",
        )
    )

    checks.append(
        CheckItem(
            name="safety:no_lookahead",
            status="ok" if settings.backtest.prevent_lookahead else "fail",
            detail="prevent_lookahead=true",
        )
    )

    resolved = settings.resolved_paths()
    dir_keys = (
        "data_dir",
        "raw_dir",
        "interim_dir",
        "processed_dir",
        "market_dir",
        "artifacts_dir",
    )
    for key in dir_keys:
        checks.append(_check_directory(f"path:{key}", resolved[key]))

    checks.append(_check_executable("ffmpeg"))
    checks.append(_check_executable("ffprobe"))

    statuses = {c.status for c in checks}
    if "fail" in statuses:
        overall: Literal["healthy", "degraded", "unhealthy"] = "unhealthy"
    elif "warn" in statuses:
        overall = "degraded"
    else:
        overall = "healthy"

    return HealthCheckResult(
        package_version=__version__,
        python_version=sys.version.split()[0],
        overall_status=overall,
        checks=checks,
    )
