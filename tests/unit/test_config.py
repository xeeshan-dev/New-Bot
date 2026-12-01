"""Unit tests for configuration loading, overrides, and safety invariants."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml

from trader_replication.config import ConfigurationError, load_settings

REPO_ROOT = Path(__file__).resolve().parents[2]


def _copy_configs(tmp_path: Path) -> Path:
    dest = tmp_path / "configs"
    shutil.copytree(REPO_ROOT / "configs", dest)
    return dest


def test_load_default_settings() -> None:
    settings = load_settings(project_root=REPO_ROOT, load_dotenv_file=False)
    assert settings.app.live_trading_enabled is False
    assert settings.app.research_domain == "cryptocurrency"
    assert settings.asr.preserve_raw_transcript is True
    assert settings.asr.comparison_providers == ["google_cloud_stt", "whisper_cloud"]
    assert settings.asr.local_fallback.provider == "faster_whisper"
    assert settings.asr.local_fallback.model_size == "small"
    assert settings.asr.local_fallback.compute_type == "int8"
    assert settings.extraction.ocr.provider == "rapidocr_onnx"
    assert settings.market_data.exchange == "unknown"
    assert settings.market_data.market_type == "unknown"
    assert settings.backtest.prevent_lookahead is True
    assert settings.backtest.require_approved_strategy_only is True


def test_env_overrides_apply(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRADER_REP_LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("TRADER_REP_LOG_FORMAT", "text")
    monkeypatch.setenv("MARKET_DATA_PROVIDER", "ccxt_readonly")

    settings = load_settings(project_root=REPO_ROOT, load_dotenv_file=False)
    assert settings.app.logging.level == "DEBUG"
    assert settings.app.logging.format == "text"
    assert settings.market_data.provider == "ccxt_readonly"


@pytest.mark.parametrize(
    ("filename", "updates"),
    [
        ("app.yaml", {"live_trading_enabled": True}),
        ("backtest.yaml", {"live_trading_enabled": True}),
        ("backtest.yaml", {"prevent_lookahead": False}),
        ("backtest.yaml", {"require_approved_strategy_only": False}),
        ("asr.yaml", {"preserve_raw_transcript": False}),
        (
            "extraction.yaml",
            {
                "review": {
                    "mode": "cli_json",
                    "preserve_original_outputs": True,
                    "require_human_approval_for_rules": False,
                }
            },
        ),
    ],
)
def test_safety_invariants_reject_unsafe_config(
    tmp_path: Path, filename: str, updates: dict[str, object]
) -> None:
    cfg_dir = _copy_configs(tmp_path)
    target = cfg_dir / filename
    data = yaml.safe_load(target.read_text(encoding="utf-8"))
    data.update(updates)
    target.write_text(yaml.safe_dump(data), encoding="utf-8")

    with pytest.raises(ConfigurationError):
        load_settings(config_dir=cfg_dir, project_root=tmp_path, load_dotenv_file=False)


def test_split_ratios_must_sum_to_one(tmp_path: Path) -> None:
    cfg_dir = _copy_configs(tmp_path)
    target = cfg_dir / "backtest.yaml"
    data = yaml.safe_load(target.read_text(encoding="utf-8"))
    data["splits"] = {
        "method": "chronological",
        "development_ratio": 0.5,
        "validation_ratio": 0.4,
        "test_ratio": 0.4,
    }
    target.write_text(yaml.safe_dump(data), encoding="utf-8")

    with pytest.raises(ConfigurationError):
        load_settings(config_dir=cfg_dir, project_root=tmp_path, load_dotenv_file=False)


def test_missing_config_dir_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError):
        load_settings(
            config_dir=tmp_path / "missing",
            project_root=tmp_path,
            load_dotenv_file=False,
        )
