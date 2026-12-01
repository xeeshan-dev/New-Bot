"""Typed configuration models and YAML/environment loader."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator


class ConfigurationError(RuntimeError):
    """Raised when configuration files are missing, malformed, or invalid."""


class PathsConfig(BaseModel):
    """Filesystem locations for pipeline data and artifacts."""

    data_dir: Path = Field(default=Path("data"))
    raw_dir: Path = Field(default=Path("data/raw"))
    interim_dir: Path = Field(default=Path("data/interim"))
    processed_dir: Path = Field(default=Path("data/processed"))
    market_dir: Path = Field(default=Path("data/market"))
    artifacts_dir: Path = Field(default=Path("artifacts"))
    reports_dir: Path = Field(default=Path("artifacts/reports"))
    evaluations_dir: Path = Field(default=Path("artifacts/model_evaluations"))
    catalog_db: Path = Field(default=Path("data/processed/catalog.sqlite"))


class LoggingConfig(BaseModel):
    """Structured logging configuration."""

    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    format: Literal["json", "text"] = "json"


class AppConfig(BaseModel):
    """Top-level application and safety settings."""

    project_name: str = "trader-replication"
    environment: Literal["research", "test"] = "research"
    research_domain: str = "cryptocurrency"
    live_trading_enabled: bool = False
    review_mode: Literal["cli_json"] = "cli_json"
    paths: PathsConfig = Field(default_factory=PathsConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    @field_validator("live_trading_enabled")
    @classmethod
    def _forbid_live_trading(cls, value: bool) -> bool:
        if value:
            raise ValueError("Live trading is strictly forbidden in this research project.")
        return value


class LocalASRFallbackConfig(BaseModel):
    """Optional CPU-compatible local ASR fallback settings."""

    provider: str = "faster_whisper"
    model_size: str = "small"
    compute_type: str = "int8"
    device: Literal["cpu"] = "cpu"
    enabled: bool = False


class OpenAIASRConfig(BaseModel):
    """OpenAI transcription adapter settings (non-secret)."""

    model: str = "whisper-1"
    response_format: Literal["verbose_json", "json"] = "verbose_json"
    temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    timeout_seconds: float = Field(default=120.0, gt=0.0)


class GoogleCloudSTTConfig(BaseModel):
    """Google Cloud Speech-to-Text adapter settings (non-secret)."""

    model: str = "latest_long"
    language_code: str = "ur-PK"
    alternative_language_codes: list[str] = Field(default_factory=lambda: ["en-US"])
    sample_rate_hertz: int = Field(default=16000, gt=0)
    audio_channel_count: int = Field(default=1, ge=1, le=2)
    encoding: str = "LINEAR16"
    enable_word_time_offsets: bool = True
    enable_automatic_punctuation: bool = True
    timeout_seconds: float = Field(default=120.0, gt=0.0)


class ASREvaluationConfig(BaseModel):
    """Configuration for reproducible ASR evaluation metrics."""

    timestamp_iou_threshold: float = Field(default=0.3, ge=0.0, le=1.0)
    critical_terms: list[str] = Field(
        default_factory=lambda: [
            "stop loss",
            "sl",
            "take profit",
            "tp",
            "entry",
            "exit",
            "long",
            "short",
            "breakout",
            "support",
            "resistance",
            "leverage",
            "spot",
            "futures",
        ]
    )


class ASRConfig(BaseModel):
    """Speech-to-text provider and evaluation settings."""

    primary_provider: str = "whisper_cloud"
    comparison_providers: list[str] = Field(
        default_factory=lambda: ["google_cloud_stt", "whisper_cloud"]
    )
    local_fallback: LocalASRFallbackConfig = Field(default_factory=LocalASRFallbackConfig)
    openai: OpenAIASRConfig = Field(default_factory=OpenAIASRConfig)
    google_cloud_stt: GoogleCloudSTTConfig = Field(default_factory=GoogleCloudSTTConfig)
    evaluation: ASREvaluationConfig = Field(default_factory=ASREvaluationConfig)
    languages: list[str] = Field(default_factory=lambda: ["ur", "en"])
    preserve_raw_transcript: bool = True
    separate_normalization: bool = True

    @field_validator("preserve_raw_transcript", "separate_normalization")
    @classmethod
    def _require_raw_preservation(cls, value: bool) -> bool:
        if not value:
            raise ValueError(
                "Raw ASR transcripts must always be preserved separately from normalized text."
            )
        return value

    @field_validator("comparison_providers")
    @classmethod
    def _require_non_empty_providers(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("At least one ASR provider must be configured.")
        return value


class OCRConfig(BaseModel):
    """Local OCR configuration."""

    provider: str = "rapidocr_onnx"
    device: Literal["cpu"] = "cpu"


class VisionLLMConfig(BaseModel):
    """Provider-agnostic multimodal chart observation settings."""

    provider: str | None = None
    model: str | None = None
    enabled: bool = False


class AlignmentConfig(BaseModel):
    """Timeline alignment parameters."""

    tolerance_seconds: float = Field(default=2.0, gt=0.0, le=30.0)


class ReviewConfig(BaseModel):
    """Human-in-the-loop review and approval gates."""

    mode: Literal["cli_json"] = "cli_json"
    preserve_original_outputs: bool = True
    require_human_approval_for_rules: bool = True

    @field_validator("preserve_original_outputs", "require_human_approval_for_rules")
    @classmethod
    def _enforce_review_gates(cls, value: bool) -> bool:
        if not value:
            raise ValueError("Human approval gates and original output preservation are mandatory.")
        return value


class ExtractionConfig(BaseModel):
    """OCR, vision, alignment, and human review configuration."""

    ocr: OCRConfig = Field(default_factory=OCRConfig)
    vision_llm: VisionLLMConfig = Field(default_factory=VisionLLMConfig)
    alignment: AlignmentConfig = Field(default_factory=AlignmentConfig)
    review: ReviewConfig = Field(default_factory=ReviewConfig)


class MarketDataConfig(BaseModel):
    """Configurable market data settings; never hardcodes exchange or futures assumptions."""

    domain: str = "cryptocurrency"
    provider: str = "configurable"
    exchange: str = "unknown"
    market_type: Literal["spot", "perpetual_futures", "unknown"] = "unknown"
    symbols: list[str] = Field(default_factory=list)
    timezone: str = "UTC"
    verify_from_videos_before_backtest: bool = True


class SplitConfig(BaseModel):
    """Chronological train/validation/test split ratios."""

    method: Literal["chronological"] = "chronological"
    development_ratio: float = Field(default=0.50, gt=0.0, lt=1.0)
    validation_ratio: float = Field(default=0.25, gt=0.0, lt=1.0)
    test_ratio: float = Field(default=0.25, gt=0.0, lt=1.0)

    @model_validator(mode="after")
    def _validate_ratio_sum(self) -> SplitConfig:
        total = self.development_ratio + self.validation_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Split ratios must sum to 1.0 (got {total:.6f}).")
        return self


class BacktestConfig(BaseModel):
    """Backtesting safety and split configuration."""

    live_trading_enabled: bool = False
    require_approved_strategy_only: bool = True
    prevent_lookahead: bool = True
    conservative_intrabar_ordering: bool = True
    splits: SplitConfig = Field(default_factory=SplitConfig)

    @field_validator("live_trading_enabled")
    @classmethod
    def _forbid_live_trading(cls, value: bool) -> bool:
        if value:
            raise ValueError("Live trading cannot be enabled in backtest configuration.")
        return value

    @field_validator("require_approved_strategy_only", "prevent_lookahead")
    @classmethod
    def _require_safety_flags(cls, value: bool) -> bool:
        if not value:
            raise ValueError("Approved-only rule gating and look-ahead prevention are mandatory.")
        return value


class AudioExtractionConfig(BaseModel):
    """Audio extraction settings for ASR and original preservation."""

    sample_rate_hz: int = Field(default=16000, gt=0)
    channels: int = Field(default=1, ge=1, le=2)
    format: Literal["wav"] = "wav"
    codec: str = "pcm_s16le"
    preserve_original_audio: bool = True


class FrameSamplingConfig(BaseModel):
    """Coarse frame sampling configuration."""

    interval_seconds: float = Field(default=5.0, gt=0.0, le=300.0)
    image_format: Literal["jpg", "png"] = "jpg"
    quality: int = Field(default=2, ge=1, le=31)


class DenseWindowConfig(BaseModel):
    """Dense frame-sampling window around a manually specified time range."""

    start_seconds: float = Field(ge=0.0, description="Window start relative to video start.")
    end_seconds: float = Field(gt=0.0, description="Window end relative to start.")
    interval_seconds: float = Field(
        default=1.0,
        gt=0.0,
        le=60.0,
        description="Sampling interval within the dense window.",
    )

    @model_validator(mode="after")
    def _validate_window_bounds(self) -> DenseWindowConfig:
        if self.end_seconds <= self.start_seconds:
            raise ValueError(
                f"end_seconds ({self.end_seconds}) must be greater than "
                f"start_seconds ({self.start_seconds})."
            )
        return self


class AcquisitionConfig(BaseModel):
    """Video acquisition settings (local first; yt-dlp strictly optional)."""

    allow_yt_dlp: bool = False


class MediaConfig(BaseModel):
    """FFmpeg/FFprobe media processing settings."""

    ffmpeg_bin: str = "ffmpeg"
    ffprobe_bin: str = "ffprobe"
    audio: AudioExtractionConfig = Field(default_factory=AudioExtractionConfig)
    frames: FrameSamplingConfig = Field(default_factory=FrameSamplingConfig)
    dense_windows: list[DenseWindowConfig] = Field(
        default_factory=list,
        description="Optional dense-sampling windows specified by the user (sorted by start).",
    )
    acquisition: AcquisitionConfig = Field(default_factory=AcquisitionConfig)


class Settings(BaseModel):
    """Validated aggregate settings for the entire pipeline."""

    project_root: Path
    config_dir: Path
    app: AppConfig
    asr: ASRConfig
    extraction: ExtractionConfig
    market_data: MarketDataConfig
    backtest: BacktestConfig
    media: MediaConfig = Field(default_factory=MediaConfig)

    def resolved_paths(self) -> dict[str, Path]:
        """Return project-root-resolved paths for all configured storage directories."""
        raw_paths = self.app.paths.model_dump()
        return {
            key: (path if path.is_absolute() else (self.project_root / path))
            for key, path in raw_paths.items()
        }


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigurationError(f"Required configuration file not found: {path}")
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Failed to parse YAML file {path}: {exc}") from exc
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ConfigurationError(f"Configuration file {path} must define a YAML mapping.")
    return loaded


def _apply_app_env_overrides(app_data: dict[str, Any]) -> dict[str, Any]:
    merged = dict(app_data)
    paths = dict(merged.get("paths") or {})
    logging_cfg = dict(merged.get("logging") or {})

    if env_val := os.getenv("TRADER_REP_ENV"):
        merged["environment"] = env_val
    if log_level := os.getenv("TRADER_REP_LOG_LEVEL"):
        logging_cfg["level"] = log_level.upper()
    if log_format := os.getenv("TRADER_REP_LOG_FORMAT"):
        logging_cfg["format"] = log_format.lower()

    if data_dir := os.getenv("TRADER_REP_DATA_DIR"):
        paths["data_dir"] = data_dir
    if artifacts_dir := os.getenv("TRADER_REP_ARTIFACTS_DIR"):
        paths["artifacts_dir"] = artifacts_dir
    if catalog_db := os.getenv("TRADER_REP_CATALOG_DB"):
        paths["catalog_db"] = catalog_db

    merged["paths"] = paths
    merged["logging"] = logging_cfg
    return merged


def load_settings(
    config_dir: Path | None = None,
    project_root: Path | None = None,
    load_dotenv_file: bool = True,
) -> Settings:
    """Load, merge, and validate YAML configurations and environment overrides."""
    root = (project_root or Path.cwd()).resolve()
    if load_dotenv_file:
        dotenv_path = root / ".env"
        if dotenv_path.exists():
            load_dotenv(dotenv_path=dotenv_path, override=False)

    env_config_dir = os.getenv("TRADER_REP_CONFIG_DIR")
    default_cfg = Path(env_config_dir) if env_config_dir else Path("configs")
    resolved_config_dir = config_dir or default_cfg
    if not resolved_config_dir.is_absolute():
        resolved_config_dir = (root / resolved_config_dir).resolve()

    if not resolved_config_dir.exists():
        raise ConfigurationError(f"Configuration directory does not exist: {resolved_config_dir}")

    app_data = _apply_app_env_overrides(_read_yaml(resolved_config_dir / "app.yaml"))
    asr_data = _read_yaml(resolved_config_dir / "asr.yaml")
    extraction_data = _read_yaml(resolved_config_dir / "extraction.yaml")
    market_data_raw = _read_yaml(resolved_config_dir / "market_data.yaml")
    backtest_data = _read_yaml(resolved_config_dir / "backtest.yaml")
    media_yaml = resolved_config_dir / "media.yaml"
    media_data = _read_yaml(media_yaml) if media_yaml.exists() else {}

    if provider := os.getenv("MARKET_DATA_PROVIDER"):
        market_data_raw["provider"] = provider

    try:
        return Settings(
            project_root=root,
            config_dir=resolved_config_dir,
            app=AppConfig.model_validate(app_data),
            asr=ASRConfig.model_validate(asr_data),
            extraction=ExtractionConfig.model_validate(extraction_data),
            market_data=MarketDataConfig.model_validate(market_data_raw),
            backtest=BacktestConfig.model_validate(backtest_data),
            media=MediaConfig.model_validate(media_data),
        )
    except ValidationError as exc:
        raise ConfigurationError(f"Invalid configuration: {exc}") from exc
