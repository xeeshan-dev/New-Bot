# Architectural Decisions Log

## ADR-001: Milestone 0 Foundations and Provider Boundaries

- **Status:** Accepted
- **Market Scope:** Cryptocurrency is the initial research domain. Actual assets, exchange, and market type (`spot` vs. `perpetual_futures`) must be verified from source videos before implementing Milestones 6–8; market data providers remain configurable.
- **ASR Strategy:** Compare Google Cloud Speech-to-Text and Whisper behind a provider-agnostic interface. Use cloud adapters for practical transcription and retain `faster-whisper` (`small` / `int8`, CPU) as an optional local fallback with no GPU or large model downloads required during setup.
- **OCR & Multimodal Vision:** Prefer CPU-compatible local OCR (`rapidocr_onnx`) paired with a provider-agnostic multimodal vision interface.
- **Video Acquisition:** Start with user-provided local files in Milestone 1; `yt-dlp` is optional for authorized/permitted downloads and is not a Milestone 0 prerequisite.
- **Human Review:** Start with CLI-based JSON review artifacts preserving original model outputs and enforcing explicit rule approval before strategy compilation.
- **Packaging & Tooling:** Standard `pip` + `pyproject.toml` inside a local `.venv` (no `uv` or Poetry required).
- **Documentation Single Source of Truth:** `PROJECT_SPEC.md` is canonical; `prompts.md` serves strictly as an index into `PROJECT_SPEC.md`.
