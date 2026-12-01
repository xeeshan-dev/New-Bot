"""RapidOCR ONNX adapter for CPU-compatible frame text extraction.

``rapidocr-onnxruntime`` is an optional dependency (``pip install
trader-replication[vision]``).  Importing this module when the package is absent
will NOT raise an error; the error is deferred to the first ``analyze_frame``
call so that the rest of the pipeline can still be imported and tested without
the vision extra installed.

Separation principle: raw OCR output is preserved verbatim in
``OCRResult.raw_provider_output``.  The adapter never infers trading intent
from recognised text - that is a later pipeline stage requiring human approval.
"""

from __future__ import annotations

import hashlib
import importlib
from pathlib import Path
from typing import Any

from trader_replication.logging import get_logger
from trader_replication.schemas.vision import (
    BoundingBox,
    LegibilityStatus,
    OCRResult,
    OCRTextRegion,
    ScreenObservation,
)
from trader_replication.vision.base import (
    FrameAnalyzer,
    VisionDependencyError,
    VisionError,
    VisionProviderError,
)

logger = get_logger("trader_replication.vision.ocr")

_PARTIAL_THRESHOLD = 0.5
_UNKNOWN_THRESHOLD = 0.3


def _legibility(confidence: float) -> LegibilityStatus:
    if confidence >= _PARTIAL_THRESHOLD:
        return "clear"
    if confidence >= _UNKNOWN_THRESHOLD:
        return "partial"
    return "unknown"


def _parse_rapidocr_result(raw: list[Any]) -> list[OCRTextRegion]:
    """Convert RapidOCR's native list-of-boxes format into structured regions.

    RapidOCR returns a list of ``[box, text, confidence]`` or
    ``[box, (text, confidence)]`` entries where ``box`` contains four ``[x, y]``
    corner points.  All entries are retained so raw results remain auditable.
    """
    regions: list[OCRTextRegion] = []
    if not raw:
        return regions

    for item in raw:
        try:
            if len(item) >= 3 and not isinstance(item[1], (list, tuple)):
                box_points = item[0]
                text = str(item[1])
                confidence = float(item[2])
            else:
                box_points, text_pair = item[0], item[1]
                text = str(text_pair[0])
                confidence = float(text_pair[1])
        except (IndexError, TypeError, ValueError):
            logger.warning("rapidocr_malformed_region", extra={"item": repr(item)[:200]})
            continue

        bbox: BoundingBox | None = None
        try:
            xs = [float(pt[0]) for pt in box_points]
            ys = [float(pt[1]) for pt in box_points]
            bbox = BoundingBox(
                x0=max(0.0, min(xs)),
                y0=max(0.0, min(ys)),
                x1=max(0.0, max(xs)),
                y1=max(0.0, max(ys)),
            )
        except (TypeError, ValueError, IndexError):
            bbox = None

        clamped_conf = max(0.0, min(1.0, confidence))
        regions.append(
            OCRTextRegion(
                text=text.strip(),
                raw_text=text,
                confidence=clamped_conf,
                bounding_box=bbox,
                legibility=_legibility(clamped_conf),
            )
        )
    return regions


class RapidOCRAdapter(FrameAnalyzer):
    """CPU-compatible OCR adapter using ``rapidocr-onnxruntime``.

    Parameters
    ----------
    min_confidence:
        Regions below this score are still recorded in ``OCRResult.regions``
        (preserving raw output) but excluded from ``full_text`` and
        ``ScreenObservation.ocr_text``.
    engine:
        Optional pre-built OCR callable for dependency injection in tests.
    """

    def __init__(self, *, min_confidence: float = 0.0, engine: Any = None) -> None:
        self._min_confidence = max(0.0, min(1.0, min_confidence))
        self._engine: Any | None = engine
        self._ocr_cache: dict[str, OCRResult] = {}

    def _get_engine(self) -> Any:
        """Return (and cache) the RapidOCR engine, raising if not installed."""
        if self._engine is not None:
            return self._engine
        try:
            rapidocr_mod = importlib.import_module("rapidocr_onnxruntime")
        except ModuleNotFoundError as exc:
            raise VisionDependencyError(
                "rapidocr-onnxruntime is not installed. "
                "Install it with: pip install 'trader-replication[vision]'"
            ) from exc
        self._engine = rapidocr_mod.RapidOCR()
        return self._engine

    def analyze_frame_with_ocr_result(
        self,
        frame_path: Path,
        video_id: str,
        timestamp_seconds: float,
        frame_id: str | None = None,
    ) -> tuple[ScreenObservation, OCRResult]:
        """Run OCR on a single frame and return both observation and raw OCRResult."""
        if not frame_path.exists():
            raise VisionError(f"Frame image not found: {frame_path}")

        engine = self._get_engine()

        try:
            engine_out = engine(str(frame_path))
            raw_pairs = engine_out[0] if isinstance(engine_out, tuple) else engine_out
            raw_result = list(raw_pairs) if raw_pairs else []
        except Exception as exc:
            raise VisionProviderError(f"RapidOCR inference failed: {exc}") from exc

        regions = _parse_rapidocr_result(raw_result)
        kept_texts = [
            r.text for r in regions if r.text and r.confidence >= self._min_confidence
        ]
        full_text = " ".join(kept_texts)

        id_seed = f"{video_id}:{frame_id or f'{timestamp_seconds:.6f}'}"
        ocr_id = "ocr_" + hashlib.sha1(id_seed.encode()).hexdigest()[:12]
        obs_id = "obs_" + hashlib.sha1((id_seed + "_obs").encode()).hexdigest()[:12]

        ocr_result = OCRResult(
            ocr_result_id=ocr_id,
            frame_id=frame_id or f"{video_id}_t{timestamp_seconds:.3f}",
            video_id=video_id,
            timestamp_seconds=timestamp_seconds,
            raw_provider_output=raw_result,
            regions=regions,
            full_text=full_text,
            provider=self.provider_name(),
            ocr_params={"min_confidence": self._min_confidence},
        )
        self._ocr_cache[ocr_id] = ocr_result

        notes: list[str] = []
        if any(r.legibility == "unknown" for r in regions):
            notes.append("Contains low-confidence OCR regions; verify against source frame.")

        logger.debug(
            "ocr_analysis_complete",
            extra={
                "video_id": video_id,
                "timestamp_seconds": timestamp_seconds,
                "region_count": len(regions),
                "ocr_result_id": ocr_id,
            },
        )

        observation = ScreenObservation(
            observation_id=obs_id,
            video_id=video_id,
            timestamp_seconds=timestamp_seconds,
            frame_id=frame_id,
            frame_path=str(frame_path),
            ocr_text=kept_texts,
            notes=notes,
            provider=self.provider_name(),
            ocr_result_id=ocr_id,
        )
        return observation, ocr_result

    def analyze_frame(
        self,
        frame_path: Path,
        video_id: str,
        timestamp_seconds: float,
        frame_id: str | None = None,
    ) -> ScreenObservation:
        """Run OCR on a single frame and return a factual ScreenObservation."""
        observation, _ = self.analyze_frame_with_ocr_result(
            frame_path,
            video_id=video_id,
            timestamp_seconds=timestamp_seconds,
            frame_id=frame_id,
        )
        return observation

    def provider_name(self) -> str:
        return "rapidocr_onnx"

    def provider_config(self) -> dict[str, object]:
        try:
            version = importlib.import_module("rapidocr_onnxruntime").__version__
        except (ModuleNotFoundError, AttributeError):
            version = "unknown"
        return {
            "provider": self.provider_name(),
            "min_confidence": self._min_confidence,
            "version": version,
        }

    @property
    def ocr_result_store(self) -> dict[str, OCRResult]:
        """Return cached OCRResult objects keyed by ocr_result_id."""
        return dict(self._ocr_cache)
