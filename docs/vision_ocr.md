# Screen Observations, OCR, and Timeline

Milestone 3 adds timestamp-preserving dense frame sampling, CPU-compatible local OCR (`RapidOCR ONNX`), a provider-agnostic multimodal vision interface, and a unified evidence timeline service.

## Architecture & Separation Guarantees

1. **Raw OCR output is stored separately** from structured observations:
   - `data/processed/<video_id>/observations/<ocr_result_id>_raw.json` stores the verbatim provider output (`raw_provider_output`).
   - `data/processed/<video_id>/observations/<observation_id>.json` stores the typed `ScreenObservation` with `review_status: "unreviewed"`.
2. **Observations are never rules or trades:** OCR and vision adapters record only factual on-screen content and confidence scores. They never infer trading intent, emit `trade_event` records, or bypass human review gates.
3. **Paid vision APIs are opt-in and blocked by default:** `MultimodalVisionAdapter` refuses requests unless `allow_paid_api=True` and a configured client are explicitly supplied.

## Workflow

### 1. Coarse + Dense Frame Sampling

Configure coarse intervals (`frames.interval_seconds`) and optional dense windows in `configs/media.yaml`, or pass ad-hoc windows on the CLI:

```powershell
trader-replication process <VIDEO_ID> --dense-window 60.0:90.0:1.0
```

Dense sampling uses FFmpeg's `select='between(t,START,END)'` filter with `showinfo` and `-fps_mode vfr` so extracted frame timestamps remain locked to the original video clock.

### 2. Local OCR Analysis

Install the optional CPU-compatible vision dependencies when ready to run real OCR:

```powershell
pip install -e ".[vision]"
```

Run OCR across extracted frames:

```powershell
trader-replication observe <VIDEO_ID> --all
# or for one frame:
trader-replication observe <VIDEO_ID> --frame-id <FRAME_ID>
```

### 3. Evidence Timeline Assembly

Build a unified timeline associating catalog metadata, extracted frames, screen observations, and available transcript segments (`alignment.tolerance_seconds` from `configs/extraction.yaml`):

```powershell
trader-replication timeline <VIDEO_ID> --json --output data/processed/<VIDEO_ID>/timeline.json
```

---

## Known OCR Limitations

Automated OCR (`rapidocr_onnxruntime`) is a noisy first pass over video frames, not a ground-truth reader. Known failure modes include:

1. **Small chart labels and axis ticks:** TradingView/exchange price axes, indicator parameter badges, and tiny sub-panel numbers often fall below reliable character resolution or suffer JPEG/video compression blur.
2. **Overlapping annotations and dark/low-contrast themes:** Trendlines, order boxes, candlesticks, or cursor crosshairs frequently intersect text labels, causing dropped characters or misread digits (e.g., `6` vs `8`, missing decimals).
3. **Urdu / English mixed overlays and Nastaliq script:** RapidOCR ONNX defaults are optimized for Latin/CJK scripts; Urdu Nastaliq overlays or stylized video thumbnails are frequently missed or garbled, while Roman-Urdu overlays may be split incorrectly.
4. **Static UI chrome vs active chart state:** Sidebars, watchlists, or unrelated browser tabs can produce valid OCR text that does not describe the active trade setup.

Because of these limitations, all `ScreenObservation` records start as `review_status: "unreviewed"` and must be human-verified before later milestones use them for trade reconstruction or rule extraction.
