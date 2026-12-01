# ASR Evaluation Guide (Milestone 2)

This workflow compares Urdu / Urdu-English ASR providers reproducibly against a human-verified reference transcript without making unrequested or unconfirmed paid API calls.

## 1. Install Optional Provider Dependencies

Core installation (`pip install -e ".[dev]"`) does **not** require cloud SDKs, `faster-whisper`, or credentials.

Install only what you plan to evaluate:

```powershell
# Cloud adapters (OpenAI + Google Cloud Speech-to-Text)
pip install -e ".[asr-cloud]"

# Optional local CPU fallback (downloads model weights only when executed)
pip install -e ".[asr-local]"
```

Configure local credentials in `.env` (never commit `.env`):

- `OPENAI_API_KEY=...`
- `GOOGLE_APPLICATION_CREDENTIALS=C:\path\to\service-account.json`

## 2. Prepare a Representative Sample Clip

Choose a 30–90 second clip containing spoken Urdu, English trading terminology, numbers/prices, and negations (e.g., `"stop loss nahi lagana"` or `"entry mat lena"`). Never modify the original video; slice a separate evaluation clip with `ffmpeg`:

```powershell
ffmpeg -ss 00:02:10 -t 60 -i "path\to\original_video.mp4" -c copy "data\raw\eval_clip.mp4"
```

Ingest and process the clip into 16 kHz mono PCM WAV:

```powershell
trader-replication ingest "data\raw\eval_clip.mp4" --title "ASR Eval Clip 1" --source-type tutorial
trader-replication process <VIDEO_ID>
```

## 3. Manually Create the Reference Transcript

Generate a blank template linked to the clip's audio artifact and SHA-256:

```powershell
trader-replication init-reference-transcript --video-id <VIDEO_ID> --annotator "YourName"
```

Edit `data/processed/<VIDEO_ID>/reference_transcript.template.json` (save as `reference_transcript.verified.json`):

1. Listen segment-by-segment and add `start_seconds` / `end_seconds` (in seconds).
2. Transcribe verbatim:
   - Keep English trading terms in English when spoken in English (`stop loss`, `entry`, `breakout`, `RSI`).
   - Write Urdu words consistently in Urdu script or standard Roman Urdu matching the clip's convention.
   - Verify **every number, price, percentage, timeframe, and negation** carefully.
3. Optionally populate `critical_terms`, `numbers`, and `has_negation` on each segment for targeted error checks.
4. Change `"annotation_status"` from `"template"` to `"verified"`.

> **Important:** Evaluation rejects files still marked `"template"` or containing empty text.

## 4. Documented Evaluation Normalization Rules

Evaluation normalization (`EvaluationNormalizer`) is applied **only** when computing metrics and is written separately to `transcript_normalized.json`. Raw provider output (`text_raw`) is never modified.

Normalization steps:
1. Unicode `NFKC` normalization.
2. Arabic/Urdu variant canonicalization (`ك -> ک`, `ي/ى/ئ -> ی`, `ه/ۀ/ۂ -> ہ`, `أ/إ/ٱ -> ا`, and Urdu/Arabic numerals `۰-۹` / `٠-٩` -> ASCII `0-9`).
3. Stripping Arabic/Urdu diacritics and zero-width joiners (`U+064B..U+065F`, `U+0670`, `U+06D6..U+06ED`, `U+200C`, `U+200D`).
4. Lowercasing Latin characters.
5. Removing numeric grouping commas (`65,400` -> `65400`), preserving decimal points inside numbers (`1.5`), preserving `%`, and replacing other punctuation (including `۔`, `،`, `؟`) with spaces.
6. Collapsing repeated whitespace.

## 5. Run Explicit Opt-In Provider Evaluation

Paid cloud requests are blocked unless you explicitly pass `--confirm-paid-api` (or confirm interactively):

```powershell
trader-replication evaluate-asr `
  --video-id <VIDEO_ID> `
  --reference "data\processed\<VIDEO_ID>\reference_transcript.verified.json" `
  --provider google_cloud_stt `
  --provider whisper_cloud `
  --confirm-paid-api
```

Artifacts are saved separately under `artifacts/model_evaluations/<eval_run_id>/`:
- `providers/<provider>/provider_config.json` — sanitized non-secret configuration
- `providers/<provider>/raw_response.json` — verbatim provider payload
- `providers/<provider>/transcript_raw.json` — typed segments with `text_raw` preserved
- `providers/<provider>/transcript_normalized.json` — evaluation-normalized text and tokens
- `evaluation_report.json` and `evaluation_report.md` — WER, CER, trading-term accuracy, numeric accuracy, negation accuracy, and timestamp boundary quality
