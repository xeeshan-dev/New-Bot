"""Documented text normalization rules for Urdu/Urdu-English ASR evaluation."""

from __future__ import annotations

import re
import unicodedata

from trader_replication.schemas.transcription import (
    NormalizationRulesSummary,
    TranscriptSegment,
)

# Canonicalize common Arabic/Urdu script variants and Eastern/Urdu digits to ASCII.
_CHAR_CANONICAL_MAP = str.maketrans(
    {
        "\u0643": "\u06a9",  # Arabic Kaf -> Urdu Keheh
        "\u064a": "\u06cc",  # Arabic Yeh -> Farsi/Urdu Yeh
        "\u0649": "\u06cc",  # Alef Maksura -> Farsi/Urdu Yeh
        "\u0626": "\u06cc",  # Yeh with Hamza above -> Farsi/Urdu Yeh
        "\u0647": "\u06c1",  # Arabic Heh -> Urdu Heh Goal (keeps U+06BE Doachashmee intact)
        "\u06c0": "\u06c1",  # Heh with Yeh above -> Heh Goal
        "\u06c2": "\u06c1",  # Heh Goal with Hamza -> Heh Goal
        "\u0623": "\u0627",  # Alef with Hamza above -> Alef
        "\u0625": "\u0627",  # Alef with Hamza below -> Alef
        "\u0671": "\u0627",  # Alef Wasla -> Alef
        "\u0624": "\u0648",  # Waw with Hamza -> Waw
        "\u06d2": "\u06d2",  # Bari Yeh preserved
        "\u06f0": "0",
        "\u06f1": "1",
        "\u06f2": "2",
        "\u06f3": "3",
        "\u06f4": "4",
        "\u06f5": "5",
        "\u06f6": "6",
        "\u06f7": "7",
        "\u06f8": "8",
        "\u06f9": "9",
        "\u0660": "0",
        "\u0661": "1",
        "\u0662": "2",
        "\u0663": "3",
        "\u0664": "4",
        "\u0665": "5",
        "\u0666": "6",
        "\u0667": "7",
        "\u0668": "8",
        "\u0669": "9",
    }
)

_DIACRITICS_RE = re.compile(r"[\u064b-\u065f\u0670\u06d6-\u06ed\u200c\u200d]")
_NUMERIC_COMMA_RE = re.compile(r"(?<=\d),(?=\d)")
_PROTECTED_DECIMAL_DOT = "\ue000"
_DECIMAL_DOT_RE = re.compile(r"(?<=\d)\.(?=\d)")


class EvaluationNormalizer:
    """Deterministic text normalizer for WER/CER/term evaluation only.

    Never mutates raw ASR transcripts.
    """

    def __init__(self, rules: NormalizationRulesSummary | None = None) -> None:
        self.rules = rules or NormalizationRulesSummary()

    def normalize_text(self, text: str) -> str:
        """Apply documented Unicode, script, case, and punctuation normalization."""
        out = unicodedata.normalize("NFKC", text)
        if self.rules.canonicalize_arabic_urdu_variants:
            out = out.translate(_CHAR_CANONICAL_MAP)
        if self.rules.strip_urdu_diacritics:
            out = _DIACRITICS_RE.sub("", out)
        if self.rules.lowercase_latin:
            out = out.lower()
        if self.rules.strip_punctuation_preserve_decimals:
            out = _NUMERIC_COMMA_RE.sub("", out)
            out = _DECIMAL_DOT_RE.sub(_PROTECTED_DECIMAL_DOT, out)
            cleaned_chars: list[str] = []
            for ch in out:
                if ch == _PROTECTED_DECIMAL_DOT or ch.isalnum() or ch.isspace():
                    cleaned_chars.append(ch)
                elif ch == "%":
                    cleaned_chars.append("%")
                else:
                    cleaned_chars.append(" ")
            out = "".join(cleaned_chars).replace(_PROTECTED_DECIMAL_DOT, ".")
        if self.rules.collapse_whitespace:
            out = " ".join(out.split())
        return out

    def tokenize_words(self, text: str) -> list[str]:
        """Normalize text and split into word tokens."""
        normalized = self.normalize_text(text)
        return normalized.split() if normalized else []

    def tokenize_chars(self, text: str) -> list[str]:
        """Normalize text and split into character tokens (single spaces retained)."""
        normalized = self.normalize_text(text)
        return list(normalized)


def safe_populate_segment_normalized(segment: TranscriptSegment) -> TranscriptSegment:
    """Populate text_normalized with non-destructive formatting cleanup only.

    Preserves text_raw verbatim and never alters words, numbers, or negations.
    """
    cleaned = " ".join(unicodedata.normalize("NFKC", segment.text_raw).split())
    return segment.model_copy(update={"text_normalized": cleaned})
