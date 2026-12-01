"""Reproducible ASR evaluation metrics: WER, CER, trading terms, numbers, negation, timestamps."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence

from trader_replication.schemas.transcription import (
    AccuracyMetric,
    ErrorRateBreakdown,
    ReferenceSegment,
    TimestampQualityMetrics,
    TranscriptSegment,
)
from trader_replication.transcription.normalization import EvaluationNormalizer

_NUMBER_RE = re.compile(r"(?<!\w)\d+(?:\.\d+)?%?(?!\w)")

DEFAULT_NEGATION_MARKERS: tuple[str, ...] = (
    "no",
    "not",
    "never",
    "none",
    "dont",
    "don't",
    "didnt",
    "didn't",
    "wont",
    "won't",
    "cant",
    "can't",
    "cannot",
    "shouldnt",
    "shouldn't",
    "avoid",
    "nahi",
    "nahin",
    "naheen",
    "mat",
    "na",
    "baghair",
    "نہیں",
    "نہ",
    "مت",
    "بغیر",
)


def _levenshtein_counts(ref: Sequence[str], hyp: Sequence[str]) -> tuple[int, int, int]:
    """Compute minimum-edit-distance (substitutions, deletions, insertions)."""
    n = len(ref)
    m = len(hyp)
    # dp[i][j] = (total_cost, substitutions, deletions, insertions)
    dp: list[list[tuple[int, int, int, int]]] = [
        [(0, 0, 0, 0) for _ in range(m + 1)] for _ in range(n + 1)
    ]
    for i in range(1, n + 1):
        dp[i][0] = (i, 0, i, 0)
    for j in range(1, m + 1):
        dp[0][j] = (j, 0, 0, j)

    for i in range(1, n + 1):
        r_tok = ref[i - 1]
        for j in range(1, m + 1):
            h_tok = hyp[j - 1]
            if r_tok == h_tok:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                sub = dp[i - 1][j - 1]
                dele = dp[i - 1][j]
                ins = dp[i][j - 1]
                candidates = (
                    (sub[0] + 1, sub[1] + 1, sub[2], sub[3]),
                    (dele[0] + 1, dele[1], dele[2] + 1, dele[3]),
                    (ins[0] + 1, ins[1], ins[2], ins[3] + 1),
                )
                dp[i][j] = min(candidates, key=lambda x: x[0])

    _, subs, dels, ins_c = dp[n][m]
    return subs, dels, ins_c


def compute_wer(
    reference_text: str,
    hypothesis_text: str,
    normalizer: EvaluationNormalizer | None = None,
) -> ErrorRateBreakdown:
    """Compute Word Error Rate on normalized word tokens."""
    norm = normalizer or EvaluationNormalizer()
    ref_tokens = norm.tokenize_words(reference_text)
    hyp_tokens = norm.tokenize_words(hypothesis_text)
    subs, dels, ins_c = _levenshtein_counts(ref_tokens, hyp_tokens)
    rate = (subs + dels + ins_c) / len(ref_tokens) if ref_tokens else None
    return ErrorRateBreakdown(
        rate=round(rate, 6) if rate is not None else None,
        substitutions=subs,
        deletions=dels,
        insertions=ins_c,
        reference_count=len(ref_tokens),
        hypothesis_count=len(hyp_tokens),
    )


def compute_cer(
    reference_text: str,
    hypothesis_text: str,
    normalizer: EvaluationNormalizer | None = None,
) -> ErrorRateBreakdown:
    """Compute Character Error Rate on normalized character sequences."""
    norm = normalizer or EvaluationNormalizer()
    ref_chars = norm.tokenize_chars(reference_text)
    hyp_chars = norm.tokenize_chars(hypothesis_text)
    subs, dels, ins_c = _levenshtein_counts(ref_chars, hyp_chars)
    rate = (subs + dels + ins_c) / len(ref_chars) if ref_chars else None
    return ErrorRateBreakdown(
        rate=round(rate, 6) if rate is not None else None,
        substitutions=subs,
        deletions=dels,
        insertions=ins_c,
        reference_count=len(ref_chars),
        hypothesis_count=len(hyp_chars),
    )


def _count_term_occurrences(normalized_text: str, term: str) -> int:
    if not normalized_text or not term:
        return 0
    pattern = re.compile(rf"(?<!\w){re.escape(term)}(?!\w)")
    return len(pattern.findall(normalized_text))


def _multiset_accuracy(expected: list[str], observed: list[str]) -> AccuracyMetric:
    exp_counter = Counter(expected)
    obs_counter = Counter(observed)
    matched: list[str] = []
    missed: list[str] = []

    for item in expected:
        if obs_counter[item] > 0:
            matched.append(item)
            obs_counter[item] -= 1
        else:
            missed.append(item)

    exp_total = sum(exp_counter.values())
    obs_total = len(observed)
    acc = round(len(matched) / exp_total, 6) if exp_total > 0 else None
    return AccuracyMetric(
        accuracy=acc,
        matched_count=len(matched),
        expected_count=exp_total,
        hypothesis_count=obs_total,
        expected_items=expected,
        matched_items=matched,
        missed_items=missed,
    )


def compute_trading_term_accuracy(
    reference_segments: Sequence[ReferenceSegment],
    hypothesis_text: str,
    critical_terms: Sequence[str],
    normalizer: EvaluationNormalizer | None = None,
) -> AccuracyMetric:
    """Measure recall of domain-critical trading terms against the reference transcript."""
    norm = normalizer or EvaluationNormalizer()
    ref_full_norm = norm.normalize_text(" ".join(seg.text for seg in reference_segments))
    hyp_norm = norm.normalize_text(hypothesis_text)

    normalized_glossary = sorted(
        {norm.normalize_text(term) for term in critical_terms if norm.normalize_text(term)},
        key=len,
        reverse=True,
    )

    explicit_terms: list[str] = []
    for seg in reference_segments:
        for term in seg.critical_terms:
            norm_term = norm.normalize_text(term)
            if norm_term:
                explicit_terms.append(norm_term)

    expected_terms: list[str] = list(explicit_terms)
    explicit_set = set(explicit_terms)
    for term in normalized_glossary:
        if term in explicit_set:
            continue
        count = _count_term_occurrences(ref_full_norm, term)
        expected_terms.extend([term] * count)

    candidate_vocab = sorted(set(expected_terms) | set(normalized_glossary), key=len, reverse=True)
    observed_terms: list[str] = []
    for term in candidate_vocab:
        hyp_count = _count_term_occurrences(hyp_norm, term)
        observed_terms.extend([term] * hyp_count)

    return _multiset_accuracy(expected_terms, observed_terms)


def compute_numeric_accuracy(
    reference_segments: Sequence[ReferenceSegment],
    hypothesis_text: str,
    normalizer: EvaluationNormalizer | None = None,
) -> AccuracyMetric:
    """Measure recall of prices, percentages, and numeric parameters."""
    norm = normalizer or EvaluationNormalizer()
    expected_nums: list[str] = []
    for seg in reference_segments:
        if seg.numbers:
            for num in seg.numbers:
                norm_num = norm.normalize_text(num)
                matches = _NUMBER_RE.findall(norm_num)
                expected_nums.extend(matches or ([norm_num] if norm_num else []))
        else:
            expected_nums.extend(_NUMBER_RE.findall(norm.normalize_text(seg.text)))

    hyp_norm = norm.normalize_text(hypothesis_text)
    observed_nums = _NUMBER_RE.findall(hyp_norm)
    return _multiset_accuracy(expected_nums, observed_nums)


def compute_negation_accuracy(
    reference_segments: Sequence[ReferenceSegment],
    hypothesis_text: str,
    normalizer: EvaluationNormalizer | None = None,
    negation_markers: Sequence[str] = DEFAULT_NEGATION_MARKERS,
) -> AccuracyMetric:
    """Measure preservation of Urdu and English negation cues."""
    norm = normalizer or EvaluationNormalizer()
    normalized_markers = sorted(
        {norm.normalize_text(m) for m in negation_markers if norm.normalize_text(m)}
    )

    expected_cues: list[str] = []
    for seg in reference_segments:
        seg_norm = norm.normalize_text(seg.text)
        found: list[str] = []
        for marker in normalized_markers:
            cnt = _count_term_occurrences(seg_norm, marker)
            found.extend([marker] * cnt)
        if seg.has_negation is True and not found:
            expected_cues.append("negation_annotated")
        elif seg.has_negation is False:
            continue
        else:
            expected_cues.extend(found)

    hyp_norm = norm.normalize_text(hypothesis_text)
    observed_cues: list[str] = []
    for marker in normalized_markers:
        cnt = _count_term_occurrences(hyp_norm, marker)
        observed_cues.extend([marker] * cnt)

    return _multiset_accuracy(expected_cues, observed_cues)


def _merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    valid = sorted((s, e) for s, e in intervals if e > s)
    if not valid:
        return []
    merged: list[tuple[float, float]] = [valid[0]]
    for start, end in valid[1:]:
        prev_s, prev_e = merged[-1]
        if start <= prev_e:
            merged[-1] = (prev_s, max(prev_e, end))
        else:
            merged.append((start, end))
    return merged


def _interval_intersection(a: tuple[float, float], b: tuple[float, float]) -> float:
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def compute_timestamp_quality(
    reference_segments: Sequence[ReferenceSegment],
    hypothesis_segments: Sequence[TranscriptSegment],
    *,
    iou_threshold: float = 0.3,
) -> TimestampQualityMetrics:
    """Evaluate timestamp sanity and boundary alignment against timed reference segments."""
    non_negative = all(
        seg.start_seconds >= 0.0 and seg.end_seconds >= seg.start_seconds
        for seg in hypothesis_segments
    )
    monotonic = all(
        hypothesis_segments[i].start_seconds >= hypothesis_segments[i - 1].start_seconds
        for i in range(1, len(hypothesis_segments))
    )

    timed_refs = [
        seg
        for seg in reference_segments
        if seg.start_seconds is not None and seg.end_seconds is not None
    ]
    if not timed_refs or len(timed_refs) != len(reference_segments):
        return TimestampQualityMetrics(
            applicable=False,
            reason="Reference transcript lacks complete start/end timestamps.",
            monotonic_timestamps=monotonic,
            non_negative_timestamps=non_negative,
            segment_count_hypothesis=len(hypothesis_segments),
            segment_count_reference=len(reference_segments),
        )

    if not hypothesis_segments:
        return TimestampQualityMetrics(
            applicable=True,
            reason="Provider returned zero timestamped segments.",
            monotonic_timestamps=monotonic,
            non_negative_timestamps=non_negative,
            segment_count_hypothesis=0,
            segment_count_reference=len(timed_refs),
            matched_segment_count=0,
            reference_coverage_ratio=0.0,
        )

    ref_intervals = [
        (float(seg.start_seconds), float(seg.end_seconds))
        for seg in timed_refs
        if seg.start_seconds is not None and seg.end_seconds is not None
    ]
    hyp_intervals = [(seg.start_seconds, seg.end_seconds) for seg in hypothesis_segments]

    merged_ref = _merge_intervals(ref_intervals)
    merged_hyp = _merge_intervals(hyp_intervals)
    total_ref_dur = sum(e - s for s, e in merged_ref)

    coverage_ratio: float | None = None
    if total_ref_dur > 0.0:
        covered = sum(_interval_intersection(r, h) for r in merged_ref for h in merged_hyp)
        coverage_ratio = round(min(1.0, covered / total_ref_dur), 6)

    start_errors: list[float] = []
    end_errors: list[float] = []
    for r_start, r_end in ref_intervals:
        best_iou = 0.0
        best_hyp: tuple[float, float] | None = None
        for h_start, h_end in hyp_intervals:
            inter = _interval_intersection((r_start, r_end), (h_start, h_end))
            union = max(r_end, h_end) - min(r_start, h_start)
            iou = (inter / union) if union > 0 else (1.0 if r_start == h_start else 0.0)
            if iou > best_iou:
                best_iou = iou
                best_hyp = (h_start, h_end)
        if best_hyp is not None and best_iou >= iou_threshold:
            start_errors.append(abs(best_hyp[0] - r_start))
            end_errors.append(abs(best_hyp[1] - r_end))

    mean_start = round(sum(start_errors) / len(start_errors), 6) if start_errors else None
    mean_end = round(sum(end_errors) / len(end_errors), 6) if end_errors else None
    max_err = (
        round(max([*start_errors, *end_errors]), 6)
        if (start_errors or end_errors)
        else None
    )

    return TimestampQualityMetrics(
        applicable=True,
        monotonic_timestamps=monotonic,
        non_negative_timestamps=non_negative,
        segment_count_hypothesis=len(hypothesis_segments),
        segment_count_reference=len(timed_refs),
        matched_segment_count=len(start_errors),
        reference_coverage_ratio=coverage_ratio,
        mean_abs_start_error_seconds=mean_start,
        mean_abs_end_error_seconds=mean_end,
        max_boundary_error_seconds=max_err,
    )
