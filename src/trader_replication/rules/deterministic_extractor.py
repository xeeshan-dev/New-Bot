"""Deterministic, offline candidate strategy-rule extractor.

Extracts candidate rules from reviewed trade events and transcript segments
using keyword matching. Never invents indicator settings, timeframe, exchange,
asset, or risk parameters. Tags source_kind appropriately as explicit_statement,
repeated_observation, or inferred_hypothesis.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from typing import Any

from trader_replication.rules.base import RuleExtractor
from trader_replication.schemas.events import TradeEvent
from trader_replication.schemas.rules import (
    RuleCategory,
    RuleCondition,
    RuleEvidence,
    RuleExtractionRun,
    RuleKnowledgeBase,
    RuleSourceKind,
    StrategyRule,
)
from trader_replication.schemas.transcription import TranscriptSegment
from trader_replication.schemas.vision import ScreenObservation

_CATEGORY_PATTERNS: list[tuple[RuleCategory, tuple[str, ...]]] = [
    ("no_trade", ("no trade", "avoid", "do not trade", "skip")),
    ("stop_loss", ("stop loss", "stoploss", "sl at", "sl ")),
    ("take_profit", ("take profit", "target", "tp at", "tp ")),
    (
        "entry",
        ("entry", "enter", "buy signal", "sell signal", "go long", "go short", "open position"),
    ),
    ("setup", ("setup", "pattern", "breakout", "breakdown", "pullback", "retest")),
    (
        "indicators",
        ("ema", "sma", "rsi", "macd", "volume", "moving average", "bollinger", "atr", "indicator"),
    ),
    (
        "timeframe",
        ("timeframe", "time frame", "minute", "hourly", "daily", "weekly", "4h"),
    ),
    ("market_selection", ("market", "pair", "symbol", "asset", "crypto", "forex")),
    (
        "risk_management",
        ("risk", "risk management", "risk reward", "risk per trade", "account risk"),
    ),
    (
        "position_sizing",
        ("position size", "lot size", "quantity", "leverage", "margin"),
    ),
    (
        "trade_management",
        ("breakeven", "trail", "trailing stop", "scale in", "scale out", "partial"),
    ),
    ("filter", ("filter", "condition", "only when", "do not trade when", "avoid when")),
]

_EXPLICIT_CUES = ("always", "never", "rule", "must", "should", "i use", "i always", "my rule")
_OBSERVATION_CUES = ("i usually", "most of the time", "often", "typically", "generally")


def _det_id(prefix: str, seed: str) -> str:
    return f"{prefix}_" + hashlib.sha1(seed.encode("utf-8")).hexdigest()[:12]


def _has_any(text_lower: str, phrases: tuple[str, ...]) -> bool:
    return any(re.search(rf"\b{re.escape(p.strip())}\b", text_lower) for p in phrases)


def _detect_category(text_lower: str) -> RuleCategory | None:
    for cat, cues in _CATEGORY_PATTERNS:
        if _has_any(text_lower, cues):
            return cat
    return None


def _detect_source_kind(text_lower: str) -> RuleSourceKind:
    if _has_any(text_lower, _EXPLICIT_CUES):
        return "explicit_statement"
    if _has_any(text_lower, _OBSERVATION_CUES):
        return "repeated_observation"
    return "inferred_hypothesis"


def _parse_rule_index(rule_id: str) -> int:
    """Extract trailing numeric index from a rule_id like 'entry.det.003'."""
    parts = rule_id.rsplit(".", 1)
    try:
        return int(parts[-1])
    except (ValueError, IndexError):
        return 0


def _build_rule_id(category: RuleCategory, counter: Counter[RuleCategory]) -> str:
    idx = counter[category] + 1
    counter[category] = idx
    return f"{category}.det.{idx:03d}"


class DeterministicRuleExtractor(RuleExtractor):
    """Extract candidate StrategyRules deterministically from evidence."""

    def __init__(self, *, tolerance_seconds: float = 2.0) -> None:
        self.tolerance_seconds = tolerance_seconds

    def extract_rules(
        self,
        *,
        video_id: str,
        reviewed_events: list[TradeEvent],
        segments: list[TranscriptSegment],
        observations: list[ScreenObservation],
        existing_kb: RuleKnowledgeBase | None = None,
    ) -> RuleExtractionRun:
        candidates: list[StrategyRule] = []
        seen_texts: set[str] = set()
        cat_counter: Counter[RuleCategory] = Counter()

        # Existing rule IDs to avoid collisions
        existing_ids: set[str] = set()
        if existing_kb:
            for r in existing_kb.rules:
                existing_ids.add(r.rule_id)
                cat_counter[r.category] = max(
                    cat_counter[r.category],
                    _parse_rule_index(r.rule_id),
                )

        for seg in sorted(segments, key=lambda s: (s.start_seconds, s.segment_id)):
            text = (seg.text_normalized or seg.text_raw).strip()
            if not text:
                continue
            text_lower = text.lower()
            category = _detect_category(text_lower)
            if category is None:
                continue

            # Dedup by normalised text
            norm_key = re.sub(r"\s+", " ", text_lower)
            if norm_key in seen_texts:
                continue
            seen_texts.add(norm_key)

            source_kind = _detect_source_kind(text_lower)
            rule_id = _build_rule_id(category, cat_counter)
            while rule_id in existing_ids:
                rule_id = _build_rule_id(category, cat_counter)

            # Build evidence
            nearby_obs = [
                obs
                for obs in observations
                if obs.video_id == video_id
                and abs(obs.timestamp_seconds - seg.start_seconds) <= self.tolerance_seconds
            ]
            nearby_events = [
                ev
                for ev in reviewed_events
                if abs(ev.timestamp_seconds - seg.start_seconds) <= self.tolerance_seconds
            ]

            evidence_items: list[RuleEvidence] = [
                RuleEvidence(
                    evidence_id=_det_id("rev", f"{video_id}:{seg.segment_id}:{rule_id}"),
                    source_kind=source_kind,
                    video_id=video_id,
                    timestamp_seconds=seg.start_seconds,
                    transcript_segment_ids=[seg.segment_id],
                    event_ids=[ev.event_id for ev in nearby_events],
                    observation_ids=[obs.observation_id for obs in nearby_obs],
                    quote_or_text=seg.text_raw,
                )
            ]

            confidence = 0.3
            if source_kind == "explicit_statement":
                confidence = 0.6
            elif source_kind == "repeated_observation":
                confidence = 0.5
            if nearby_obs:
                confidence = min(confidence + 0.1, 1.0)
            if nearby_events:
                confidence = min(confidence + 0.1, 1.0)

            candidates.append(
                StrategyRule(
                    rule_id=rule_id,
                    version="0.1.0",
                    category=category,
                    rule_text=text,
                    conditions=[RuleCondition(condition_text=text, source_kind=source_kind)],
                    evidence_items=evidence_items,
                    evidence_count=len(evidence_items),
                    confidence=confidence,
                    uncertain_fields=(
                        ["interpretation"] if source_kind == "inferred_hypothesis" else []
                    ),
                    notes=[
                        "Extracted deterministically from transcript cues; "
                        "requires human review before becoming a strategy rule."
                    ],
                    source_kind=source_kind,
                    review_status="unreviewed",
                )
            )

        candidates.sort(key=lambda r: (r.category, r.rule_id))
        run_id = _det_id(
            "rrun",
            f"{video_id}:{len(segments)}:{len(reviewed_events)}:{len(candidates)}",
        )
        return RuleExtractionRun(
            run_id=run_id,
            video_id=video_id,
            provider=self.provider_name(),
            provider_config=self.provider_config(),
            raw_model_output={
                "extractor": self.provider_name(),
                "segment_count": len(segments),
                "reviewed_event_count": len(reviewed_events),
                "observation_count": len(observations),
                "candidate_rule_ids": [r.rule_id for r in candidates],
            },
            candidate_rules=candidates,
        )

    def provider_name(self) -> str:
        return "deterministic"

    def provider_config(self) -> dict[str, Any]:
        return {
            "provider": self.provider_name(),
            "tolerance_seconds": self.tolerance_seconds,
        }
