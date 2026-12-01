"""Deterministic, offline candidate trade-event extractor.

Used for zero-cost testing and baseline extraction without paid LLM calls.
Never infers an entry merely from a chart observation, and never invents missing
prices, quantities, directions, or timestamps.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

from trader_replication.events.base import EventExtractor
from trader_replication.schemas.events import (
    EventConflict,
    EventEvidence,
    EventExtractionRun,
    LiveTradeStatus,
    TradeContextKind,
    TradeEvent,
    TradeEventType,
    TradeSide,
)
from trader_replication.schemas.transcription import TranscriptSegment
from trader_replication.schemas.vision import ScreenObservation, VideoTimeline

# Order matters: more specific action cues first.
_EVENT_PATTERNS: list[tuple[TradeEventType, tuple[str, ...]]] = [
    ("trade_cancelled", ("cancel", "cancelled", "invalidate", "invalidated", "drop this trade")),
    ("no_trade", ("no trade", "avoid", "stay out", "not taking", "skip this")),
    ("partial_close", ("partial close", "partial exit", "book partial", "booked half", "tp1 hit")),
    ("full_close", ("full close", "closed all", "exited", "exit executed", "squared off")),
    ("stop_loss_modified", ("move stop", "trail stop", "sl to breakeven", "shift sl", "modify sl")),
    ("stop_loss_set", ("stop loss", "stoploss", "sl at", "sl ", "stop at")),
    ("take_profit_modified", ("move tp", "trail tp", "modify tp", "shift target")),
    ("take_profit_set", ("take profit", "target", "tp at", "tp ")),
    ("entry_executed", ("entered", "entry taken", "bought", "sold", "opened position", "liya hai")),
    ("entry_intended", ("will enter", "looking to enter", "plan to buy", "plan to sell", "limit")),
    ("position_management", ("breakeven", "add to position", "scale in", "manage position")),
    ("setup_identified", ("setup", "breakout", "support", "resistance", "pattern")),
    ("watching", ("watching", "keep an eye", "monitor", "wait for")),
    ("post_trade_review", ("post trade", "recap", "reviewing this trade", "earlier trade")),
]

_LONG_CUES = ("long", "buy", "bought", "bullish")
_SHORT_CUES = ("short", "sell", "sold", "bearish")

_HYPOTHETICAL_CUES = ("hypothetical", "example", "suppose", "farz", "demo")
_REPLAY_CUES = ("replay", "bar replay")
_BACKTEST_CUES = ("backtest", "historical test")
_LIVE_CUES = ("live trade", "real account", "actually entered", "executed live")

_ASSET_RE = re.compile(r"\b([A-Z]{2,10}(?:USDT|USD|BTC|ETH|PERP)?)\b")


def _det_id(prefix: str, seed: str) -> str:
    return f"{prefix}_" + hashlib.sha1(seed.encode("utf-8")).hexdigest()[:12]


def _has_any(text_lower: str, phrases: tuple[str, ...]) -> bool:
    return any(re.search(rf"\b{re.escape(p.strip())}\b", text_lower) for p in phrases)


def _detect_event_type(text_lower: str) -> TradeEventType | None:
    for ev_type, cues in _EVENT_PATTERNS:
        if _has_any(text_lower, cues):
            return ev_type
    return None


def _detect_side(text_lower: str) -> tuple[TradeSide, bool]:
    has_long = _has_any(text_lower, _LONG_CUES)
    has_short = _has_any(text_lower, _SHORT_CUES)
    if has_long and has_short:
        return "unknown", True
    if has_long:
        return "long", False
    if has_short:
        return "short", False
    return "unknown", False


def _detect_context(text_lower: str) -> tuple[TradeContextKind, LiveTradeStatus, bool]:
    non_live_kinds: list[TradeContextKind] = []
    if _has_any(text_lower, _HYPOTHETICAL_CUES):
        non_live_kinds.append("hypothetical_example")
    if _has_any(text_lower, _REPLAY_CUES):
        non_live_kinds.append("chart_replay")
    if _has_any(text_lower, _BACKTEST_CUES):
        non_live_kinds.append("backtest_discussion")
    is_live_cue = _has_any(text_lower, _LIVE_CUES)

    if non_live_kinds and is_live_cue:
        return "uncertain", "uncertain", True
    if non_live_kinds:
        return non_live_kinds[0], "no", False
    if is_live_cue:
        return "live_trade", "yes", False
    return "uncertain", "uncertain", False


def _extract_asset(observations: list[ScreenObservation], text: str) -> str:
    for obs in observations:
        if obs.asset is not None and obs.asset.value:
            return obs.asset.value
        for token in obs.ocr_text:
            m = _ASSET_RE.search(token.upper())
            if m and m.group(1) in {"BTCUSDT", "ETHUSDT", "SOLUSDT", "BTC", "ETH", "SOL"}:
                return m.group(1)
    m = _ASSET_RE.search(text.upper())
    if m and m.group(1) in {"BTCUSDT", "ETHUSDT", "SOLUSDT"}:
        return m.group(1)
    return "unknown"


class DeterministicEventExtractor(EventExtractor):
    """Extract candidate TradeEvents from synchronized transcripts and observations."""

    def __init__(self, *, tolerance_seconds: float = 2.0) -> None:
        self.tolerance_seconds = tolerance_seconds

    def extract_events(
        self,
        *,
        video_id: str,
        segments: list[TranscriptSegment],
        observations: list[ScreenObservation],
        timeline: VideoTimeline | None = None,
    ) -> EventExtractionRun:
        candidates: list[TradeEvent] = []
        seen_keys: set[tuple[str, str, float, tuple[str, ...]]] = set()

        # Note: We intentionally iterate transcript segments rather than creating
        # entry events from chart observations alone (requirement: never infer an
        # entry merely because a chart pattern appears).
        for seg in sorted(segments, key=lambda s: (s.start_seconds, s.segment_id)):
            text = (seg.text_normalized or seg.text_raw).strip()
            if not text:
                continue
            text_lower = text.lower()
            event_type = _detect_event_type(text_lower)
            if event_type is None:
                continue

            nearby_obs = [
                obs
                for obs in observations
                if obs.video_id == video_id
                and abs(obs.timestamp_seconds - seg.start_seconds) <= self.tolerance_seconds
            ]

            side, side_conflict = _detect_side(text_lower)
            context_kind, is_live_trade, context_conflict = _detect_context(text_lower)
            asset = _extract_asset(nearby_obs, text)

            dedup_key = (
                video_id,
                event_type,
                round(seg.start_seconds, 2),
                (seg.segment_id,),
            )
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)

            frame_ids = sorted({obs.frame_id for obs in nearby_obs if obs.frame_id})
            obs_ids = [obs.observation_id for obs in nearby_obs]

            evidence_items: list[EventEvidence] = [
                EventEvidence(
                    evidence_id=_det_id("ev_stmt", f"{video_id}:{seg.segment_id}"),
                    source_kind="explicit_statement",
                    video_id=video_id,
                    timestamp_seconds=seg.start_seconds,
                    transcript_segment_ids=[seg.segment_id],
                    quote_or_text=seg.text_raw,
                )
            ]
            for obs in nearby_obs:
                evidence_items.append(
                    EventEvidence(
                        evidence_id=_det_id("ev_vis", f"{video_id}:{obs.observation_id}"),
                        source_kind="visual_observation",
                        video_id=video_id,
                        timestamp_seconds=obs.timestamp_seconds,
                        frame_ids=[obs.frame_id] if obs.frame_id else [],
                        observation_ids=[obs.observation_id],
                        quote_or_text="; ".join(obs.ocr_text) if obs.ocr_text else None,
                    )
                )
            evidence_items.append(
                EventEvidence(
                    evidence_id=_det_id("ev_inf", f"{video_id}:{seg.segment_id}:{event_type}"),
                    source_kind="inferred_interpretation",
                    video_id=video_id,
                    timestamp_seconds=seg.start_seconds,
                    transcript_segment_ids=[seg.segment_id],
                    note=(
                        f"Keyword-mapped transcript cue to '{event_type}' "
                        "(requires human review)."
                    ),
                )
            )

            conflicts: list[EventConflict] = []
            if side_conflict:
                conflicts.append(
                    EventConflict(
                        conflict_type="contradictory_direction",
                        description=(
                            "Transcript segment contains both long/buy and short/sell cues; "
                            "side left as 'unknown'."
                        ),
                        conflicting_evidence_ids=[seg.segment_id],
                    )
                )
            if context_conflict:
                conflicts.append(
                    EventConflict(
                        conflict_type="context_ambiguity",
                        description=(
                            "Conflicting live vs hypothetical/replay/backtest cues in segment."
                        ),
                        conflicting_evidence_ids=[seg.segment_id],
                    )
                )

            uncertain_fields: list[str] = []
            if asset == "unknown":
                uncertain_fields.append("asset")
            if side == "unknown":
                uncertain_fields.append("side")
            # Deterministic extractor never guesses numeric prices or quantities.
            uncertain_fields.extend(["price", "quantity"])

            confidence = 0.65 if (nearby_obs and not conflicts) else 0.45
            if conflicts:
                confidence = min(confidence, 0.35)

            event_id = _det_id("evt", f"{video_id}:{seg.segment_id}:{event_type}")
            candidates.append(
                TradeEvent(
                    event_id=event_id,
                    video_id=video_id,
                    timestamp_seconds=seg.start_seconds,
                    event_type=event_type,
                    asset=asset,
                    side=side,
                    price=None,
                    quantity=None,
                    context_kind=context_kind,
                    is_live_trade=is_live_trade,
                    evidence_ids=[e.evidence_id for e in evidence_items],
                    transcript_segment_ids=[seg.segment_id],
                    frame_ids=frame_ids,
                    observation_ids=obs_ids,
                    evidence_items=evidence_items,
                    confidence=confidence,
                    uncertain_fields=uncertain_fields,
                    conflicts=conflicts,
                    notes=[
                        "Extracted deterministically from transcript/observation cues; "
                        "not a confirmed strategy rule."
                    ],
                    review_status="unreviewed",
                    extractor_provider=self.provider_name(),
                )
            )

        candidates.sort(key=lambda e: (e.timestamp_seconds, e.event_type, e.event_id))
        run_id = _det_id(
            "evrun",
            f"{video_id}:{len(segments)}:{len(observations)}:{len(candidates)}",
        )
        return EventExtractionRun(
            run_id=run_id,
            video_id=video_id,
            provider=self.provider_name(),
            provider_config=self.provider_config(),
            raw_model_output={
                "extractor": self.provider_name(),
                "timeline_record_count": len(timeline.records) if timeline else 0,
                "segment_count": len(segments),
                "observation_count": len(observations),
                "candidate_event_ids": [c.event_id for c in candidates],
            },
            candidate_events=candidates,
        )

    def provider_name(self) -> str:
        return "deterministic"

    def provider_config(self) -> dict[str, Any]:
        return {
            "provider": self.provider_name(),
            "tolerance_seconds": self.tolerance_seconds,
        }
