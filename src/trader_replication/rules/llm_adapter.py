"""Opt-in LLM rule extraction adapter with raw-output preservation."""

from __future__ import annotations

import hashlib
from typing import Any

from trader_replication.rules.base import RuleExtractor, RuleProviderError
from trader_replication.schemas.events import TradeEvent
from trader_replication.schemas.rules import (
    RuleExtractionRun,
    RuleKnowledgeBase,
    StrategyRule,
)
from trader_replication.schemas.transcription import TranscriptSegment
from trader_replication.schemas.vision import ScreenObservation


class LLMRuleExtractor(RuleExtractor):
    """Provider-agnostic LLM strategy-rule extractor.

    Blocked by default unless ``allow_paid_api=True`` and an explicit
    ``client`` are provided.  Preserves ``raw_model_output`` verbatim
    and forces ``review_status='unreviewed'`` on all returned candidates.
    """

    def __init__(
        self,
        *,
        provider: str = "llm_rule_extractor",
        model: str | None = None,
        allow_paid_api: bool = False,
        client: Any = None,
    ) -> None:
        self._provider = provider
        self._model = model
        self._allow_paid_api = allow_paid_api
        self._client = client

    def _check_permitted(self) -> None:
        if not self._allow_paid_api:
            raise RuleProviderError(
                f"LLM rule extractor '{self._provider}' is blocked by default. "
                "Pass allow_paid_api=True explicitly to authorize paid requests."
            )
        if self._client is None:
            raise RuleProviderError(
                f"No client configured for LLM rule extractor '{self._provider}'."
            )

    def extract_rules(
        self,
        *,
        video_id: str,
        reviewed_events: list[TradeEvent],
        segments: list[TranscriptSegment],
        observations: list[ScreenObservation],
        existing_kb: RuleKnowledgeBase | None = None,
    ) -> RuleExtractionRun:
        self._check_permitted()

        try:
            if hasattr(self._client, "extract_rules"):
                raw_payload = self._client.extract_rules(
                    video_id=video_id,
                    reviewed_events=reviewed_events,
                    segments=segments,
                    observations=observations,
                    existing_kb=existing_kb,
                )
            elif callable(self._client):
                raw_payload = self._client(
                    video_id=video_id,
                    reviewed_events=reviewed_events,
                    segments=segments,
                    observations=observations,
                    existing_kb=existing_kb,
                )
            else:
                raise RuleProviderError("Injected LLM client is not callable.")
        except RuleProviderError:
            raise
        except Exception as exc:
            raise RuleProviderError(
                f"LLM rule extractor '{self._provider}' failed: {exc}"
            ) from exc

        raw_rules = (
            raw_payload.get("rules", [])
            if isinstance(raw_payload, dict)
            else raw_payload
            if isinstance(raw_payload, list)
            else []
        )

        validated: list[StrategyRule] = []
        seen_ids: set[str] = set()
        for item in raw_rules:
            rule = StrategyRule.model_validate(item).model_copy(
                update={"review_status": "unreviewed"}
            )
            if rule.rule_id in seen_ids:
                continue
            seen_ids.add(rule.rule_id)
            validated.append(rule)

        validated.sort(key=lambda r: (r.category, r.rule_id))
        run_id = "rrun_" + hashlib.sha1(
            f"{video_id}:{self._provider}".encode()
        ).hexdigest()[:12]
        return RuleExtractionRun(
            run_id=run_id,
            video_id=video_id,
            provider=self._provider,
            provider_config=self.provider_config(),
            raw_model_output=raw_payload,
            candidate_rules=validated,
        )

    def provider_name(self) -> str:
        return self._provider

    def provider_config(self) -> dict[str, Any]:
        return {
            "provider": self._provider,
            "model": self._model,
            "allow_paid_api": self._allow_paid_api,
        }
