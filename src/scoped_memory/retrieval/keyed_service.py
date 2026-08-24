from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import datetime
import math
import random
from time import perf_counter

from scoped_memory.models import MemoryKey, MemoryScope, StoredMemory
from scoped_memory.retrieval.anger import RuleBasedAngerDetector
from scoped_memory.retrieval.context import PromptContextFormatter
from scoped_memory.retrieval.filters import ScopeFilter
from scoped_memory.retrieval.keying import normalize_text, query_hash, query_keys
from scoped_memory.retrieval.models import (
    GameKnowledgeHit,
    GameSlangHit,
    RetrievalHit,
    RetrievalQuery,
    RetrievalResult,
    ToxicPhraseHit,
)
from scoped_memory.retrieval.router import QueryRouter, RouteDecision, RuleBasedQueryRouter
from scoped_memory.retrieval.scoring import SCOPE_SPECIFICITY, recency_score
from scoped_memory.storage.base import (
    KeyedRetrievalRepository,
    MemoryRepository,
    ToxicPhraseRepository,
)


_SCOPE_RANK = {
    MemoryScope.USER_GLOBAL: 1,
    MemoryScope.USER_GAME: 2,
    MemoryScope.TEAMMATE_GLOBAL: 3,
    MemoryScope.TEAMMATE_GAME: 4,
}


class KeyedMemoryRetrievalService:
    def __init__(
        self,
        *,
        repository: MemoryRepository,
        classifier: QueryRouter | None = None,
        rule_router: QueryRouter | None = None,
        classifier_timeout_ms: float = 100.0,
        alias_confidence_threshold: float = 0.85,
        fallback_cap: int = 5,
        half_life_days: float = 30.0,
        anger_threshold: float = 0.20,
        context_formatter: PromptContextFormatter | None = None,
    ) -> None:
        if not isinstance(repository, KeyedRetrievalRepository):
            raise TypeError("repository does not implement keyed retrieval")
        if classifier_timeout_ms <= 0:
            raise ValueError("classifier_timeout_ms must be positive")
        if not 0 <= alias_confidence_threshold <= 1:
            raise ValueError("alias_confidence_threshold must be within [0, 1]")
        if fallback_cap <= 0:
            raise ValueError("fallback_cap must be positive")
        self._repository = repository
        self._classifier = classifier
        self._rule_router = rule_router or RuleBasedQueryRouter()
        self._classifier_timeout = classifier_timeout_ms / 1_000
        self._alias_threshold = alias_confidence_threshold
        self._fallback_cap = fallback_cap
        self._half_life_days = half_life_days
        self._anger_threshold = anger_threshold
        self._anger_detector = RuleBasedAngerDetector()
        self._scope_filter = ScopeFilter()
        self._context_formatter = context_formatter or PromptContextFormatter()
        self._alias_tasks: set[asyncio.Task[None]] = set()

    async def retrieve(self, query: RetrievalQuery, *, at: datetime) -> RetrievalResult:
        started = perf_counter()
        stages: list[tuple[str, float]] = []

        stage = perf_counter()
        anger = self._anger_detector.assess(query.text)
        toxic_hits: tuple[ToxicPhraseHit, ...] = ()
        if (
            anger.should_retrieve(threshold=self._anger_threshold)
            and isinstance(self._repository, ToxicPhraseRepository)
        ):
            phrases = await asyncio.to_thread(self._repository.list_toxic_phrases)
            phrases.sort(key=lambda item: (-item.intensity, item.phrase_id))
            toxic_hits = tuple(ToxicPhraseHit(item) for item in phrases)
        stages.append(("anger_and_toxic", _elapsed_ms(stage)))

        stage = perf_counter()
        digest = query_hash(query.text)
        aliases, rule = await asyncio.gather(
            asyncio.to_thread(
                self._repository.get_slot_aliases,
                user_id=query.user_id,
                query_hash=digest,
            ),
            self._rule_router.route(query.text),
        )
        slots = tuple(dict.fromkeys((*aliases, *rule.slots)))
        route_source = "alias" if aliases else rule.source
        router_confidence = 1.0 if aliases else rule.confidence
        indexed_keys = query_keys(query.text)
        stages.append(("route_rules", _elapsed_ms(stage)))

        stage = perf_counter()
        personal_hits = await self._exact_personal_hits(
            query=query,
            slots=slots,
            scope_intent=rule.scope_intent,
            at=at,
        )
        knowledge_matches, slang_matches = await self._public_matches(
            query=query, keys=indexed_keys
        )
        stages.append(("indexed_lookup", _elapsed_ms(stage)))

        classifier_decision = RouteDecision()
        if (
            self._classifier is not None
            and not personal_hits
            and not knowledge_matches
            and not slang_matches
        ):
            stage = perf_counter()
            try:
                classifier_decision = await asyncio.wait_for(
                    self._classifier.route(query.text), timeout=self._classifier_timeout
                )
            except Exception:
                classifier_decision = RouteDecision(source="classifier_fallback")
            stages.append(("classifier", _elapsed_ms(stage)))
            if classifier_decision.confidence >= self._alias_threshold:
                slots = tuple(
                    dict.fromkeys((*slots, *classifier_decision.slots))
                )
                route_source = classifier_decision.source
                router_confidence = classifier_decision.confidence
                personal_hits = await self._exact_personal_hits(
                    query=query,
                    slots=slots,
                    scope_intent=classifier_decision.scope_intent,
                    at=at,
                )
                extra_keys = tuple(
                    dict.fromkeys(
                        (*indexed_keys, *classifier_decision.knowledge_keys,
                         *classifier_decision.slang_keys)
                    )
                )
                knowledge_matches, slang_matches = await self._public_matches(
                    query=query, keys=extra_keys
                )
                self._learn_aliases(
                    user_id=query.user_id,
                    digest=digest,
                    slots=classifier_decision.slots,
                    confidence=classifier_decision.confidence,
                    now=at,
                )

        eligible_count = len(personal_hits)
        if not personal_hits:
            stage = perf_counter()
            active = await asyncio.to_thread(
                self._repository.list_active, user_id=query.user_id, at=at
            )
            eligible = self._scope_filter.apply(active, query=query, at=at)
            eligible_count = len(eligible)
            fallback = sorted(
                eligible,
                key=lambda memory: (
                    -_SCOPE_RANK[memory.key.scope],
                    -memory.importance,
                    -memory.confidence,
                    -memory.updated_at.timestamp(),
                    memory.memory_id,
                ),
            )[: min(query.top_k, self._fallback_cap)]
            personal_hits = self._memory_hits(
                fallback, at=at, route_score=0.4, match_type="eligible_fallback",
                min_score=query.min_score,
            )
            if personal_hits:
                route_source = "fallback"
            stages.append(("personal_fallback", _elapsed_ms(stage)))

        stage = perf_counter()
        final_hits = personal_hits[: query.top_k]
        knowledge_hit = (
            self._knowledge_hit(knowledge_matches[0], at=at)
            if knowledge_matches else None
        )
        slang_hit = (
            self._slang_hit(slang_matches[0], at=at) if slang_matches else None
        )
        context = self._context_formatter.format(
            final_hits, knowledge_hit, slang_hit, toxic_hits
        )
        stages.append(("score_and_format", _elapsed_ms(stage)))
        return RetrievalResult(
            hits=tuple(final_hits),
            game_knowledge_hit=knowledge_hit,
            game_slang_hit=slang_hit,
            toxic_phrase_hits=toxic_hits,
            context=context,
            eligible_count=eligible_count,
            semantic_candidate_count=0,
            game_knowledge_eligible_count=len(knowledge_matches),
            game_knowledge_semantic_candidate_count=0,
            game_slang_eligible_count=len(slang_matches),
            game_slang_semantic_candidate_count=0,
            toxic_phrase_eligible_count=len(toxic_hits),
            toxic_phrase_semantic_candidate_count=0,
            anger_score=anger.score,
            explicit_toxic_request=anger.explicit_toxic_request,
            latency_ms=(perf_counter() - started) * 1_000,
            reranker_model="none",
            reranker_succeeded=True,
            retrieval_mode="keyed",
            route_source=route_source,
            router_confidence=router_confidence,
            indexed_candidate_count=(
                len(personal_hits) + len(knowledge_matches) + len(slang_matches)
            ),
            stage_latency_ms=tuple(stages),
        )

    async def _exact_personal_hits(
        self,
        *,
        query: RetrievalQuery,
        slots: tuple[str, ...],
        scope_intent: str,
        at: datetime,
    ) -> list[RetrievalHit]:
        keys = _compatible_keys(query, slots, scope_intent=scope_intent)
        memories = await asyncio.to_thread(
            self._repository.get_active_by_keys, keys=keys, at=at
        )
        selected: list[StoredMemory] = []
        for slot in slots:
            matches = [memory for memory in memories if memory.key.slot == slot]
            if not matches:
                continue
            highest = max(_SCOPE_RANK[memory.key.scope] for memory in matches)
            selected.extend(
                memory for memory in matches if _SCOPE_RANK[memory.key.scope] == highest
            )
        return self._memory_hits(
            selected, at=at, route_score=1.0, match_type="exact_key",
            min_score=query.min_score,
        )

    async def _public_matches(self, *, query: RetrievalQuery, keys: tuple[str, ...]):
        if query.game_id is None or not keys:
            return [], []
        knowledge, slang = await asyncio.gather(
            asyncio.to_thread(
                self._repository.search_game_knowledge_keys,
                game_id=query.game_id,
                keys=keys,
                limit=query.semantic_top_n,
            ),
            asyncio.to_thread(
                self._repository.search_game_slang_keys,
                game_id=query.game_id,
                keys=keys,
                limit=query.semantic_top_n,
            ),
        )
        return knowledge, slang

    def _memory_hits(
        self, memories, *, at, route_score, match_type, min_score
    ) -> list[RetrievalHit]:
        hits = []
        for memory in memories:
            recent = recency_score(memory, at=at, half_life_days=self._half_life_days)
            scope = SCOPE_SPECIFICITY[memory.key.scope]
            combined = (
                0.65 * route_score + 0.05 * scope + 0.15 * memory.importance
                + 0.10 * memory.confidence + 0.05 * recent
            )
            if combined >= min_score:
                hits.append(
                    RetrievalHit(
                        memory=memory,
                        embedding_similarity=None,
                        rerank_score=None,
                        scope_score=scope,
                        recency_score=recent,
                        combined_score=combined,
                        match_type=match_type,
                    )
                )
        hits.sort(key=lambda item: item.combined_score, reverse=True)
        return hits

    def _knowledge_hit(self, match, *, at) -> GameKnowledgeHit:
        route = min(1.0, match.priority / 100 + 0.02 * (match.matched_key_count - 1))
        recent = recency_score(match.knowledge, at=at, half_life_days=self._half_life_days)
        combined = (
            0.65 * route + 0.025 + 0.15 * match.knowledge.importance
            + 0.10 * match.knowledge.confidence + 0.05 * recent
        )
        return GameKnowledgeHit(
            match.knowledge, None, None, 0.5, recent, combined, match.match_type
        )

    def _slang_hit(self, match, *, at) -> GameSlangHit:
        route = min(1.0, match.priority / 100 + 0.02 * (match.matched_key_count - 1))
        recent = recency_score(match.slang, at=at, half_life_days=self._half_life_days)
        combined = (
            0.65 * route + 0.025 + 0.15 * match.slang.importance
            + 0.10 * match.slang.confidence + 0.05 * recent
        )
        return GameSlangHit(
            match.slang, None, None, 0.5, recent, combined, match.match_type
        )

    def _learn_aliases(
        self, *, user_id, digest, slots, confidence, now
    ) -> None:
        for slot in slots:
            task = asyncio.create_task(
                asyncio.to_thread(
                    self._repository.upsert_slot_alias,
                    user_id=user_id,
                    query_hash=digest,
                    slot=slot,
                    confidence=confidence,
                    now=now,
                )
            )
            self._alias_tasks.add(task)
            task.add_done_callback(self._finish_alias_task)

    def _finish_alias_task(self, task: asyncio.Task[None]) -> None:
        self._alias_tasks.discard(task)
        if not task.cancelled():
            task.exception()


class RetrievalModeService:
    def __init__(
        self, *, mode: str, vector=None, keyed=None, shadow_sample_rate: float = 0.10
    ) -> None:
        if mode not in {"vector", "shadow", "keyed"}:
            raise ValueError("retrieval mode must be vector, shadow, or keyed")
        if mode in {"vector", "shadow"} and vector is None:
            raise ValueError("vector service is required")
        if mode in {"keyed", "shadow"} and keyed is None:
            raise ValueError("keyed service is required")
        if not 0 <= shadow_sample_rate <= 1:
            raise ValueError("shadow_sample_rate must be within [0, 1]")
        self._mode = mode
        self._vector = vector
        self._keyed = keyed
        self._shadow_sample_rate = shadow_sample_rate

    async def retrieve(self, query: RetrievalQuery, *, at: datetime) -> RetrievalResult:
        if self._mode == "vector":
            return await self._vector.retrieve(query, at=at)
        if self._mode == "keyed":
            return await self._keyed.retrieve(query, at=at)
        started = perf_counter()
        if random.random() >= self._shadow_sample_rate:
            vector = await self._vector.retrieve(query, at=at)
            return replace(
                vector,
                latency_ms=_elapsed_ms(started),
                retrieval_mode="shadow",
                stage_latency_ms=(*vector.stage_latency_ms, ("shadow_sampled", 0.0)),
            )
        vector, keyed = await asyncio.gather(
            self._vector.retrieve(query, at=at),
            self._keyed.retrieve(query, at=at),
        )
        personal_agreement = float(
            tuple(item.memory.memory_id for item in keyed.hits)
            == tuple(item.memory.memory_id for item in vector.hits)
        )
        knowledge_agreement = float(
            _knowledge_id(keyed) == _knowledge_id(vector)
        )
        slang_agreement = float(_slang_id(keyed) == _slang_id(vector))
        agreement = float(
            personal_agreement == knowledge_agreement == slang_agreement == 1.0
        )
        return replace(
            vector,
            latency_ms=_elapsed_ms(started),
            retrieval_mode="shadow",
            stage_latency_ms=(
                *vector.stage_latency_ms,
                ("shadow_sampled", 1.0),
                ("shadow_agreement", agreement),
                ("shadow_personal_agreement", personal_agreement),
                ("shadow_knowledge_agreement", knowledge_agreement),
                ("shadow_slang_agreement", slang_agreement),
                ("shadow_keyed_latency", keyed.latency_ms),
            ),
        )


def _compatible_keys(
    query: RetrievalQuery, slots: tuple[str, ...], *, scope_intent: str
) -> tuple[MemoryKey, ...]:
    keys = []
    named_teammates = _named_teammates(query)
    teammate_ids = named_teammates or query.teammate_ids
    for slot in slots:
        if scope_intent in {"any", "teammate"} or named_teammates:
            for teammate_id in teammate_ids:
                if query.game_id is not None:
                    keys.append(
                        MemoryKey(
                            query.user_id, MemoryScope.TEAMMATE_GAME, slot,
                            game_id=query.game_id, teammate_id=teammate_id,
                        )
                    )
                keys.append(
                    MemoryKey(
                        query.user_id, MemoryScope.TEAMMATE_GLOBAL, slot,
                        teammate_id=teammate_id,
                    )
                )
        if scope_intent in {"any", "user", "teammate"}:
            if query.game_id is not None:
                keys.append(
                    MemoryKey(
                        query.user_id, MemoryScope.USER_GAME, slot,
                        game_id=query.game_id,
                    )
                )
            keys.append(MemoryKey(query.user_id, MemoryScope.USER_GLOBAL, slot))
    return tuple(dict.fromkeys(keys))


def _named_teammates(query: RetrievalQuery) -> tuple[int, ...]:
    if not query.participants:
        return ()
    normalized = normalize_text(query.text)
    return tuple(
        participant.teammate_id
        for participant in query.participants
        if normalize_text(participant.speaker_ref) in normalized
        or (
            participant.display_name is not None
            and normalize_text(participant.display_name) in normalized
        )
    )


def _elapsed_ms(started: float) -> float:
    value = (perf_counter() - started) * 1_000
    return value if math.isfinite(value) else 0.0


def _knowledge_id(result: RetrievalResult) -> str | None:
    return (
        result.game_knowledge_hit.knowledge.knowledge_id
        if result.game_knowledge_hit is not None
        else None
    )


def _slang_id(result: RetrievalResult) -> str | None:
    return (
        result.game_slang_hit.slang.slang_id
        if result.game_slang_hit is not None
        else None
    )
