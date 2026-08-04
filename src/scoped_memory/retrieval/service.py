from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime
import math
from time import perf_counter

from scoped_memory.embeddings.base import EmbeddingProvider
from scoped_memory.models import (
    MemoryScope,
    StoredGameKnowledge,
    StoredGameSlang,
    StoredMemory,
    StoredToxicPhrase,
)
from scoped_memory.reranking.base import Reranker
from scoped_memory.retrieval.context import PromptContextFormatter
from scoped_memory.retrieval.anger import RuleBasedAngerDetector
from scoped_memory.retrieval.filters import ScopeFilter
from scoped_memory.retrieval.models import (
    GameKnowledgeHit,
    GameSlangHit,
    RetrievalHit,
    RetrievalQuery,
    RetrievalResult,
    RetrievalWeights,
    ToxicPhraseHit,
)
from scoped_memory.retrieval.scoring import (
    SCOPE_SPECIFICITY,
    normalized_cosine,
    recency_score,
)
from scoped_memory.storage.base import (
    GameKnowledgeRepository,
    GameSlangRepository,
    MemoryRepository,
    ToxicPhraseRepository,
    VectorGameKnowledgeRepository,
    VectorGameSlangRepository,
    VectorSearchRepository,
)


@dataclass(slots=True, frozen=True)
class _SemanticMemoryCandidate:
    memory: StoredMemory
    embedding_similarity: float


@dataclass(slots=True, frozen=True)
class _SemanticKnowledgeCandidate:
    knowledge: StoredGameKnowledge
    embedding_similarity: float


@dataclass(slots=True, frozen=True)
class _SemanticSlangCandidate:
    slang: StoredGameSlang
    embedding_similarity: float


class MemoryRetrievalService:
    def __init__(
        self,
        *,
        repository: MemoryRepository,
        embedder: EmbeddingProvider,
        reranker: Reranker,
        weights: RetrievalWeights = RetrievalWeights(),
        half_life_days: float = 30.0,
        scope_filter: ScopeFilter | None = None,
        context_formatter: PromptContextFormatter | None = None,
        allow_reranker_fallback: bool = True,
        anger_detector: RuleBasedAngerDetector | None = None,
        anger_threshold: float = 0.20,
    ) -> None:
        if half_life_days <= 0:
            raise ValueError("half_life_days must be positive")
        if not 0 <= anger_threshold <= 1:
            raise ValueError("anger_threshold must be within [0, 1]")
        self._repository = repository
        self._embedder = embedder
        self._reranker = reranker
        self._weights = weights
        self._half_life_days = half_life_days
        self._scope_filter = scope_filter or ScopeFilter()
        self._context_formatter = context_formatter or PromptContextFormatter()
        self._allow_reranker_fallback = allow_reranker_fallback
        self._anger_detector = anger_detector or RuleBasedAngerDetector()
        self._anger_threshold = anger_threshold

    async def retrieve(
        self, query: RetrievalQuery, *, at: datetime
    ) -> RetrievalResult:
        started = perf_counter()
        anger = self._anger_detector.assess(query.text)
        retrieve_toxic = anger.should_retrieve(threshold=self._anger_threshold)
        vector_memory_repository = isinstance(
            self._repository, VectorSearchRepository
        )
        vector_knowledge_repository = isinstance(
            self._repository, VectorGameKnowledgeRepository
        )
        knowledge_repository = isinstance(
            self._repository, GameKnowledgeRepository
        )
        vector_slang_repository = isinstance(
            self._repository, VectorGameSlangRepository
        )
        slang_repository = isinstance(self._repository, GameSlangRepository)
        toxic_repository = isinstance(self._repository, ToxicPhraseRepository)

        eligible_memories: list[StoredMemory] | None = None
        if not vector_memory_repository:
            active = await asyncio.to_thread(
                self._repository.list_active, user_id=query.user_id, at=at
            )
            eligible_memories = self._scope_filter.apply(
                active, query=query, at=at
            )

        eligible_knowledge: list[StoredGameKnowledge] | None = None
        if query.game_id is None or not knowledge_repository:
            eligible_knowledge = []
            vector_knowledge_repository = False
        elif not vector_knowledge_repository:
            eligible_knowledge = await asyncio.to_thread(
                self._repository.list_game_knowledge,
                game_id=query.game_id,
            )

        eligible_slang: list[StoredGameSlang] | None = None
        if query.game_id is None or not slang_repository:
            eligible_slang = []
            vector_slang_repository = False
        elif not vector_slang_repository:
            eligible_slang = await asyncio.to_thread(
                self._repository.list_game_slang,
                game_id=query.game_id,
            )

        eligible_toxic: list[StoredToxicPhrase] = []
        if not retrieve_toxic or not toxic_repository:
            eligible_toxic = []
        else:
            eligible_toxic = await asyncio.to_thread(
                self._repository.list_toxic_phrases
            )
            eligible_toxic.sort(key=lambda item: (-item.intensity, item.phrase_id))
        toxic_hits = tuple(ToxicPhraseHit(phrase=item) for item in eligible_toxic)

        if (
            eligible_memories == []
            and eligible_knowledge == []
            and eligible_slang == []
            and not vector_memory_repository
            and not vector_knowledge_repository
            and not vector_slang_repository
        ):
            return self._no_semantic_result(
                started,
                eligible_count=0,
                game_knowledge_eligible_count=0,
                game_slang_eligible_count=0,
                toxic_phrase_hits=toxic_hits,
                anger_score=anger.score,
                explicit_toxic_request=anger.explicit_toxic_request,
            )

        query_vectors = await self._embedder.embed([query.text])
        if len(query_vectors) != 1:
            raise RuntimeError("embedder returned the wrong number of query vectors")
        query_embedding = query_vectors[0]

        if vector_memory_repository:
            memory_search = await asyncio.to_thread(
                self._repository.semantic_search,
                user_id=query.user_id,
                at=at,
                game_id=query.game_id,
                teammate_ids=query.teammate_ids,
                query_embedding=query_embedding,
                embedding_model=self._embedder.model_name,
                limit=query.semantic_top_n,
            )
            eligible_count = memory_search.eligible_count
            semantic_memories = [
                _SemanticMemoryCandidate(item.memory, item.similarity)
                for item in memory_search.matches
            ]
        else:
            assert eligible_memories is not None
            eligible_count = len(eligible_memories)
            memory_embeddings = await self._memory_embeddings(eligible_memories)
            semantic_memories = sorted(
                (
                    _SemanticMemoryCandidate(
                        memory=memory,
                        embedding_similarity=normalized_cosine(
                            query_embedding, document_embedding
                        ),
                    )
                    for memory, document_embedding in zip(
                        eligible_memories, memory_embeddings, strict=True
                    )
                ),
                key=lambda item: item.embedding_similarity,
                reverse=True,
            )[: query.semantic_top_n]

        if vector_knowledge_repository:
            assert query.game_id is not None
            knowledge_search = await asyncio.to_thread(
                self._repository.semantic_search_game_knowledge,
                game_id=query.game_id,
                query_embedding=query_embedding,
                embedding_model=self._embedder.model_name,
                limit=query.semantic_top_n,
            )
            knowledge_eligible_count = knowledge_search.eligible_count
            semantic_knowledge = [
                _SemanticKnowledgeCandidate(item.knowledge, item.similarity)
                for item in knowledge_search.matches
            ]
        else:
            assert eligible_knowledge is not None
            knowledge_eligible_count = len(eligible_knowledge)
            knowledge_embeddings = await self._knowledge_embeddings(
                eligible_knowledge
            )
            semantic_knowledge = sorted(
                (
                    _SemanticKnowledgeCandidate(
                        knowledge=knowledge,
                        embedding_similarity=normalized_cosine(
                            query_embedding, document_embedding
                        ),
                    )
                    for knowledge, document_embedding in zip(
                        eligible_knowledge, knowledge_embeddings, strict=True
                    )
                ),
                key=lambda item: item.embedding_similarity,
                reverse=True,
            )[: query.semantic_top_n]

        if vector_slang_repository:
            assert query.game_id is not None
            slang_search = await asyncio.to_thread(
                self._repository.semantic_search_game_slang,
                game_id=query.game_id,
                query_embedding=query_embedding,
                embedding_model=self._embedder.model_name,
                limit=query.semantic_top_n,
            )
            slang_eligible_count = slang_search.eligible_count
            semantic_slang = [
                _SemanticSlangCandidate(item.slang, item.similarity)
                for item in slang_search.matches
            ]
        else:
            assert eligible_slang is not None
            slang_eligible_count = len(eligible_slang)
            slang_embeddings = await self._slang_embeddings(eligible_slang)
            semantic_slang = sorted(
                (
                    _SemanticSlangCandidate(
                        slang=slang,
                        embedding_similarity=normalized_cosine(
                            query_embedding, document_embedding
                        ),
                    )
                    for slang, document_embedding in zip(
                        eligible_slang, slang_embeddings, strict=True
                    )
                ),
                key=lambda item: item.embedding_similarity,
                reverse=True,
            )[: query.semantic_top_n]

        if (
            not semantic_memories
            and not semantic_knowledge
            and not semantic_slang
        ):
            return self._no_semantic_result(
                started,
                eligible_count=eligible_count,
                game_knowledge_eligible_count=knowledge_eligible_count,
                game_slang_eligible_count=slang_eligible_count,
                toxic_phrase_hits=toxic_hits,
                anger_score=anger.score,
                explicit_toxic_request=anger.explicit_toxic_request,
            )

        documents = [
            self._memory_document_text(item.memory) for item in semantic_memories
        ] + [
            self._knowledge_document_text(item.knowledge)
            for item in semantic_knowledge
        ] + [
            self._slang_document_text(item.slang) for item in semantic_slang
        ]
        reranker_succeeded = True
        try:
            rerank_scores = await self._reranker.score(query.text, documents)
            if len(rerank_scores) != len(documents):
                raise RuntimeError("reranker returned the wrong number of scores")
        except Exception:
            if not self._allow_reranker_fallback:
                raise
            reranker_succeeded = False
            rerank_scores = [
                item.embedding_similarity for item in semantic_memories
            ] + [
                item.embedding_similarity for item in semantic_knowledge
            ] + [item.embedding_similarity for item in semantic_slang]

        memory_scores = rerank_scores[: len(semantic_memories)]
        knowledge_scores = rerank_scores[len(semantic_memories) :]
        knowledge_scores = knowledge_scores[: len(semantic_knowledge)]
        slang_scores = rerank_scores[
            len(semantic_memories) + len(semantic_knowledge) :
        ]
        slang_scores = slang_scores[: len(semantic_slang)]
        hits = self._score_memories(
            semantic_memories, memory_scores, query=query, at=at
        )
        knowledge_hits = self._score_knowledge(
            semantic_knowledge, knowledge_scores, at=at
        )
        slang_hits = self._score_slang(semantic_slang, slang_scores, at=at)
        final_hits = hits[: query.top_k]
        game_knowledge_hit = knowledge_hits[0] if knowledge_hits else None
        game_slang_hit = slang_hits[0] if slang_hits else None
        return RetrievalResult(
            hits=tuple(final_hits),
            game_knowledge_hit=game_knowledge_hit,
            game_slang_hit=game_slang_hit,
            toxic_phrase_hits=toxic_hits,
            context=self._context_formatter.format(
                final_hits,
                game_knowledge_hit,
                game_slang_hit,
                toxic_hits,
            ),
            eligible_count=eligible_count,
            semantic_candidate_count=len(semantic_memories),
            game_knowledge_eligible_count=knowledge_eligible_count,
            game_knowledge_semantic_candidate_count=len(semantic_knowledge),
            game_slang_eligible_count=slang_eligible_count,
            game_slang_semantic_candidate_count=len(semantic_slang),
            toxic_phrase_eligible_count=len(eligible_toxic),
            toxic_phrase_semantic_candidate_count=0,
            anger_score=anger.score,
            explicit_toxic_request=anger.explicit_toxic_request,
            latency_ms=(perf_counter() - started) * 1_000,
            reranker_model=self._reranker.model_name,
            reranker_succeeded=reranker_succeeded,
        )

    def _score_memories(
        self,
        semantic: list[_SemanticMemoryCandidate],
        model_scores: list[float],
        *,
        query: RetrievalQuery,
        at: datetime,
    ) -> list[RetrievalHit]:
        hits = []
        for item, model_score in zip(semantic, model_scores, strict=True):
            safe_model_score = self._safe_model_score(
                model_score, fallback=item.embedding_similarity
            )
            memory = item.memory
            scope_score = SCOPE_SPECIFICITY[memory.key.scope]
            recent = recency_score(
                memory, at=at, half_life_days=self._half_life_days
            )
            combined = self._combined_score(
                model_score=safe_model_score,
                scope_score=scope_score,
                importance=memory.importance,
                confidence=memory.confidence,
                recency=recent,
            )
            if combined >= query.min_score:
                hits.append(
                    RetrievalHit(
                        memory=memory,
                        embedding_similarity=item.embedding_similarity,
                        rerank_score=safe_model_score,
                        scope_score=scope_score,
                        recency_score=recent,
                        combined_score=combined,
                    )
                )
        hits.sort(key=lambda item: item.combined_score, reverse=True)
        return hits

    def _score_knowledge(
        self,
        semantic: list[_SemanticKnowledgeCandidate],
        model_scores: list[float],
        *,
        at: datetime,
    ) -> list[GameKnowledgeHit]:
        hits = []
        for item, model_score in zip(semantic, model_scores, strict=True):
            safe_model_score = self._safe_model_score(
                model_score, fallback=item.embedding_similarity
            )
            knowledge = item.knowledge
            scope_score = SCOPE_SPECIFICITY[MemoryScope.USER_GAME]
            recent = recency_score(
                knowledge, at=at, half_life_days=self._half_life_days
            )
            combined = self._combined_score(
                model_score=safe_model_score,
                scope_score=scope_score,
                importance=knowledge.importance,
                confidence=knowledge.confidence,
                recency=recent,
            )
            hits.append(
                GameKnowledgeHit(
                    knowledge=knowledge,
                    embedding_similarity=item.embedding_similarity,
                    rerank_score=safe_model_score,
                    scope_score=scope_score,
                    recency_score=recent,
                    combined_score=combined,
                )
            )
        hits.sort(key=lambda item: item.combined_score, reverse=True)
        return hits

    def _score_slang(
        self,
        semantic: list[_SemanticSlangCandidate],
        model_scores: list[float],
        *,
        at: datetime,
    ) -> list[GameSlangHit]:
        hits = []
        for item, model_score in zip(semantic, model_scores, strict=True):
            safe_model_score = self._safe_model_score(
                model_score, fallback=item.embedding_similarity
            )
            slang = item.slang
            scope_score = SCOPE_SPECIFICITY[MemoryScope.USER_GAME]
            recent = recency_score(
                slang, at=at, half_life_days=self._half_life_days
            )
            combined = self._combined_score(
                model_score=safe_model_score,
                scope_score=scope_score,
                importance=slang.importance,
                confidence=slang.confidence,
                recency=recent,
            )
            hits.append(
                GameSlangHit(
                    slang=slang,
                    embedding_similarity=item.embedding_similarity,
                    rerank_score=safe_model_score,
                    scope_score=scope_score,
                    recency_score=recent,
                    combined_score=combined,
                )
            )
        hits.sort(key=lambda item: item.combined_score, reverse=True)
        return hits

    def _combined_score(
        self,
        *,
        model_score: float,
        scope_score: float,
        importance: float,
        confidence: float,
        recency: float,
    ) -> float:
        return (
            self._weights.semantic * model_score
            + self._weights.scope * scope_score
            + self._weights.importance * importance
            + self._weights.confidence * confidence
            + self._weights.recency * recency
        )

    @staticmethod
    def _safe_model_score(value: float, *, fallback: float) -> float:
        numeric_score = float(value)
        if not math.isfinite(numeric_score):
            numeric_score = fallback
        return max(0.0, min(1.0, numeric_score))

    async def _memory_embeddings(
        self, memories: list[StoredMemory]
    ) -> list[tuple[float, ...]]:
        return await self._document_embeddings(
            documents=memories,
            text=self._memory_document_text,
        )

    async def _knowledge_embeddings(
        self, knowledge: list[StoredGameKnowledge]
    ) -> list[tuple[float, ...]]:
        return await self._document_embeddings(
            documents=knowledge,
            text=self._knowledge_document_text,
        )

    async def _slang_embeddings(
        self, slang: list[StoredGameSlang]
    ) -> list[tuple[float, ...]]:
        return await self._document_embeddings(
            documents=slang,
            text=self._slang_document_text,
        )

    async def _document_embeddings(self, *, documents, text):
        embeddings: list[tuple[float, ...] | None] = []
        missing_texts: list[str] = []
        missing_indices: list[int] = []
        for index, document in enumerate(documents):
            if (
                document.embedding
                and document.embedding_model == self._embedder.model_name
            ):
                embeddings.append(document.embedding)
            else:
                embeddings.append(None)
                missing_indices.append(index)
                missing_texts.append(text(document))
        if missing_texts:
            generated = await self._embedder.embed(missing_texts)
            if len(generated) != len(missing_texts):
                raise RuntimeError("embedder returned the wrong number of vectors")
            for index, vector in zip(missing_indices, generated, strict=True):
                embeddings[index] = vector
        return [item for item in embeddings if item is not None]

    @staticmethod
    def _memory_document_text(memory: StoredMemory) -> str:
        return f"{memory.key.slot}: {memory.value}. {memory.content}"

    @staticmethod
    def _knowledge_document_text(knowledge: StoredGameKnowledge) -> str:
        return (
            f"{knowledge.category} {knowledge.subcategory} "
            f"{' '.join(knowledge.tags)} {knowledge.title}. {knowledge.content}"
        )

    @staticmethod
    def _slang_document_text(slang: StoredGameSlang) -> str:
        return (
            f"{slang.category_label} {slang.category} "
            f"{' '.join(slang.tags)} {slang.term}. {slang.chinese_name}. "
            f"{slang.meaning}"
        )

    def _no_semantic_result(
        self,
        started: float,
        *,
        eligible_count: int,
        game_knowledge_eligible_count: int,
        game_slang_eligible_count: int,
        toxic_phrase_hits: tuple[ToxicPhraseHit, ...],
        anger_score: float,
        explicit_toxic_request: bool,
    ) -> RetrievalResult:
        return RetrievalResult(
            hits=(),
            game_knowledge_hit=None,
            game_slang_hit=None,
            toxic_phrase_hits=toxic_phrase_hits,
            context=self._context_formatter.format(
                [], None, None, toxic_phrase_hits
            ),
            eligible_count=eligible_count,
            semantic_candidate_count=0,
            game_knowledge_eligible_count=game_knowledge_eligible_count,
            game_knowledge_semantic_candidate_count=0,
            game_slang_eligible_count=game_slang_eligible_count,
            game_slang_semantic_candidate_count=0,
            toxic_phrase_eligible_count=len(toxic_phrase_hits),
            toxic_phrase_semantic_candidate_count=0,
            anger_score=anger_score,
            explicit_toxic_request=explicit_toxic_request,
            latency_ms=(perf_counter() - started) * 1_000,
            reranker_model=self._reranker.model_name,
            reranker_succeeded=True,
        )
