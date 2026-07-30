from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import math
import asyncio
from time import perf_counter

from scoped_memory.embeddings.base import EmbeddingProvider
from scoped_memory.models import StoredMemory
from scoped_memory.reranking.base import Reranker
from scoped_memory.retrieval.context import PromptContextFormatter
from scoped_memory.retrieval.filters import ScopeFilter
from scoped_memory.retrieval.models import (
    RetrievalHit,
    RetrievalQuery,
    RetrievalResult,
    RetrievalWeights,
)
from scoped_memory.retrieval.scoring import (
    SCOPE_SPECIFICITY,
    normalized_cosine,
    recency_score,
)
from scoped_memory.storage.base import MemoryRepository, VectorSearchRepository


@dataclass(slots=True, frozen=True)
class _SemanticCandidate:
    memory: StoredMemory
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
    ) -> None:
        if half_life_days <= 0:
            raise ValueError("half_life_days must be positive")
        self._repository = repository
        self._embedder = embedder
        self._reranker = reranker
        self._weights = weights
        self._half_life_days = half_life_days
        self._scope_filter = scope_filter or ScopeFilter()
        self._context_formatter = context_formatter or PromptContextFormatter()
        self._allow_reranker_fallback = allow_reranker_fallback

    async def retrieve(
        self, query: RetrievalQuery, *, at: datetime
    ) -> RetrievalResult:
        started = perf_counter()
        vector_repository = isinstance(self._repository, VectorSearchRepository)
        eligible: list[StoredMemory] | None = None
        if not vector_repository:
            active = await asyncio.to_thread(
                self._repository.list_active, user_id=query.user_id, at=at
            )
            eligible = self._scope_filter.apply(active, query=query, at=at)
            if not eligible:
                return self._empty_result(started, eligible_count=0)
        query_vectors = await self._embedder.embed([query.text])
        if len(query_vectors) != 1:
            raise RuntimeError("embedder returned the wrong number of query vectors")
        query_embedding = query_vectors[0]
        if vector_repository:
            search = await asyncio.to_thread(
                self._repository.semantic_search,
                user_id=query.user_id,
                at=at,
                game_id=query.game_id,
                teammate_ids=query.teammate_ids,
                query_embedding=query_embedding,
                embedding_model=self._embedder.model_name,
                limit=query.semantic_top_n,
            )
            eligible_count = search.eligible_count
            semantic = [
                _SemanticCandidate(item.memory, item.similarity)
                for item in search.matches
            ]
        else:
            assert eligible is not None
            eligible_count = len(eligible)
            document_embeddings = await self._document_embeddings(eligible)
            semantic = sorted(
                (
                    _SemanticCandidate(
                        memory=memory,
                        embedding_similarity=normalized_cosine(
                            query_embedding, document_embedding
                        ),
                    )
                    for memory, document_embedding in zip(
                        eligible, document_embeddings, strict=True
                    )
                ),
                key=lambda item: item.embedding_similarity,
                reverse=True,
            )[: query.semantic_top_n]
        if not semantic:
            return self._empty_result(started, eligible_count=eligible_count)

        documents = [self._document_text(item.memory) for item in semantic]
        reranker_succeeded = True
        try:
            rerank_scores = await self._reranker.score(query.text, documents)
            if len(rerank_scores) != len(semantic):
                raise RuntimeError("reranker returned the wrong number of scores")
        except Exception:
            if not self._allow_reranker_fallback:
                raise
            reranker_succeeded = False
            rerank_scores = [item.embedding_similarity for item in semantic]

        hits = []
        for item, model_score in zip(semantic, rerank_scores, strict=True):
            numeric_score = float(model_score)
            if not math.isfinite(numeric_score):
                numeric_score = item.embedding_similarity
            safe_model_score = max(0.0, min(1.0, numeric_score))
            memory = item.memory
            scope_score = SCOPE_SPECIFICITY[memory.key.scope]
            recent = recency_score(
                memory, at=at, half_life_days=self._half_life_days
            )
            combined = (
                self._weights.semantic * safe_model_score
                + self._weights.scope * scope_score
                + self._weights.importance * memory.importance
                + self._weights.confidence * memory.confidence
                + self._weights.recency * recent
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
        final_hits = hits[: query.top_k]
        return RetrievalResult(
            hits=tuple(final_hits),
            context=self._context_formatter.format(final_hits),
            eligible_count=eligible_count,
            semantic_candidate_count=len(semantic),
            latency_ms=(perf_counter() - started) * 1_000,
            reranker_model=self._reranker.model_name,
            reranker_succeeded=reranker_succeeded,
        )

    async def _document_embeddings(
        self, memories: list[StoredMemory]
    ) -> list[tuple[float, ...]]:
        embeddings: list[tuple[float, ...] | None] = []
        missing_texts: list[str] = []
        missing_indices: list[int] = []
        for index, memory in enumerate(memories):
            if memory.embedding and memory.embedding_model == self._embedder.model_name:
                embeddings.append(memory.embedding)
            else:
                embeddings.append(None)
                missing_indices.append(index)
                missing_texts.append(self._document_text(memory))
        if missing_texts:
            generated = await self._embedder.embed(missing_texts)
            for index, vector in zip(missing_indices, generated, strict=True):
                embeddings[index] = vector
        return [item for item in embeddings if item is not None]

    @staticmethod
    def _document_text(memory: StoredMemory) -> str:
        return f"{memory.key.slot}: {memory.value}. {memory.content}"

    def _empty_result(self, started: float, *, eligible_count: int) -> RetrievalResult:
        return RetrievalResult(
            hits=(),
            context="",
            eligible_count=eligible_count,
            semantic_candidate_count=0,
            latency_ms=(perf_counter() - started) * 1_000,
            reranker_model=self._reranker.model_name,
            reranker_succeeded=True,
        )
