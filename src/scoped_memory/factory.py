from __future__ import annotations

from dataclasses import dataclass

from scoped_memory.config import Settings
from scoped_memory.embeddings.dashscope import DashScopeEmbeddingProvider
from scoped_memory.embeddings.hashing import HashingEmbeddingProvider
from scoped_memory.extraction.deepseek import DeepSeekMemoryExtractor
from scoped_memory.policies.selective import SelectiveMemoryPolicy
from scoped_memory.reranking.local import LocalLexicalReranker
from scoped_memory.reranking.qwen import QwenReranker
from scoped_memory.retrieval.service import MemoryRetrievalService
from scoped_memory.retrieval.keyed_service import (
    KeyedMemoryRetrievalService,
    RetrievalModeService,
)
from scoped_memory.retrieval.router import OnnxQueryRouter
from scoped_memory.service import SessionMemoryService
from scoped_memory.storage.sqlite import SQLiteMemoryRepository
from scoped_memory.storage.postgres import PostgresMemoryRepository
from scoped_memory.storage.base import MemoryRepository
from scoped_memory.observability import MetricsRegistry, configure_logging
from scoped_memory.rate_limit import SlidingWindowRateLimiter
from scoped_memory.security import TokenService
from scoped_memory.lifecycle import MemoryLifecycleService


@dataclass(slots=True)
class ServiceContainer:
    memory: SessionMemoryService
    retrieval: RetrievalModeService
    repository: MemoryRepository
    api_key: str | None = None
    mode: str = "production"
    token_service: TokenService | None = None
    rate_limiter: SlidingWindowRateLimiter | None = None
    metrics: MetricsRegistry | None = None
    lifecycle: MemoryLifecycleService | None = None

    def close(self) -> None:
        close = getattr(self.repository, "close", None)
        if callable(close):
            close()


def build_services(settings: Settings | None = None) -> ServiceContainer:
    settings = settings or Settings.from_env()
    configure_logging(settings.log_level)
    repository: MemoryRepository
    if settings.database_url:
        repository = PostgresMemoryRepository(
            settings.database_url,
            vector_dimensions=settings.vector_dimensions,
        )
    else:
        repository = SQLiteMemoryRepository(settings.database_path)
    extractor = DeepSeekMemoryExtractor.from_env()
    if settings.offline:
        embedder = HashingEmbeddingProvider()
        reranker = LocalLexicalReranker()
        mode = "offline-retrieval"
    else:
        embedder = DashScopeEmbeddingProvider.from_env()
        reranker = QwenReranker.from_env()
        mode = "production"
    memory = SessionMemoryService(
        extractor=extractor,
        policy=SelectiveMemoryPolicy(),
        repository=repository,
        embedder=embedder,
    )
    vector_retrieval = MemoryRetrievalService(
        repository=repository,
        embedder=embedder,
        reranker=reranker,
        half_life_days=settings.retrieval_half_life_days,
        anger_threshold=settings.anger_threshold,
        allow_reranker_fallback=settings.allow_reranker_fallback,
    )
    classifier = (
        OnnxQueryRouter(
            settings.router_model_path,
            confidence_threshold=settings.router_confidence_threshold,
        )
        if settings.router_model_path is not None
        else None
    )
    keyed_retrieval = KeyedMemoryRetrievalService(
        repository=repository,
        classifier=classifier,
        classifier_timeout_ms=settings.router_timeout_ms,
        alias_confidence_threshold=settings.router_confidence_threshold,
        fallback_cap=settings.keyed_fallback_cap,
        half_life_days=settings.retrieval_half_life_days,
        anger_threshold=settings.anger_threshold,
    )
    retrieval = RetrievalModeService(
        mode=settings.retrieval_mode,
        vector=vector_retrieval,
        keyed=keyed_retrieval,
        shadow_sample_rate=settings.shadow_sample_rate,
    )
    lifecycle = MemoryLifecycleService(repository=repository, embedder=embedder)
    return ServiceContainer(
        memory=memory,
        retrieval=retrieval,
        repository=repository,
        api_key=settings.api_key,
        mode=f"{mode}:{settings.retrieval_mode}",
        token_service=(
            TokenService(
                secret=settings.jwt_secret,
                issuer=settings.jwt_issuer,
                audience=settings.jwt_audience,
            )
            if settings.jwt_secret
            else None
        ),
        rate_limiter=SlidingWindowRateLimiter(settings.requests_per_minute),
        metrics=MetricsRegistry(),
        lifecycle=lifecycle,
    )
