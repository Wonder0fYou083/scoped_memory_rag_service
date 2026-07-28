from __future__ import annotations

import argparse
import asyncio
import json
import statistics
from datetime import datetime, timedelta, timezone
from time import perf_counter

from scoped_memory.embeddings.hashing import HashingEmbeddingProvider
from scoped_memory.embeddings.dashscope import DashScopeEmbeddingProvider
from scoped_memory.models import MemoryCandidate, MemoryScope
from scoped_memory.reranking.local import LocalLexicalReranker
from scoped_memory.reranking.qwen import QwenReranker
from scoped_memory.retrieval.models import RetrievalQuery
from scoped_memory.retrieval.service import MemoryRetrievalService
from scoped_memory.storage.in_memory import InMemoryMemoryRepository


TOPICS = (
    ("preferred_role", "sniper"),
    ("play_style", "defensive"),
    ("communication", "concise"),
    ("weapon", "shotgun"),
    ("map", "harbor"),
    ("strategy", "flanking"),
    ("schedule", "weekends"),
    ("language", "english"),
)


def percentile(values: list[float], percentage: float) -> float:
    ordered = sorted(values)
    position = max(0, min(len(ordered) - 1, int(len(ordered) * percentage) - 1))
    return ordered[position]


async def run(users: int, repetitions: int, *, live: bool = False) -> dict[str, object]:
    now = datetime(2026, 7, 27, tzinfo=timezone.utc)
    repository = InMemoryMemoryRepository()
    if live:
        embedder = DashScopeEmbeddingProvider.from_env()
        reranker = QwenReranker.from_env()
    else:
        embedder = HashingEmbeddingProvider(dimensions=256)
        reranker = LocalLexicalReranker()

    records: list[tuple[MemoryCandidate, tuple[float, ...]]] = []
    for user_id in range(1, users + 1):
        for index, (slot, value) in enumerate(TOPICS):
            candidate = MemoryCandidate(
                user_id=user_id,
                scope=MemoryScope.USER_GLOBAL,
                slot=slot,
                value=value,
                content=f"User prefers {value} for {slot.replace('_', ' ')}.",
                confidence=0.85 + (index % 3) * 0.05,
                importance=0.75 + (index % 2) * 0.1,
                source_event_ids=(f"u{user_id}-e{index}",),
            )
            records.append((candidate, ()))
        expired = MemoryCandidate(
            user_id=user_id,
            scope=MemoryScope.USER_GLOBAL,
            slot="old_secret",
            value="should_not_leak",
            content="Expired secret should_not_leak.",
            confidence=1,
            importance=1,
            source_event_ids=(f"u{user_id}-expired",),
        )
        records.append((expired, ()))

    vectors = await embedder.embed(
        [f"{item.slot}: {item.value}. {item.content}" for item, _ in records]
    )
    for (candidate, _), vector in zip(records, vectors, strict=True):
        repository.upsert(
            candidate,
            now=now - timedelta(days=7),
            expires_at=(now if candidate.slot == "old_secret" else None),
            embedding=vector,
            embedding_model=embedder.model_name,
        )

    service = MemoryRetrievalService(
        repository=repository,
        embedder=embedder,
        reranker=reranker,
    )
    latencies: list[float] = []
    recall_at_1 = 0
    recall_at_3 = 0
    reciprocal_rank = 0.0
    leakage_hits = 0
    expired_hits = 0
    query_count = 0
    benchmark_started = perf_counter()
    for _ in range(repetitions):
        for user_id in range(1, users + 1):
            for slot, value in TOPICS:
                query_count += 1
                result = await service.retrieve(
                    RetrievalQuery(
                        user_id=user_id,
                        text=f"What does the user prefer about {value}?",
                        top_k=3,
                        semantic_top_n=8,
                        min_score=0.25,
                    ),
                    at=now,
                )
                latencies.append(result.latency_ms)
                slots = [hit.memory.key.slot for hit in result.hits]
                if slots and slots[0] == slot:
                    recall_at_1 += 1
                if slot in slots:
                    recall_at_3 += 1
                    reciprocal_rank += 1.0 / (slots.index(slot) + 1)
                leakage_hits += sum(
                    hit.memory.key.user_id != user_id for hit in result.hits
                )
                expired_hits += sum(
                    hit.memory.key.slot == "old_secret" for hit in result.hits
                )
    elapsed = perf_counter() - benchmark_started
    total_hits = query_count * 3
    return {
        "benchmark": (
            "live-qwen-retrieval" if live else "offline-deterministic-retrieval"
        ),
        "corpus_memories": len(repository),
        "users": users,
        "queries": query_count,
        "recall_at_1": recall_at_1 / query_count,
        "recall_at_3": recall_at_3 / query_count,
        "mrr": reciprocal_rank / query_count,
        "latency_ms": {
            "mean": statistics.fmean(latencies),
            "p50": percentile(latencies, 0.50),
            "p95": percentile(latencies, 0.95),
            "p99": percentile(latencies, 0.99),
        },
        "serial_queries_per_second": query_count / elapsed,
        "cross_user_leakage_rate": leakage_hits / total_hits,
        "expired_memory_hit_rate": expired_hits / total_hits,
        "providers": {
            "embedding": embedder.model_name,
            "reranker": reranker.model_name,
        },
        "note": (
            "Includes Alibaba embedding and Qwen rerank network calls."
            if live
            else "Offline baseline excludes network model latency and quality."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--users", type=int, default=100)
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument(
        "--live",
        action="store_true",
        help="Use text-embedding-v4 and qwen3-rerank; requires DASHSCOPE_API_KEY.",
    )
    args = parser.parse_args()
    if args.users <= 0 or args.repetitions <= 0:
        raise SystemExit("users and repetitions must be positive")
    print(
        json.dumps(
            asyncio.run(run(args.users, args.repetitions, live=args.live)),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
