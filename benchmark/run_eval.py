from __future__ import annotations

import argparse
import asyncio
import json
import statistics
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import perf_counter

from dotenv import load_dotenv

from scoped_memory.embeddings.dashscope import DashScopeEmbeddingProvider
from scoped_memory.embeddings.hashing import HashingEmbeddingProvider
from scoped_memory.models import MemoryCandidate, MemoryScope
from scoped_memory.reranking.local import LocalLexicalReranker
from scoped_memory.reranking.qwen import QwenReranker
from scoped_memory.retrieval.models import RetrievalQuery
from scoped_memory.retrieval.service import MemoryRetrievalService
from scoped_memory.storage.in_memory import InMemoryMemoryRepository


async def evaluate(dataset: Path, *, live: bool) -> dict[str, object]:
    payload = json.loads(dataset.read_text())
    now = datetime.now(timezone.utc)
    if live:
        embedder = DashScopeEmbeddingProvider.from_env()
        reranker = QwenReranker.from_env()
    else:
        embedder = HashingEmbeddingProvider()
        reranker = LocalLexicalReranker()
    repository = InMemoryMemoryRepository()
    memory_ids: dict[str, str] = {}
    source_ids: dict[str, str] = {}
    candidates = []
    for raw in payload["memories"]:
        candidate = MemoryCandidate(
            user_id=raw["user_id"],
            scope=MemoryScope(raw["scope"]),
            slot=raw["slot"],
            value=raw["value"],
            content=raw["content"],
            confidence=raw["confidence"],
            importance=raw["importance"],
            game_id=raw.get("game_id"),
            teammate_id=raw.get("teammate_id"),
            source_event_ids=(f"eval-{raw['id']}",),
        )
        candidates.append((raw, candidate))
    vectors = await embedder.embed(
        [f"{item.slot}: {item.value}. {item.content}" for _, item in candidates]
    )
    for (raw, candidate), vector in zip(candidates, vectors, strict=True):
        stored = repository.upsert(
            candidate,
            now=now - timedelta(days=7),
            expires_at=(now if raw.get("expired") else None),
            embedding=vector,
            embedding_model=embedder.model_name,
        )
        memory_ids[raw["id"]] = stored.memory_id
        source_ids[stored.memory_id] = raw["id"]

    service = MemoryRetrievalService(
        repository=repository,
        embedder=embedder,
        reranker=reranker,
    )
    relevant_queries = 0
    recall_1 = 0
    recall_3 = 0
    abstention_queries = 0
    correct_abstentions = 0
    forbidden_hits = 0
    returned_hits = 0
    latencies = []
    details = []
    started = perf_counter()
    for raw in payload["queries"]:
        result = await service.retrieve(
            RetrievalQuery(
                user_id=raw["user_id"],
                text=raw["text"],
                game_id=raw.get("game_id"),
                teammate_ids=tuple(raw.get("teammate_ids", [])),
                top_k=3,
                semantic_top_n=10,
                min_score=raw.get("min_score", 0.35),
            ),
            at=now,
        )
        latencies.append(result.latency_ms)
        ids = [source_ids[hit.memory.memory_id] for hit in result.hits]
        returned_hits += len(ids)
        forbidden = set(raw.get("forbidden", []))
        forbidden_hits += len(forbidden & set(ids))
        expected = raw.get("expected")
        if expected is None:
            abstention_queries += 1
            correct_abstentions += not ids
        else:
            relevant_queries += 1
            recall_1 += bool(ids and ids[0] == expected)
            recall_3 += expected in ids
        details.append({"query": raw["text"], "expected": expected, "hits": ids})
    elapsed = perf_counter() - started
    ordered = sorted(latencies)
    p95 = ordered[max(0, int(len(ordered) * 0.95) - 1)]
    return {
        "mode": "live-qwen" if live else "offline-local",
        "memories": len(candidates),
        "queries": len(payload["queries"]),
        "recall_at_1": recall_1 / relevant_queries,
        "recall_at_3": recall_3 / relevant_queries,
        "abstention_accuracy": correct_abstentions / abstention_queries,
        "forbidden_hit_rate": forbidden_hits / max(1, returned_hits),
        "latency_ms": {"mean": statistics.fmean(latencies), "p95": p95},
        "queries_per_second": len(payload["queries"]) / elapsed,
        "providers": {
            "embedding": embedder.model_name,
            "reranker": reranker.model_name,
        },
        "details": details,
    }


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("benchmark/data/eval_cases.json"),
    )
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    print(json.dumps(asyncio.run(evaluate(args.dataset, live=args.live)), indent=2))


if __name__ == "__main__":
    main()
