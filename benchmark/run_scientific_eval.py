from __future__ import annotations

import argparse
import asyncio
import json
import statistics
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import perf_counter

from dotenv import load_dotenv

from scientific_cases import SyntheticCase, build_cases
from scoped_memory.embeddings.dashscope import DashScopeEmbeddingProvider
from scoped_memory.embeddings.hashing import HashingEmbeddingProvider
from scoped_memory.extraction.deepseek import DeepSeekMemoryExtractor
from scoped_memory.extraction.deepseek import MemoryExtractionError
from scoped_memory.models import StoredMemory
from scoped_memory.policies.canonicalization import RuleBasedCanonicalizer
from scoped_memory.reranking.local import LocalLexicalReranker
from scoped_memory.reranking.qwen import QwenReranker
from scoped_memory.retrieval.filters import ScopeFilter
from scoped_memory.retrieval.scoring import normalized_cosine, recency_score
from scoped_memory.retrieval.service import MemoryRetrievalService
from scoped_memory.storage.in_memory import InMemoryMemoryRepository


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, min(len(ordered) - 1, int(len(ordered) * fraction) - 1))]


def valid_for(memory: StoredMemory, case: SyntheticCase, at: datetime) -> bool:
    if case.query is None:
        return False
    return bool(ScopeFilter().apply([memory], query=case.query, at=at))


async def evaluate_retrieval(
    cases: list[SyntheticCase], *, live: bool
) -> dict[str, object]:
    positives = [case for case in cases if case.expected and case.query]
    now = datetime.now(timezone.utc)
    if live:
        embedder = DashScopeEmbeddingProvider.from_env()
        reranker = QwenReranker.from_env()
    else:
        embedder = HashingEmbeddingProvider()
        reranker = LocalLexicalReranker()
    repository = InMemoryMemoryRepository()
    candidates = [case.expected for case in positives if case.expected]
    texts = [f"{item.slot}: {item.value}. {item.content}" for item in candidates]
    vectors = await embedder.embed(texts)
    query_vectors = await embedder.embed([case.query.text for case in positives])
    memories: list[StoredMemory] = []
    vector_by_id: dict[str, tuple[float, ...]] = {}
    for index, (candidate, vector) in enumerate(zip(candidates, vectors, strict=True)):
        age_days = index % 60
        stored = repository.upsert(
            candidate,
            now=now - timedelta(days=age_days),
            embedding=vector,
            embedding_model=embedder.model_name,
        )
        memories.append(stored)
        vector_by_id[stored.memory_id] = vector
        repository.upsert(
            candidate,
            now=now - timedelta(days=age_days),
            embedding=vector,
            embedding_model=embedder.model_name,
        )
    service = MemoryRetrievalService(
        repository=repository, embedder=embedder, reranker=reranker
    )
    metrics: dict[str, dict[str, object]] = {
        name: {"recall_1": 0, "recall_5": 0, "forbidden": 0, "hits": 0, "latencies": []}
        for name in ("vector_only", "vector_scope", "scope_importance_decay", "final_reranked")
    }

    reranker_failures = 0
    for case, query_vector in zip(positives, query_vectors, strict=True):
        expected_id = repository.get(case.expected.to_key()).memory_id
        started = perf_counter()
        vector_ranked = sorted(
            memories,
            key=lambda memory: normalized_cosine(query_vector, vector_by_id[memory.memory_id]),
            reverse=True,
        )
        vector_latency = (perf_counter() - started) * 1_000
        started = perf_counter()
        eligible = ScopeFilter().apply(memories, query=case.query, at=now)
        scoped_ranked = sorted(
            eligible,
            key=lambda memory: normalized_cosine(query_vector, vector_by_id[memory.memory_id]),
            reverse=True,
        )
        scope_latency = (perf_counter() - started) * 1_000
        started = perf_counter()
        enriched_ranked = sorted(
            eligible,
            key=lambda memory: (
                0.7 * normalized_cosine(query_vector, vector_by_id[memory.memory_id])
                + 0.2 * memory.importance
                + 0.1 * recency_score(memory, at=now, half_life_days=30)
            ),
            reverse=True,
        )
        enriched_latency = (perf_counter() - started) * 1_000
        started = perf_counter()
        final = await service.retrieve(case.query, at=now)
        reranker_failures += not final.reranker_succeeded
        final_latency = (perf_counter() - started) * 1_000
        variants = {
            "vector_only": (vector_ranked[:5], vector_latency),
            "vector_scope": (scoped_ranked[:5], scope_latency),
            "scope_importance_decay": (enriched_ranked[:5], enriched_latency),
            "final_reranked": ([hit.memory for hit in final.hits], final_latency),
        }
        for name, (hits, latency) in variants.items():
            ids = [item.memory_id for item in hits]
            item = metrics[name]
            item["recall_1"] += bool(ids and ids[0] == expected_id)
            item["recall_5"] += expected_id in ids
            item["forbidden"] += sum(not valid_for(hit, case, now) for hit in hits)
            item["hits"] += len(hits)
            item["latencies"].append(latency)

    concurrency_limit = 10 if live else len(positives)
    semaphore = asyncio.Semaphore(concurrency_limit)

    async def concurrent_query(case: SyntheticCase):
        async with semaphore:
            return await service.retrieve(case.query, at=now)

    concurrent_started = perf_counter()
    concurrent_results = await asyncio.gather(
        *(concurrent_query(case) for case in positives)
    )
    concurrent_elapsed = perf_counter() - concurrent_started
    output: dict[str, object] = {}
    for name, raw in metrics.items():
        latencies = raw.pop("latencies")
        output[name] = {
            "recall_at_1": raw["recall_1"] / len(positives),
            "recall_at_5": raw["recall_5"] / len(positives),
            "forbidden_scope_hit_rate": raw["forbidden"] / max(1, raw["hits"]),
            "p50_latency_ms": percentile(latencies, 0.50),
            "p95_latency_ms": percentile(latencies, 0.95),
        }
    stored_keys = [memory.key for memory in repository.list_all(user_id=10_001)]
    del stored_keys  # duplicate rate below is global and based on all generated keys
    unique_keys = {memory.key for memory in memories}
    return {
        "mode": "live-dashscope-in-memory" if live else "offline-deterministic-in-memory",
        "providers": {
            "embedding": embedder.model_name,
            "reranker": reranker.model_name,
        },
        "latency_note": (
            "Baseline latency excludes batched embedding; final latency includes query embedding and reranking. PostgreSQL I/O is measured separately."
        ),
        "cases": len(cases),
        "retrieval_queries": len(positives),
        "stored_memories": len(memories),
        "duplicate_memory_rate": 1 - len(unique_keys) / len(memories),
        "upsert_writes": len(memories) * 2,
        "upsert_collapsed": len(memories),
        "reranker_failures": reranker_failures,
        "variants": output,
        "concurrency": {
            "requests": len(concurrent_results),
            "concurrency_limit": concurrency_limit,
            "wall_time_ms": concurrent_elapsed * 1_000,
            "requests_per_second": len(concurrent_results) / concurrent_elapsed,
            "p95_request_latency_ms": percentile(
                [result.latency_ms for result in concurrent_results], 0.95
            ),
        },
    }


async def evaluate_extraction(
    cases: list[SyntheticCase],
    *,
    cache_hit_price: float | None,
    cache_miss_price: float | None,
    output_price: float | None,
    pricing_source: str | None,
    pricing_as_of: str | None,
) -> dict[str, object]:
    extractor = DeepSeekMemoryExtractor.from_env()
    canonicalizer = RuleBasedCanonicalizer()
    predicted = true_positive = expected_total = correct_scope = correct_slot = 0
    failures = 0
    latencies: list[float] = []
    prompt_tokens = completion_tokens = 0
    cache_hit_tokens = cache_miss_tokens = 0
    for case in cases:
        started = perf_counter()
        try:
            result = [
                canonicalizer.canonicalize(item)
                for item in await extractor.extract(case.session, case.events)
            ]
        except MemoryExtractionError:
            failures += 1
            result = []
        latencies.append((perf_counter() - started) * 1_000)
        predicted += len(result)
        expected_total += case.expected is not None
        if case.expected is not None:
            semantic_matches = [item for item in result if item.value == case.expected.value]
            true_positive += bool(semantic_matches)
            correct_scope += any(
                item.scope == case.expected.scope for item in semantic_matches
            )
            correct_slot += any(
                item.slot == case.expected.slot for item in semantic_matches
            )
        usage = extractor.last_usage
        if usage is not None:
            prompt_tokens += usage.prompt_tokens
            completion_tokens += usage.completion_tokens
            cache_hit_tokens += usage.prompt_cache_hit_tokens
            cache_miss_tokens += usage.prompt_cache_miss_tokens
    estimated_cost = None
    if (
        cache_hit_price is not None
        and cache_miss_price is not None
        and output_price is not None
    ):
        estimated_cost = (
            cache_hit_tokens * cache_hit_price
            + cache_miss_tokens * cache_miss_price
            + completion_tokens * output_price
        ) / 1_000_000
    return {
        "cases": len(cases),
        "expected_memories": expected_total,
        "predicted_memories": predicted,
        "provider_or_schema_failures": failures,
        "precision": true_positive / max(1, predicted),
        "recall": true_positive / max(1, expected_total),
        "scope_classification_accuracy": correct_scope / max(1, true_positive),
        "slot_canonicalization_accuracy": correct_slot / max(1, true_positive),
        "latency_ms": {
            "p50": percentile(latencies, 0.50),
            "p95": percentile(latencies, 0.95),
            "mean": statistics.fmean(latencies),
        },
        "tokens": {
            "prompt": prompt_tokens,
            "prompt_cache_hit": cache_hit_tokens,
            "prompt_cache_miss": cache_miss_tokens,
            "prompt_unclassified": max(
                0, prompt_tokens - cache_hit_tokens - cache_miss_tokens
            ),
            "completion": completion_tokens,
            "total": prompt_tokens + completion_tokens,
            "per_session": (prompt_tokens + completion_tokens) / len(cases),
        },
        "estimated_cost_usd": estimated_cost,
        "estimated_cost_usd_per_session": (
            estimated_cost / len(cases) if estimated_cost is not None else None
        ),
        "prices_per_million_tokens_usd": {
            "cache_hit_input": cache_hit_price,
            "cache_miss_input": cache_miss_price,
            "output": output_price,
        },
        "pricing_source": pricing_source,
        "pricing_as_of": pricing_as_of,
        "pricing_note": (
            "Cost uses measured cache-hit, cache-miss, and output tokens."
            if estimated_cost is not None
            else "Measured tokens; cost is null unless explicit prices are supplied."
        ),
    }


async def run(args) -> dict[str, object]:
    cases = build_cases()
    result = {
        "benchmark": "scientific-scoped-memory-evaluation",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "retrieval": await evaluate_retrieval(cases, live=args.live_retrieval),
        "extraction": None,
    }
    if args.live_extraction:
        result["extraction"] = await evaluate_extraction(
            cases[: args.max_extraction_cases] if args.max_extraction_cases else cases,
            cache_hit_price=args.cache_hit_price_per_million,
            cache_miss_price=args.cache_miss_price_per_million,
            output_price=args.output_price_per_million,
            pricing_source=args.pricing_source,
            pricing_as_of=args.pricing_as_of,
        )
    return result


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("--live-extraction", action="store_true")
    parser.add_argument("--live-retrieval", action="store_true")
    parser.add_argument("--max-extraction-cases", type=int)
    parser.add_argument("--cache-hit-price-per-million", type=float)
    parser.add_argument("--cache-miss-price-per-million", type=float)
    parser.add_argument("--output-price-per-million", type=float)
    parser.add_argument("--pricing-source")
    parser.add_argument("--pricing-as-of")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = asyncio.run(run(args))
    rendered = json.dumps(result, indent=2)
    print(rendered)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
