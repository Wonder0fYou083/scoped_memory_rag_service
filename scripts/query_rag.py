#!/usr/bin/env python3
"""Run one read-only retrieval against the local scoped-memory database."""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path

from dotenv import load_dotenv

from scoped_memory.embeddings.dashscope import DashScopeEmbeddingProvider
from scoped_memory.reranking.qwen import QwenReranker
from scoped_memory.retrieval.models import RetrievalQuery
from scoped_memory.retrieval.service import MemoryRetrievalService
from scoped_memory.storage.sqlite import SQLiteMemoryRepository


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATABASE = PROJECT_ROOT / "data" / "scoped_memory.sqlite3"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect the exact records recalled for one prompt."
    )
    parser.add_argument("prompt")
    parser.add_argument("--user-id", type=int, default=105)
    parser.add_argument("--game-id", default="valorant")
    parser.add_argument("--teammate-id", type=int, action="append", default=[])
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--semantic-top-n", type=int, default=20)
    parser.add_argument("--min-score", type=float, default=0.35)
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    return parser.parse_args()


def scores(hit) -> dict[str, float]:
    output = {
        "embedding_similarity": (
            round(hit.embedding_similarity, 6)
            if hit.embedding_similarity is not None else None
        ),
        "rerank_score": (
            round(hit.rerank_score, 6) if hit.rerank_score is not None else None
        ),
        "combined_score": round(hit.combined_score, 6),
    }
    if hasattr(hit, "scope_score"):
        output["scope_score"] = round(hit.scope_score, 6)
    if hasattr(hit, "recency_score"):
        output["recency_score"] = round(hit.recency_score, 6)
    return output


async def run(args: argparse.Namespace) -> dict:
    load_dotenv(PROJECT_ROOT / ".env")
    database = args.database.expanduser().resolve()
    repository = SQLiteMemoryRepository(database)
    try:
        service = MemoryRetrievalService(
            repository=repository,
            embedder=DashScopeEmbeddingProvider.from_env(),
            reranker=QwenReranker.from_env(),
            anger_threshold=float(
                os.environ.get("SCOPED_MEMORY_ANGER_THRESHOLD", "0.20")
            ),
        )
        query = RetrievalQuery(
            user_id=args.user_id,
            text=args.prompt,
            game_id=args.game_id,
            teammate_ids=tuple(args.teammate_id),
            top_k=args.top_k,
            semantic_top_n=args.semantic_top_n,
            min_score=args.min_score,
        )
        result = await service.retrieve(query, at=datetime.now(timezone.utc))
    finally:
        repository.close()

    memories = []
    for hit in result.hits:
        memory = hit.memory
        memories.append(
            {
                "memory_id": memory.memory_id,
                "scope": memory.key.scope.value,
                "slot": memory.key.slot,
                "value": memory.value,
                "content": memory.content,
                "game_id": memory.key.game_id,
                "teammate_id": memory.key.teammate_id,
                "confidence": memory.confidence,
                "importance": memory.importance,
                "scores": scores(hit),
            }
        )

    knowledge = None
    if result.game_knowledge_hit is not None:
        hit = result.game_knowledge_hit
        item = hit.knowledge
        knowledge = {
            "knowledge_id": item.knowledge_id,
            "category": item.category,
            "subcategory": item.subcategory,
            "title": item.title,
            "content": item.content,
            "tags": item.tags,
            "source_url": item.source_url,
            "scores": scores(hit),
        }

    slang = None
    if result.game_slang_hit is not None:
        hit = result.game_slang_hit
        item = hit.slang
        slang = {
            "slang_id": item.slang_id,
            "term": item.term,
            "chinese_name": item.chinese_name,
            "meaning": item.meaning,
            "category": item.category,
            "category_label": item.category_label,
            "tags": item.tags,
            "scores": scores(hit),
        }

    toxic_phrases = []
    for hit in result.toxic_phrase_hits:
        item = hit.phrase
        toxic_phrases.append(
            {
                "phrase_id": item.phrase_id,
                "phrase": item.phrase,
                "intensity": item.intensity,
                "tags": item.tags,
                "source_url": item.source_url,
                "selection": "anger_gate_all",
            }
        )

    return {
        "query": {
            "prompt": args.prompt,
            "user_id": args.user_id,
            "game_id": args.game_id,
            "teammate_ids": args.teammate_id,
            "top_k": args.top_k,
            "semantic_top_n": args.semantic_top_n,
            "min_score": args.min_score,
            "database": str(database),
        },
        "anger_gate": {
            "anger_score": round(result.anger_score, 6),
            "threshold": float(
                os.environ.get("SCOPED_MEMORY_ANGER_THRESHOLD", "0.20")
            ),
            "explicit_toxic_request": result.explicit_toxic_request,
            "toxic_retrieval_enabled": result.toxic_phrase_eligible_count > 0,
        },
        "counts": {
            "memories": {
                "eligible": result.eligible_count,
                "semantic_candidates": result.semantic_candidate_count,
                "returned": len(result.hits),
            },
            "game_knowledge": {
                "eligible": result.game_knowledge_eligible_count,
                "semantic_candidates": result.game_knowledge_semantic_candidate_count,
                "returned": int(result.game_knowledge_hit is not None),
            },
            "game_slang": {
                "eligible": result.game_slang_eligible_count,
                "semantic_candidates": result.game_slang_semantic_candidate_count,
                "returned": int(result.game_slang_hit is not None),
            },
            "toxic_phrases": {
                "eligible": result.toxic_phrase_eligible_count,
                "semantic_candidates": result.toxic_phrase_semantic_candidate_count,
                "returned": len(result.toxic_phrase_hits),
            },
        },
        "hits": {
            "memories": memories,
            "game_knowledge": knowledge,
            "game_slang": slang,
            "toxic_phrases": toxic_phrases,
        },
        "reranker": {
            "model": result.reranker_model,
            "succeeded": result.reranker_succeeded,
        },
        "latency_ms": round(result.latency_ms, 3),
        "context": result.context,
    }


def main() -> None:
    output = asyncio.run(run(parse_args()))
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
