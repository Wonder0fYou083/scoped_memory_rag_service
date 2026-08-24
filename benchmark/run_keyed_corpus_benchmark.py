#!/usr/bin/env python3
"""Measure keyed knowledge/slang lookup on a copy of a SQLite corpus."""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import statistics
import tempfile

from scoped_memory.retrieval.keyed_service import KeyedMemoryRetrievalService
from scoped_memory.retrieval.models import RetrievalQuery
from scoped_memory.storage.sqlite import SQLiteMemoryRepository


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--database", type=Path, default=Path("data/scoped_memory.sqlite3")
    )
    parser.add_argument("--game-id", default="valorant")
    return parser.parse_args()


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, min(len(ordered) - 1, int(len(ordered) * fraction) - 1))]


async def evaluate(repository, *, game_id: str) -> dict[str, object]:
    service = KeyedMemoryRetrievalService(repository=repository)
    knowledge = repository.list_game_knowledge(game_id=game_id)
    slang = repository.list_game_slang(game_id=game_id)
    if not knowledge or not slang:
        raise ValueError("the selected game must contain knowledge and slang rows")
    now = datetime.now(timezone.utc)
    knowledge_matches = 0
    slang_matches = 0
    latencies = []
    for item in knowledge:
        result = await service.retrieve(
            RetrievalQuery(user_id=1, text=item.title, game_id=game_id), at=now
        )
        latencies.append(result.latency_ms)
        knowledge_matches += bool(
            result.game_knowledge_hit is not None
            and result.game_knowledge_hit.knowledge.knowledge_id == item.knowledge_id
        )
    for item in slang:
        result = await service.retrieve(
            RetrievalQuery(user_id=1, text=item.term, game_id=game_id), at=now
        )
        latencies.append(result.latency_ms)
        slang_matches += bool(
            result.game_slang_hit is not None
            and result.game_slang_hit.slang.slang_id == item.slang_id
        )
    return {
        "benchmark": "keyed-public-corpus-self-key-retrieval",
        "generated_at": now.isoformat(),
        "game_id": game_id,
        "knowledge_queries": len(knowledge),
        "knowledge_recall_at_1": knowledge_matches / len(knowledge),
        "slang_queries": len(slang),
        "slang_recall_at_1": slang_matches / len(slang),
        "latency_ms": {
            "p50": statistics.median(latencies),
            "p95": percentile(latencies, 0.95),
            "max": max(latencies),
        },
        "gates": {
            "knowledge_recall_at_1": 0.85,
            "slang_recall_at_1": 0.95,
            "warm_p95_ms": 100,
        },
        "note": (
            "Queries use each stored title or slang term. This validates exact-key "
            "indexing and latency, not paraphrase generalization. The source database "
            "is opened read-only and benchmarked through a temporary migrated copy."
        ),
    }


def main() -> None:
    args = parse_args()
    source_uri = f"file:{args.database.resolve()}?mode=ro"
    with tempfile.TemporaryDirectory() as directory:
        copied_path = Path(directory) / "corpus.sqlite3"
        source = sqlite3.connect(source_uri, uri=True)
        target = sqlite3.connect(copied_path)
        try:
            source.backup(target)
        finally:
            target.close()
            source.close()
        repository = SQLiteMemoryRepository(copied_path)
        try:
            result = asyncio.run(evaluate(repository, game_id=args.game_id))
        finally:
            repository.close()
    print(json.dumps(result, indent=2))
    failed = (
        result["knowledge_recall_at_1"] < result["gates"]["knowledge_recall_at_1"]
        or result["slang_recall_at_1"] < result["gates"]["slang_recall_at_1"]
        or result["latency_ms"]["p95"] >= result["gates"]["warm_p95_ms"]
    )
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
