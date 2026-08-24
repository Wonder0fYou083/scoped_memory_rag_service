from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
from html import unescape
import json
from pathlib import Path
import sqlite3
from typing import Any

from dotenv import load_dotenv

from scoped_memory.embeddings.dashscope import DashScopeEmbeddingProvider
from scoped_memory.embeddings.hashing import HashingEmbeddingProvider
from scoped_memory.storage.sqlite import SQLiteMemoryRepository


DEFAULT_DATABASE = Path("data/scoped_memory.sqlite3")
DEFAULT_SOURCE = Path("无畏契约数据库1/无畏契约数据库.json")

IMPORTANCE_BY_CATEGORY = {
    "游戏术语与黑话": 0.85,
    "经典信息与背景": 0.80,
    "赛事热点": 0.70,
    "其他": 0.55,
}


@dataclass(slots=True, frozen=True)
class KnowledgeItem:
    game_id: str
    knowledge_id: str
    category: str
    subcategory: str
    title: str
    content: str
    source: str
    source_url: str
    author: str
    publish_date: str
    tags: tuple[str, ...]
    classification_confidence: float
    importance: float
    classification_reason: str
    stats: dict[str, Any]
    seed_keyword: str
    genre_hint: str

    @property
    def embedding_text(self) -> str:
        return (
            f"{self.category} {self.subcategory} {' '.join(self.tags)} "
            f"{self.title}. {self.content}"
        )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Import the classified VALORANT JSON into game_knowledge."
    )
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--game-id", default="valorant")
    parser.add_argument(
        "--embedding-provider",
        choices=("dashscope", "hashing", "none"),
        default="dashscope",
    )
    parser.add_argument(
        "--legacy-memory-user-id",
        type=int,
        default=105,
        help="User whose accidental knowledge:* memory rows should be removed.",
    )
    parser.add_argument(
        "--keep-legacy-memories",
        action="store_true",
        help="Do not remove matching knowledge:* rows from memories after import.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _clean(value: Any) -> str:
    return unescape(str(value or "")).strip()


def load_items(source: Path, *, game_id: str) -> tuple[list[KnowledgeItem], dict[str, Any]]:
    payload = json.loads(source.read_text(encoding="utf-8"))
    categories = payload.get("categories")
    if not isinstance(categories, dict):
        raise ValueError("source JSON must contain an object named 'categories'")

    items: list[KnowledgeItem] = []
    seen_ids: set[str] = set()
    seen_urls: set[str] = set()
    for category, category_data in categories.items():
        subcategories = category_data.get("subcategories", {})
        for subcategory, subcategory_data in subcategories.items():
            for entry in subcategory_data.get("entries", []):
                knowledge_id = _clean(entry.get("id"))
                title = _clean(entry.get("title"))
                content = _clean(entry.get("content"))
                source_url = _clean(entry.get("source_url"))
                classification = entry.get("classification", {})
                if not knowledge_id or not title or not content or not source_url:
                    raise ValueError(
                        f"entry {knowledge_id or '<unknown>'} is missing a required field"
                    )
                if knowledge_id in seen_ids:
                    raise ValueError(f"duplicate source entry id: {knowledge_id}")
                if source_url in seen_urls:
                    raise ValueError(f"duplicate source URL: {source_url}")
                if classification.get("category") != category:
                    raise ValueError(f"category mismatch for {knowledge_id}")
                if classification.get("subcategory") != subcategory:
                    raise ValueError(f"subcategory mismatch for {knowledge_id}")
                seen_ids.add(knowledge_id)
                seen_urls.add(source_url)

                tags = tuple(
                    cleaned
                    for tag in classification.get("tags", [])
                    if (cleaned := _clean(tag))
                )
                confidence = float(classification.get("confidence", 0.8))
                if not 0 <= confidence <= 1:
                    raise ValueError(f"invalid confidence for {knowledge_id}")
                stats = entry.get("stats") or {}
                if not isinstance(stats, dict):
                    raise ValueError(f"stats must be an object for {knowledge_id}")
                items.append(
                    KnowledgeItem(
                        game_id=game_id,
                        knowledge_id=knowledge_id,
                        category=_clean(category),
                        subcategory=_clean(subcategory),
                        title=title,
                        content=content,
                        source=_clean(entry.get("source")),
                        source_url=source_url,
                        author=_clean(entry.get("author")),
                        publish_date=_clean(entry.get("publish_date")),
                        tags=tags,
                        classification_confidence=confidence,
                        importance=IMPORTANCE_BY_CATEGORY.get(category, 0.65),
                        classification_reason=_clean(classification.get("reason")),
                        stats=stats,
                        seed_keyword=_clean(entry.get("seed_keyword")),
                        genre_hint=_clean(entry.get("genre_hint")),
                    )
                )

    declared_total = payload.get("meta", {}).get("total_entries")
    if declared_total is not None and int(declared_total) != len(items):
        raise ValueError(
            f"source declares {declared_total} entries but contains {len(items)}"
        )
    return items, payload.get("meta", {})


def _make_embedding_provider(name: str) -> Any | None:
    if name == "none":
        return None
    if name == "hashing":
        return HashingEmbeddingProvider()
    return DashScopeEmbeddingProvider.from_env()


def _load_reusable_embeddings(
    connection: sqlite3.Connection,
    *,
    items: list[KnowledgeItem],
    embedding_model: str,
    legacy_memory_user_id: int,
) -> dict[str, tuple[float, ...]]:
    wanted = {item.knowledge_id.casefold() for item in items}
    reusable: dict[str, tuple[float, ...]] = {}
    rows = connection.execute(
        """
        SELECT knowledge_id, embedding FROM game_knowledge
        WHERE game_id=? AND embedding_model=?
        """,
        (items[0].game_id, embedding_model),
    ).fetchall()
    for knowledge_id, raw_embedding in rows:
        key = str(knowledge_id).casefold()
        vector = tuple(json.loads(raw_embedding))
        if key in wanted and vector:
            reusable[key] = vector

    legacy_rows = connection.execute(
        """
        SELECT slot, embedding FROM memories
        WHERE user_id=? AND game_id=? AND slot LIKE 'knowledge:%'
            AND embedding_model=?
        """,
        (legacy_memory_user_id, items[0].game_id, embedding_model),
    ).fetchall()
    for slot, raw_embedding in legacy_rows:
        key = str(slot).removeprefix("knowledge:").casefold()
        vector = tuple(json.loads(raw_embedding))
        if key in wanted and vector:
            reusable.setdefault(key, vector)
    return reusable


async def _prepare_embeddings(
    connection: sqlite3.Connection,
    *,
    items: list[KnowledgeItem],
    provider_name: str,
    legacy_memory_user_id: int,
) -> tuple[list[tuple[float, ...]], str | None, int]:
    provider = _make_embedding_provider(provider_name)
    if provider is None:
        return [()] * len(items), None, 0
    model_name = provider.model_name
    reusable = _load_reusable_embeddings(
        connection,
        items=items,
        embedding_model=model_name,
        legacy_memory_user_id=legacy_memory_user_id,
    )
    missing = [
        item for item in items if item.knowledge_id.casefold() not in reusable
    ]
    if missing:
        generated = await provider.embed([item.embedding_text for item in missing])
        if len(generated) != len(missing):
            raise RuntimeError("embedding provider returned the wrong number of vectors")
        reusable.update(
            (item.knowledge_id.casefold(), vector)
            for item, vector in zip(missing, generated, strict=True)
        )
    return (
        [reusable[item.knowledge_id.casefold()] for item in items],
        model_name,
        len(missing),
    )


def _store_items(
    connection: sqlite3.Connection,
    *,
    items: list[KnowledgeItem],
    embeddings: list[tuple[float, ...]],
    embedding_model: str | None,
    legacy_memory_user_id: int,
    keep_legacy_memories: bool,
) -> int:
    now = datetime.now(timezone.utc).isoformat()
    with connection:
        for item, embedding in zip(items, embeddings, strict=True):
            connection.execute(
                """
                INSERT INTO game_knowledge (
                    game_id, knowledge_id, category, subcategory, title, content,
                    source, source_url, author, publish_date, tags,
                    classification_confidence, importance,
                    classification_reason, stats,
                    seed_keyword, genre_hint, created_at, updated_at, embedding,
                    embedding_model
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(game_id, knowledge_id) DO UPDATE SET
                    category=excluded.category,
                    subcategory=excluded.subcategory,
                    title=excluded.title,
                    content=excluded.content,
                    source=excluded.source,
                    source_url=excluded.source_url,
                    author=excluded.author,
                    publish_date=excluded.publish_date,
                    tags=excluded.tags,
                    classification_confidence=excluded.classification_confidence,
                    importance=excluded.importance,
                    classification_reason=excluded.classification_reason,
                    stats=excluded.stats,
                    seed_keyword=excluded.seed_keyword,
                    genre_hint=excluded.genre_hint,
                    updated_at=excluded.updated_at,
                    embedding=excluded.embedding,
                    embedding_model=excluded.embedding_model
                """,
                (
                    item.game_id,
                    item.knowledge_id,
                    item.category,
                    item.subcategory,
                    item.title,
                    item.content,
                    item.source,
                    item.source_url,
                    item.author,
                    item.publish_date,
                    json.dumps(item.tags, ensure_ascii=False),
                    item.classification_confidence,
                    item.importance,
                    item.classification_reason,
                    json.dumps(item.stats, ensure_ascii=False),
                    item.seed_keyword,
                    item.genre_hint,
                    now,
                    now,
                    json.dumps(embedding),
                    embedding_model,
                ),
            )

        removed = 0
        if not keep_legacy_memories:
            slots = [f"knowledge:{item.knowledge_id.casefold()}" for item in items]
            placeholders = ",".join("?" for _ in slots)
            cursor = connection.execute(
                f"""
                DELETE FROM memories
                WHERE user_id=? AND game_id=? AND slot IN ({placeholders})
                """,
                (legacy_memory_user_id, items[0].game_id, *slots),
            )
            removed = cursor.rowcount
    return removed


async def main() -> None:
    args = _parse_args()
    if not args.game_id.strip():
        raise ValueError("--game-id cannot be empty")
    if args.legacy_memory_user_id <= 0:
        raise ValueError("--legacy-memory-user-id must be positive")
    load_dotenv()
    items, meta = load_items(args.source, game_id=args.game_id)
    print(
        f"Validated {len(items)} entries from "
        f"{meta.get('database', args.source.name)}."
    )
    if args.dry_run:
        print("Dry run complete; database was not changed.")
        return

    repository = SQLiteMemoryRepository(args.database)
    repository.close()
    connection = sqlite3.connect(args.database)
    try:
        embeddings, embedding_model, generated_count = await _prepare_embeddings(
            connection,
            items=items,
            provider_name=args.embedding_provider,
            legacy_memory_user_id=args.legacy_memory_user_id,
        )
        removed = _store_items(
            connection,
            items=items,
            embeddings=embeddings,
            embedding_model=embedding_model,
            legacy_memory_user_id=args.legacy_memory_user_id,
            keep_legacy_memories=args.keep_legacy_memories,
        )
    finally:
        connection.close()
    repository = SQLiteMemoryRepository(args.database)
    try:
        knowledge_key_count, _ = repository.rebuild_key_indexes()
    finally:
        repository.close()
    print(
        f"Imported {len(items)} rows into game_knowledge for game_id={args.game_id}; "
        f"embedding_model={embedding_model or 'none'}, generated={generated_count}, "
        f"reused={len(items) - generated_count}, removed_legacy_memories={removed}, "
        f"knowledge_keys={knowledge_key_count}."
    )


if __name__ == "__main__":
    asyncio.run(main())
