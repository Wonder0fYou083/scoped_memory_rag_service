from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import blake2b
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
DEFAULT_SOURCE = Path("valorant_slang.json")

HIGH_VALUE_CATEGORIES = {
    "abilities",
    "abbreviations",
    "comms",
    "operations",
    "tactics",
}


@dataclass(slots=True, frozen=True)
class SlangItem:
    game_id: str
    slang_id: str
    term: str
    meaning: str
    category: str
    category_label: str
    chinese_name: str
    map_name: str
    source: str
    tags: tuple[str, ...]
    confidence: float
    importance: float

    @property
    def embedding_text(self) -> str:
        return (
            f"{self.category_label} {self.category} {' '.join(self.tags)} "
            f"{self.term}. {self.chinese_name}. {self.meaning}"
        )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Import VALORANT slang into the public game_slang table."
    )
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--game-id", default="valorant")
    parser.add_argument(
        "--embedding-provider",
        choices=("dashscope", "hashing", "none"),
        default="dashscope",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _clean(value: Any) -> str:
    return unescape(str(value or "")).strip()


def _stable_id(*, category: str, term: str) -> str:
    identity = f"{category}\0{term.casefold()}".encode("utf-8")
    digest = blake2b(identity, digest_size=8).hexdigest().upper()
    return f"SLANG-{digest}"


def _meaning(entry: dict[str, Any], *, category_label: str) -> str:
    explanation = _clean(entry.get("explanation"))
    chinese_name = _clean(entry.get("chinese_name"))
    if explanation:
        return f"{chinese_name}：{explanation}" if chinese_name else explanation
    if meaning := _clean(entry.get("meaning")):
        return meaning
    term = _clean(entry["term"])
    if map_name := _clean(entry.get("map")):
        return f"{map_name}地图中的点位术语「{term}」。"
    return f"无畏契约{category_label}术语「{term}」。"


def load_items(
    source: Path, *, game_id: str
) -> tuple[list[SlangItem], dict[str, Any]]:
    payload = json.loads(source.read_text(encoding="utf-8"))
    categories = payload.get("categories")
    entries = payload.get("entries")
    if not isinstance(categories, dict) or not isinstance(entries, list):
        raise ValueError("source must contain categories object and entries array")

    items: list[SlangItem] = []
    seen_ids: set[str] = set()
    seen_keys: set[tuple[str, str]] = set()
    for entry in entries:
        term = _clean(entry.get("term"))
        category = _clean(entry.get("category"))
        if not term or not category:
            raise ValueError("every slang entry requires term and category")
        category_label = _clean(categories.get(category))
        if not category_label:
            raise ValueError(f"unknown category {category!r} for term {term!r}")
        key = (category, term.casefold())
        if key in seen_keys:
            raise ValueError(f"duplicate category/term pair: {category}/{term}")
        seen_keys.add(key)
        slang_id = _stable_id(category=category, term=term)
        if slang_id in seen_ids:
            raise ValueError(f"stable ID collision for {category}/{term}")
        seen_ids.add(slang_id)

        chinese_name = _clean(entry.get("chinese_name"))
        map_name = _clean(entry.get("map"))
        source_name = _clean(entry.get("source")) or "valorant_slang"
        tags = tuple(
            dict.fromkeys(
                item
                for item in (category, category_label, chinese_name, map_name)
                if item
            )
        )
        has_definition = bool(
            _clean(entry.get("meaning")) or _clean(entry.get("explanation"))
        )
        confidence = 0.95 if has_definition else 0.85 if map_name else 0.75
        importance = 0.85 if category in HIGH_VALUE_CATEGORIES else 0.75
        items.append(
            SlangItem(
                game_id=game_id,
                slang_id=slang_id,
                term=term,
                meaning=_meaning(entry, category_label=category_label),
                category=category,
                category_label=category_label,
                chinese_name=chinese_name,
                map_name=map_name,
                source=source_name,
                tags=tags,
                confidence=confidence,
                importance=importance,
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


async def _prepare_embeddings(
    connection: sqlite3.Connection,
    *,
    items: list[SlangItem],
    provider_name: str,
) -> tuple[list[tuple[float, ...]], str | None, int]:
    provider = _make_embedding_provider(provider_name)
    if provider is None:
        return [()] * len(items), None, 0
    model_name = provider.model_name
    reusable = {}
    rows = connection.execute(
        """
        SELECT slang_id, embedding FROM game_slang
        WHERE game_id=? AND embedding_model=?
        """,
        (items[0].game_id, model_name),
    ).fetchall()
    wanted = {item.slang_id for item in items}
    for slang_id, raw_embedding in rows:
        vector = tuple(json.loads(raw_embedding))
        if slang_id in wanted and vector:
            reusable[slang_id] = vector

    missing = [item for item in items if item.slang_id not in reusable]
    if missing:
        generated = await provider.embed([item.embedding_text for item in missing])
        if len(generated) != len(missing):
            raise RuntimeError("embedding provider returned the wrong number of vectors")
        reusable.update(
            (item.slang_id, vector)
            for item, vector in zip(missing, generated, strict=True)
        )
    return [reusable[item.slang_id] for item in items], model_name, len(missing)


def _store_items(
    connection: sqlite3.Connection,
    *,
    items: list[SlangItem],
    embeddings: list[tuple[float, ...]],
    embedding_model: str | None,
) -> None:
    now = datetime.now(timezone.utc).isoformat()
    with connection:
        for item, embedding in zip(items, embeddings, strict=True):
            connection.execute(
                """
                INSERT INTO game_slang (
                    game_id, slang_id, term, meaning, category, category_label,
                    chinese_name, map_name, source, tags, confidence, importance,
                    created_at, updated_at, embedding, embedding_model
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(game_id, slang_id) DO UPDATE SET
                    term=excluded.term,
                    meaning=excluded.meaning,
                    category=excluded.category,
                    category_label=excluded.category_label,
                    chinese_name=excluded.chinese_name,
                    map_name=excluded.map_name,
                    source=excluded.source,
                    tags=excluded.tags,
                    confidence=excluded.confidence,
                    importance=excluded.importance,
                    updated_at=excluded.updated_at,
                    embedding=excluded.embedding,
                    embedding_model=excluded.embedding_model
                """,
                (
                    item.game_id,
                    item.slang_id,
                    item.term,
                    item.meaning,
                    item.category,
                    item.category_label,
                    item.chinese_name,
                    item.map_name,
                    item.source,
                    json.dumps(item.tags, ensure_ascii=False),
                    item.confidence,
                    item.importance,
                    now,
                    now,
                    json.dumps(embedding),
                    embedding_model,
                ),
            )


async def main() -> None:
    args = _parse_args()
    if not args.game_id.strip():
        raise ValueError("--game-id cannot be empty")
    load_dotenv()
    items, meta = load_items(args.source, game_id=args.game_id)
    print(f"Validated {len(items)} entries from {meta.get('name', args.source.name)}.")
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
        )
        _store_items(
            connection,
            items=items,
            embeddings=embeddings,
            embedding_model=embedding_model,
        )
    finally:
        connection.close()
    repository = SQLiteMemoryRepository(args.database)
    try:
        _, slang_key_count = repository.rebuild_key_indexes()
    finally:
        repository.close()
    print(
        f"Imported {len(items)} rows into game_slang for game_id={args.game_id}; "
        f"embedding_model={embedding_model or 'none'}, generated={generated_count}, "
        f"reused={len(items) - generated_count}, slang_keys={slang_key_count}."
    )


if __name__ == "__main__":
    asyncio.run(main())
