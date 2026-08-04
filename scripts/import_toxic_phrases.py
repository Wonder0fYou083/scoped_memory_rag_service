from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
from hashlib import blake2b
import json
from pathlib import Path
import sqlite3

from dotenv import load_dotenv

from scoped_memory.embeddings.dashscope import DashScopeEmbeddingProvider
from scoped_memory.embeddings.hashing import HashingEmbeddingProvider
from scoped_memory.storage.sqlite import SQLiteMemoryRepository


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Import conditional toxic phrases.")
    parser.add_argument("--database", type=Path, default=Path("data/scoped_memory.sqlite3"))
    parser.add_argument(
        "--source", type=Path, default=Path("data/tieba_toxic_phrases.json")
    )
    parser.add_argument(
        "--embedding-provider",
        choices=("dashscope", "hashing", "none"),
        default="none",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _phrase_id(phrase: str) -> str:
    digest = blake2b(phrase.encode("utf-8"), digest_size=8).hexdigest().upper()
    return f"TOXIC-{digest}"


def _load(path: Path) -> list[dict[str, object]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    phrases = payload.get("phrases")
    if not isinstance(phrases, list) or not phrases:
        raise ValueError("source must contain a non-empty phrases array")
    seen = set()
    for item in phrases:
        phrase = str(item.get("phrase", "")).strip()
        source_url = str(item.get("source_url", "")).strip()
        intensity = float(item.get("intensity", -1))
        if not phrase or not source_url or not 0 <= intensity <= 1:
            raise ValueError("every phrase requires text, source_url, and intensity")
        if phrase in seen:
            raise ValueError(f"duplicate phrase: {phrase}")
        seen.add(phrase)
    return phrases


async def main() -> None:
    args = _parse_args()
    load_dotenv()
    items = _load(args.source)
    print(f"Validated {len(items)} toxic phrase entries.")
    if args.dry_run:
        print("Dry run complete; database was not changed.")
        return

    repository = SQLiteMemoryRepository(args.database)
    repository.close()
    connection = sqlite3.connect(args.database)
    try:
        if args.embedding_provider == "none":
            provider = None
            model_name = None
        elif args.embedding_provider == "hashing":
            provider = HashingEmbeddingProvider()
            model_name = provider.model_name
        else:
            provider = DashScopeEmbeddingProvider.from_env()
            model_name = provider.model_name

        reusable = {}
        if model_name is not None:
            for phrase_id, raw_embedding in connection.execute(
                "SELECT phrase_id, embedding FROM toxic_phrases WHERE embedding_model=?",
                (model_name,),
            ).fetchall():
                vector = tuple(json.loads(raw_embedding))
                if vector:
                    reusable[phrase_id] = vector
        missing = [item for item in items if _phrase_id(str(item["phrase"])) not in reusable]
        generated_count = 0
        if missing and provider is not None:
            vectors = await provider.embed(
                [
                    f"{' '.join(item.get('tags', []))}. {item['phrase']}"
                    for item in missing
                ]
            )
            reusable.update(
                (_phrase_id(str(item["phrase"])), vector)
                for item, vector in zip(missing, vectors, strict=True)
            )
            generated_count = len(missing)

        now = datetime.now(timezone.utc).isoformat()
        with connection:
            for item in items:
                phrase = str(item["phrase"])
                phrase_id = _phrase_id(phrase)
                embedding = reusable.get(phrase_id, ())
                connection.execute(
                    """
                    INSERT INTO toxic_phrases (
                        phrase_id, phrase, intensity, tags, source_url,
                        created_at, updated_at, embedding, embedding_model
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(phrase_id) DO UPDATE SET
                        phrase=excluded.phrase,
                        intensity=excluded.intensity,
                        tags=excluded.tags,
                        source_url=excluded.source_url,
                        updated_at=excluded.updated_at,
                        embedding=excluded.embedding,
                        embedding_model=excluded.embedding_model
                    """,
                    (
                        phrase_id,
                        phrase,
                        float(item["intensity"]),
                        json.dumps(item.get("tags", []), ensure_ascii=False),
                        str(item["source_url"]),
                        now,
                        now,
                        json.dumps(embedding),
                        model_name,
                    ),
                )
            phrase_ids = [_phrase_id(str(item["phrase"])) for item in items]
            placeholders = ",".join("?" for _ in phrase_ids)
            connection.execute(
                f"DELETE FROM toxic_phrases WHERE phrase_id NOT IN ({placeholders})",
                phrase_ids,
            )
    finally:
        connection.close()
    print(
        f"Imported {len(items)} rows into toxic_phrases; "
        f"embedding_model={model_name or 'none'}, generated={generated_count}, "
        f"reused={len(items) - generated_count}."
    )


if __name__ == "__main__":
    asyncio.run(main())
