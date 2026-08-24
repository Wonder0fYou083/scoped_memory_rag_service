from datetime import datetime, timezone
import json
import sqlite3

from scoped_memory.models import MemoryCandidate, MemoryKey, MemoryScope
from scoped_memory.retrieval.keying import query_hash, query_keys
from scoped_memory.storage.sqlite import SQLiteMemoryRepository


NOW = datetime(2026, 8, 24, tzinfo=timezone.utc)


def test_sqlite_exact_keys_aliases_and_privacy_deletion(tmp_path):
    repository = SQLiteMemoryRepository(tmp_path / "keyed.sqlite3")
    candidate = MemoryCandidate(
        user_id=105,
        scope=MemoryScope.USER_GAME,
        slot="preferred_role",
        value="controller",
        content="User prefers controller.",
        confidence=0.95,
        importance=0.9,
        game_id="valorant",
        source_event_ids=("event-1",),
    )
    stored = repository.upsert(candidate, now=NOW)
    key = MemoryKey(
        user_id=105,
        scope=MemoryScope.USER_GAME,
        slot="preferred_role",
        game_id="valorant",
    )
    digest = query_hash("Which role should I play?")
    repository.upsert_slot_alias(
        user_id=105,
        query_hash=digest,
        slot="preferred_role",
        confidence=0.96,
        now=NOW,
    )

    assert repository.get_active_by_keys(keys=(key,), at=NOW) == [stored]
    assert repository.get_slot_aliases(user_id=105, query_hash=digest) == (
        "preferred_role",
    )
    assert repository.delete_user(user_id=105) == 1
    assert repository.get_slot_aliases(user_id=105, query_hash=digest) == ()
    repository.close()


def test_sqlite_rebuilds_and_queries_public_key_indexes(tmp_path):
    path = tmp_path / "keyed-public.sqlite3"
    repository = SQLiteMemoryRepository(path)
    repository.close()
    connection = sqlite3.connect(path)
    try:
        with connection:
            connection.execute(
                """INSERT INTO game_knowledge (
                    game_id, knowledge_id, category, subcategory, title, content,
                    source, source_url, tags, classification_confidence,
                    importance, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    "valorant", "knowledge-eco", "游戏术语与黑话", "经济术语",
                    "经济局说明", "队伍节省信用点。", "test",
                    "https://example.com/knowledge", json.dumps(["eco", "经济局"]),
                    0.95, 0.9, NOW.isoformat(), NOW.isoformat(),
                ),
            )
            connection.execute(
                """INSERT INTO game_slang (
                    game_id, slang_id, term, meaning, category, category_label,
                    chinese_name, tags, confidence, importance, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    "valorant", "slang-eco", "eco", "节省经济的一局。", "tactics",
                    "战术", "经济局", json.dumps(["eco", "经济局"]), 0.95, 0.9,
                    NOW.isoformat(), NOW.isoformat(),
                ),
            )
    finally:
        connection.close()

    repository = SQLiteMemoryRepository(path)
    knowledge_count, slang_count = repository.rebuild_key_indexes()
    keys = query_keys("eco 是什么意思？")
    knowledge = repository.search_game_knowledge_keys(
        game_id="valorant", keys=keys, limit=5
    )
    slang = repository.search_game_slang_keys(
        game_id="valorant", keys=keys, limit=5
    )

    assert knowledge_count > 0
    assert slang_count > 0
    assert knowledge[0].knowledge.knowledge_id == "knowledge-eco"
    assert slang[0].slang.slang_id == "slang-eco"
    assert knowledge[0].priority == 80
    assert slang[0].priority == 100
    repository.close()
