from datetime import datetime, timezone
import os

import pytest

from scoped_memory.models import MemoryCandidate, MemoryScope
from scoped_memory.storage.postgres import PostgresMemoryRepository


POSTGRES_URL = os.environ.get("SCOPED_MEMORY_TEST_POSTGRES_URL")
pytestmark = pytest.mark.skipif(not POSTGRES_URL, reason="PostgreSQL test URL not set")


def test_postgres_pgvector_scope_filter_and_slot_upsert():
    repository = PostgresMemoryRepository(POSTGRES_URL, vector_dimensions=4)
    now = datetime.now(timezone.utc)
    user_id = 812_405
    repository.delete_user_data(user_id=user_id)
    first = MemoryCandidate(
        user_id=user_id,
        scope=MemoryScope.USER_GAME,
        slot="preferred_role",
        value="sniper",
        content="User prefers sniper.",
        confidence=0.9,
        importance=0.8,
        game_id="cod",
        source_event_ids=("event-1",),
    )
    second = MemoryCandidate(
        user_id=user_id,
        scope=MemoryScope.USER_GAME,
        slot="preferred_role",
        value="support",
        content="User now prefers support.",
        confidence=0.95,
        importance=0.9,
        game_id="cod",
        source_event_ids=("event-2",),
    )
    original = repository.upsert(
        first, now=now, embedding=(1.0, 0.0, 0.0, 0.0), embedding_model="test"
    )
    updated = repository.upsert(
        second, now=now, embedding=(1.0, 0.0, 0.0, 0.0), embedding_model="test"
    )
    assert original.memory_id == updated.memory_id
    assert updated.value == "support"

    forbidden = repository.semantic_search(
        user_id=user_id,
        at=now,
        game_id="another-game",
        teammate_ids=(),
        query_embedding=(1.0, 0.0, 0.0, 0.0),
        embedding_model="test",
        limit=5,
    )
    allowed = repository.semantic_search(
        user_id=user_id,
        at=now,
        game_id="cod",
        teammate_ids=(),
        query_embedding=(1.0, 0.0, 0.0, 0.0),
        embedding_model="test",
        limit=5,
    )
    assert forbidden.eligible_count == 0
    assert allowed.eligible_count == 1
    assert allowed.matches[0].memory.memory_id == updated.memory_id
    assert allowed.matches[0].similarity == pytest.approx(1.0)
    exact = repository.get_active_by_keys(keys=(updated.key,), at=now)
    assert [item.memory_id for item in exact] == [updated.memory_id]
    repository.upsert_slot_alias(
        user_id=user_id,
        query_hash="query-hash",
        slot="preferred_role",
        confidence=0.98,
        now=now,
    )
    assert repository.get_slot_aliases(
        user_id=user_id, query_hash="query-hash"
    ) == ("preferred_role",)
    repository.delete_user_data(user_id=user_id)
    repository.close()

    with pytest.raises(RuntimeError, match=r"configured type is vector\(8\)"):
        PostgresMemoryRepository(POSTGRES_URL, vector_dimensions=8)
