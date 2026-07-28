from datetime import datetime, timedelta, timezone
import sqlite3

import pytest

from scoped_memory.models import (
    ConversationEvent,
    ConversationSession,
    MemoryCandidate,
    MemoryScope,
    SessionStatus,
    SpeakerType,
)
from scoped_memory.storage.sqlite import SQLiteMemoryRepository


NOW = datetime(2026, 7, 27, tzinfo=timezone.utc)


def candidate(value: str = "sniper") -> MemoryCandidate:
    return MemoryCandidate(
        user_id=105,
        scope=MemoryScope.USER_GAME,
        slot="preferred_role",
        value=value,
        content=f"User prefers {value}.",
        confidence=0.9,
        importance=0.8,
        game_id="cod",
        source_event_ids=("event-1",),
    )


def test_sqlite_upsert_preserves_identity_and_survives_reopen(tmp_path):
    path = tmp_path / "memories.sqlite3"
    repository = SQLiteMemoryRepository(path)
    old = repository.upsert(
        candidate(),
        now=NOW,
        embedding=(1.0, 0.0),
        embedding_model="test",
    )
    new = repository.upsert(
        candidate("assault_rifle"),
        now=NOW + timedelta(hours=1),
        embedding=(0.0, 1.0),
        embedding_model="test",
    )
    assert len(repository) == 1
    assert new.memory_id == old.memory_id
    assert new.created_at == old.created_at
    assert new.value == "assault_rifle"
    repository.close()

    reopened = SQLiteMemoryRepository(path)
    persisted = reopened.get(new.key)
    assert persisted == new
    reopened.close()


def test_sqlite_does_not_duplicate_nullable_scope_components(tmp_path):
    repository = SQLiteMemoryRepository(tmp_path / "global.sqlite3")
    global_candidate = MemoryCandidate(
        user_id=105,
        scope=MemoryScope.USER_GLOBAL,
        slot="language",
        value="english",
        content="User prefers English.",
        confidence=0.9,
        importance=0.8,
        source_event_ids=("one",),
    )
    repository.upsert(global_candidate, now=NOW)
    repository.upsert(global_candidate, now=NOW + timedelta(seconds=1))
    assert len(repository) == 1
    repository.close()


def test_sqlite_rejects_nonfinite_embedding_poisoning(tmp_path):
    repository = SQLiteMemoryRepository(tmp_path / "evil.sqlite3")
    with pytest.raises(ValueError, match="finite"):
        repository.upsert(
            candidate(),
            now=NOW,
            embedding=(float("nan"),),
            embedding_model="evil",
        )
    assert len(repository) == 0
    repository.close()


def test_sqlite_schema_version_lifecycle_and_backup(tmp_path):
    path = tmp_path / "source.sqlite3"
    repository = SQLiteMemoryRepository(path)
    stored = repository.upsert(candidate(), now=NOW)
    assert repository.health_check()
    assert repository.get_by_id(user_id=105, memory_id=stored.memory_id) == stored
    backup_path = repository.backup_to(tmp_path / "backup.sqlite3")
    assert backup_path.exists()
    assert repository.delete(user_id=105, memory_id=stored.memory_id)
    repository.close()

    connection = sqlite3.connect(backup_path)
    try:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 2
        assert connection.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 1
    finally:
        connection.close()


def test_sqlite_managed_session_events_and_finalization_survive_reopen(tmp_path):
    path = tmp_path / "sessions.sqlite3"
    repository = SQLiteMemoryRepository(path)
    session = ConversationSession(
        session_id="call-1", owner_user_id=105, started_at=NOW, game_id="cod"
    )
    repository.create_session(session, created_at=NOW)
    event = ConversationEvent(
        event_id="event-1",
        session_id="call-1",
        user_id=105,
        speaker=SpeakerType.USER,
        content="I prefer sniper.",
        created_at=NOW,
    )
    assert repository.append_session_event(event) == event
    assert repository.append_session_event(event) == event
    finalized = repository.finalize_managed_session(
        user_id=105,
        session_id="call-1",
        finalized_at=NOW + timedelta(minutes=1),
        extracted_count=1,
        selected_count=1,
        memory_ids=("memory-1",),
    )
    assert finalized.status == SessionStatus.FINALIZED
    repository.close()

    reopened = SQLiteMemoryRepository(path)
    assert reopened.get_session(user_id=105, session_id="call-1") == finalized
    assert reopened.list_session_events(user_id=105, session_id="call-1") == [event]
    with pytest.raises(ValueError, match="finalized"):
        reopened.append_session_event(
            ConversationEvent(
                event_id="event-2",
                session_id="call-1",
                user_id=105,
                speaker=SpeakerType.AGENT,
                content="Acknowledged.",
                created_at=NOW + timedelta(minutes=2),
            )
        )
    reopened.close()
