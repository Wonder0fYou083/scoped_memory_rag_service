from datetime import datetime, timedelta, timezone

from scoped_memory.models import (
    MemoryCandidate,
    MemoryKey,
    MemoryScope,
)
from scoped_memory.storage.in_memory import InMemoryMemoryRepository


def make_candidate(**overrides) -> MemoryCandidate:
    fields = {
        "user_id": 105,
        "scope": MemoryScope.USER_GAME,
        "slot": "preferred_role",
        "value": "sniper",
        "content": "User prefers playing sniper.",
        "confidence": 0.9,
        "importance": 0.8,
        "game_id": "cod",
        "teammate_id": None,
        "source_event_ids": ("event-1",),
    }
    fields.update(overrides)
    return MemoryCandidate(**fields)


def test_insert_new_memory():
    repository = InMemoryMemoryRepository()
    now = datetime(2026, 7, 24, tzinfo=timezone.utc)

    stored = repository.upsert(
        make_candidate(),
        now=now,
    )

    assert len(repository) == 1
    assert stored.value == "sniper"
    assert stored.content == "User prefers playing sniper."
    assert stored.created_at == now
    assert stored.updated_at == now
    assert stored.source_event_ids == ("event-1",)
    assert repository.get(stored.key) == stored


def test_upsert_replaces_same_slot():
    repository = InMemoryMemoryRepository()

    first_time = datetime(2026, 7, 24, tzinfo=timezone.utc)
    second_time = first_time + timedelta(hours=1)

    old = repository.upsert(
        make_candidate(
            value="sniper",
            content="User prefers playing sniper.",
            source_event_ids=("event-1",),
        ),
        now=first_time,
    )

    new = repository.upsert(
        make_candidate(
            value="assault_rifle",
            content="User now prefers assault rifles.",
            confidence=0.95,
            importance=0.85,
            source_event_ids=("event-2",),
        ),
        now=second_time,
    )

    assert len(repository) == 1

    # Identity fields are preserved.
    assert new.memory_id == old.memory_id
    assert new.key == old.key
    assert new.created_at == old.created_at

    # Mutable memory state is replaced.
    assert new.updated_at == second_time
    assert new.value == "assault_rifle"
    assert new.content == "User now prefers assault rifles."
    assert new.confidence == 0.95
    assert new.importance == 0.85
    assert new.source_event_ids == ("event-2",)

    assert repository.get(new.key) == new


def test_different_slots_are_stored_separately():
    repository = InMemoryMemoryRepository()
    now = datetime(2026, 7, 24, tzinfo=timezone.utc)

    preferred_role = repository.upsert(
        make_candidate(
            slot="preferred_role",
            value="sniper",
        ),
        now=now,
    )

    play_style = repository.upsert(
        make_candidate(
            slot="play_style",
            value="defensive",
            content="User prefers a defensive play style.",
        ),
        now=now,
    )

    assert len(repository) == 2
    assert preferred_role.key != play_style.key

    assert repository.get(preferred_role.key) == preferred_role
    assert repository.get(play_style.key) == play_style


def test_different_games_are_stored_separately():
    repository = InMemoryMemoryRepository()
    now = datetime(2026, 7, 24, tzinfo=timezone.utc)

    cod_memory = repository.upsert(
        make_candidate(
            game_id="cod",
            value="sniper",
        ),
        now=now,
    )

    valorant_memory = repository.upsert(
        make_candidate(
            game_id="valorant",
            value="controller",
            content="User prefers playing controller in Valorant.",
        ),
        now=now,
    )

    assert len(repository) == 2
    assert cod_memory.key != valorant_memory.key
    assert cod_memory.key.game_id == "cod"
    assert valorant_memory.key.game_id == "valorant"


def test_different_teammates_are_stored_separately():
    repository = InMemoryMemoryRepository()
    now = datetime(2026, 7, 24, tzinfo=timezone.utc)

    bill_memory = repository.upsert(
        make_candidate(
            scope=MemoryScope.TEAMMATE_GAME,
            teammate_id=250,
            value="sniper",
            content="User prefers playing sniper with Bill.",
        ),
        now=now,
    )

    alice_memory = repository.upsert(
        make_candidate(
            scope=MemoryScope.TEAMMATE_GAME,
            teammate_id=300,
            value="assault_rifle",
            content="User prefers assault rifles with Alice.",
        ),
        now=now,
    )

    assert len(repository) == 2
    assert bill_memory.key != alice_memory.key
    assert bill_memory.key.teammate_id == 250
    assert alice_memory.key.teammate_id == 300


def test_get_returns_none_for_missing_key():
    repository = InMemoryMemoryRepository()

    missing_key = MemoryKey(
        user_id=105,
        scope=MemoryScope.USER_GAME,
        slot="preferred_role",
        game_id="cod",
    )

    assert repository.get(missing_key) is None


def test_list_active_returns_unexpired_memories():
    repository = InMemoryMemoryRepository()

    created_at = datetime(2026, 7, 24, tzinfo=timezone.utc)
    expires_at = created_at + timedelta(hours=2)

    stored = repository.upsert(
        make_candidate(),
        now=created_at,
        expires_at=expires_at,
    )

    active = repository.list_active(
        user_id=105,
        at=created_at + timedelta(hours=1),
    )

    assert active == [stored]


def test_list_active_excludes_expired_memories():
    repository = InMemoryMemoryRepository()

    created_at = datetime(2026, 7, 24, tzinfo=timezone.utc)
    expires_at = created_at + timedelta(hours=1)

    repository.upsert(
        make_candidate(),
        now=created_at,
        expires_at=expires_at,
    )

    active = repository.list_active(
        user_id=105,
        at=created_at + timedelta(hours=2),
    )

    assert active == []


def test_memory_expires_exactly_at_expiration_time():
    repository = InMemoryMemoryRepository()

    created_at = datetime(2026, 7, 24, tzinfo=timezone.utc)
    expires_at = created_at + timedelta(hours=1)

    repository.upsert(
        make_candidate(),
        now=created_at,
        expires_at=expires_at,
    )

    active = repository.list_active(
        user_id=105,
        at=expires_at,
    )

    assert active == []


def test_memory_without_expiration_remains_active():
    repository = InMemoryMemoryRepository()
    created_at = datetime(2026, 7, 24, tzinfo=timezone.utc)

    stored = repository.upsert(
        make_candidate(),
        now=created_at,
        expires_at=None,
    )

    active = repository.list_active(
        user_id=105,
        at=created_at + timedelta(days=365),
    )

    assert active == [stored]


def test_list_active_only_returns_requested_user():
    repository = InMemoryMemoryRepository()
    now = datetime(2026, 7, 24, tzinfo=timezone.utc)

    user_105_memory = repository.upsert(
        make_candidate(user_id=105),
        now=now,
    )

    repository.upsert(
        make_candidate(
            user_id=200,
            content="Another user prefers playing sniper.",
        ),
        now=now,
    )

    active = repository.list_active(
        user_id=105,
        at=now,
    )

    assert active == [user_105_memory]
    assert all(memory.key.user_id == 105 for memory in active)


def test_updating_one_memory_does_not_change_other_memories():
    repository = InMemoryMemoryRepository()

    first_time = datetime(2026, 7, 24, tzinfo=timezone.utc)
    second_time = first_time + timedelta(hours=1)

    repository.upsert(
        make_candidate(
            slot="preferred_role",
            value="sniper",
        ),
        now=first_time,
    )

    unchanged_memory = repository.upsert(
        make_candidate(
            slot="play_style",
            value="defensive",
            content="User prefers a defensive play style.",
        ),
        now=first_time,
    )

    repository.upsert(
        make_candidate(
            slot="preferred_role",
            value="assault_rifle",
            content="User now prefers assault rifles.",
        ),
        now=second_time,
    )

    assert len(repository) == 2
    assert repository.get(unchanged_memory.key) == unchanged_memory