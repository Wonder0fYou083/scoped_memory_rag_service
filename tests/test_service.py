from collections.abc import Sequence
from datetime import datetime, timedelta, timezone

import pytest

from scoped_memory.models import (
    ConversationEvent,
    MemoryCandidate,
    MemoryScope,
    SpeakerType,
)
from scoped_memory.policies.selective import (
    SelectiveMemoryPolicy,
)
from scoped_memory.service import SessionMemoryService
from scoped_memory.storage.in_memory import (
    InMemoryMemoryRepository,
)


class FakeMemoryExtractor:
    def __init__(
        self,
        candidates: Sequence[MemoryCandidate],
    ) -> None:
        self.candidates = list(candidates)
        self.received_events: tuple[ConversationEvent, ...] = ()

    async def extract(
        self,
        events: Sequence[ConversationEvent],
    ) -> list[MemoryCandidate]:
        self.received_events = tuple(events)
        return list(self.candidates)


def make_event() -> ConversationEvent:
    return ConversationEvent(
        event_id="event-1",
        session_id="session-1",
        user_id=105,
        speaker=SpeakerType.USER,
        content="I prefer playing sniper in COD.",
        created_at=datetime(
            2026,
            7,
            24,
            tzinfo=timezone.utc,
        ),
        game_id="cod",
    )


def make_candidate(**overrides) -> MemoryCandidate:
    fields = {
        "user_id": 105,
        "scope": MemoryScope.USER_GAME,
        "slot": "preferred_role",
        "value": "sniper",
        "content": "User prefers playing sniper in COD.",
        "confidence": 0.9,
        "importance": 0.8,
        "game_id": "cod",
        "source_event_ids": ("event-1",),
    }
    fields.update(overrides)
    return MemoryCandidate(**fields)


@pytest.mark.asyncio
async def test_finalize_extracts_filters_and_stores_memory():
    accepted = make_candidate()

    rejected = make_candidate(
        slot="temporary_action",
        value="push_b",
        content="User wants to push B right now.",
        confidence=0.9,
        importance=0.2,
    )

    extractor = FakeMemoryExtractor(
        [accepted, rejected]
    )
    repository = InMemoryMemoryRepository()

    service = SessionMemoryService(
        extractor=extractor,
        policy=SelectiveMemoryPolicy(),
        repository=repository,
    )

    event = make_event()
    now = datetime(
        2026,
        7,
        24,
        12,
        tzinfo=timezone.utc,
    )

    result = await service.finalize_session(
        [event],
        now=now,
    )

    assert result.extracted_count == 2
    assert result.selected_count == 1
    assert len(result.stored_memories) == 1
    assert len(repository) == 1

    stored = result.stored_memories[0]

    assert stored.value == "sniper"
    assert stored.created_at == now
    assert extractor.received_events == (event,)


@pytest.mark.asyncio
async def test_finalize_updates_existing_slot():
    extractor = FakeMemoryExtractor(
        [make_candidate(value="sniper")]
    )
    repository = InMemoryMemoryRepository()

    service = SessionMemoryService(
        extractor=extractor,
        policy=SelectiveMemoryPolicy(),
        repository=repository,
    )

    first_time = datetime(
        2026,
        7,
        24,
        12,
        tzinfo=timezone.utc,
    )
    second_time = first_time + timedelta(hours=1)

    first_result = await service.finalize_session(
        [make_event()],
        now=first_time,
    )

    extractor.candidates = [
        make_candidate(
            value="assault_rifle",
            content="User now prefers assault rifles in COD.",
            source_event_ids=("event-2",),
        )
    ]

    second_result = await service.finalize_session(
        [make_event()],
        now=second_time,
    )

    old = first_result.stored_memories[0]
    new = second_result.stored_memories[0]

    assert len(repository) == 1
    assert new.memory_id == old.memory_id
    assert new.created_at == old.created_at
    assert new.updated_at == second_time
    assert new.value == "assault_rifle"


@pytest.mark.asyncio
async def test_finalize_handles_no_extracted_memories():
    extractor = FakeMemoryExtractor([])
    repository = InMemoryMemoryRepository()

    service = SessionMemoryService(
        extractor=extractor,
        policy=SelectiveMemoryPolicy(),
        repository=repository,
    )

    result = await service.finalize_session(
        [make_event()],
        now=datetime.now(timezone.utc),
    )

    assert result.extracted_count == 0
    assert result.selected_count == 0
    assert result.stored_memories == ()
    assert len(repository) == 0


@pytest.mark.asyncio
async def test_finalize_applies_expiration():
    extractor = FakeMemoryExtractor([make_candidate()])
    repository = InMemoryMemoryRepository()

    service = SessionMemoryService(
        extractor=extractor,
        policy=SelectiveMemoryPolicy(),
        repository=repository,
    )

    now = datetime(
        2026,
        7,
        24,
        tzinfo=timezone.utc,
    )
    expires_at = now + timedelta(days=30)

    result = await service.finalize_session(
        [make_event()],
        now=now,
        expires_at=expires_at,
    )

    stored = result.stored_memories[0]

    assert stored.expires_at == expires_at
    assert not stored.is_expired(now)
    assert stored.is_expired(expires_at)