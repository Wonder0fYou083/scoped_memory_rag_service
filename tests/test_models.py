from dataclasses import FrozenInstanceError
from datetime import datetime, timezone

import pytest

from scoped_memory.models import (
    ConversationEvent,
    MemoryCandidate,
    MemoryScope,
    SpeakerType,
    StoredMemory
)


def make_candidate(**overrides) -> MemoryCandidate:
    """Create a valid candidate and allow individual fields to be overridden."""
    fields = {
        "user_id": 105,
        "scope": MemoryScope.USER_GLOBAL,
        "slot": "preferred_role",
        "value": "sniper",
        "content": "User prefers playing sniper.",
        "confidence": 0.9,
        "importance": 0.8,
        "source_event_ids": ("event-1",),
    }
    fields.update(overrides)
    return MemoryCandidate(**fields)


def test_create_valid_conversation_event():
    event = ConversationEvent(
        event_id="event-1",
        session_id="session-1",
        user_id=105,
        speaker=SpeakerType.USER,
        content="I like playing sniper.",
        created_at=datetime.now(timezone.utc),
        game_id="cod",
        teammate_id=250,
    )

    assert event.event_id == "event-1"
    assert event.session_id == "session-1"
    assert event.speaker == SpeakerType.USER
    assert event.content == "I like playing sniper."
    assert event.game_id == "cod"
    assert event.teammate_id == 250


def test_create_valid_teammate_game_candidate():
    candidate = make_candidate(
        scope=MemoryScope.TEAMMATE_GAME,
        content="User prefers playing sniper with Bill in COD.",
        game_id="cod",
        teammate_id=250,
    )

    assert candidate.scope == MemoryScope.TEAMMATE_GAME
    assert candidate.slot == "preferred_role"
    assert candidate.value == "sniper"
    assert candidate.game_id == "cod"
    assert candidate.teammate_id == 250
    assert candidate.source_event_ids == ("event-1",)


@pytest.mark.parametrize("content", ["", " ", "   "])
def test_event_content_cannot_be_empty(content: str):
    with pytest.raises(ValueError, match="content cannot be empty"):
        ConversationEvent(
            event_id="event-1",
            session_id="session-1",
            user_id=105,
            speaker=SpeakerType.USER,
            content=content,
            created_at=datetime.now(timezone.utc),
        )


def test_game_scope_requires_game_id():
    with pytest.raises(ValueError, match="game scope requires game_id"):
        make_candidate(
            scope=MemoryScope.USER_GAME,
            game_id=None,
        )


def test_teammate_scope_requires_teammate_id():
    with pytest.raises(
        ValueError,
        match="teammate scope requires teammate_id",
    ):
        make_candidate(
            scope=MemoryScope.TEAMMATE_GLOBAL,
            teammate_id=None,
        )


def test_teammate_game_scope_requires_both_ids():
    with pytest.raises(ValueError, match="game scope requires game_id"):
        make_candidate(
            scope=MemoryScope.TEAMMATE_GAME,
            teammate_id=250,
            game_id=None,
        )

    with pytest.raises(
        ValueError,
        match="teammate scope requires teammate_id",
    ):
        make_candidate(
            scope=MemoryScope.TEAMMATE_GAME,
            game_id="cod",
            teammate_id=None,
        )


@pytest.mark.parametrize("confidence", [-0.1, 1.1])
def test_confidence_must_be_within_valid_range(confidence: float):
    with pytest.raises(ValueError, match="confidence must be within"):
        make_candidate(confidence=confidence)


@pytest.mark.parametrize("importance", [-0.1, 1.1])
def test_importance_must_be_within_valid_range(importance: float):
    with pytest.raises(ValueError, match="importance must be within"):
        make_candidate(importance=importance)


@pytest.mark.parametrize(
    ("field", "value", "expected_message"),
    [
        ("slot", "   ", "slot cannot be empty"),
        ("value", "", "value cannot be empty"),
        ("content", " ", "content cannot be empty"),
    ],
)
def test_memory_text_fields_cannot_be_empty(
    field: str,
    value: str,
    expected_message: str,
):
    with pytest.raises(ValueError, match=expected_message):
        make_candidate(**{field: value})


@pytest.mark.parametrize("score", [0.0, 1.0])
def test_score_boundaries_are_allowed(score: float):
    candidate = make_candidate(
        confidence=score,
        importance=score,
    )

    assert candidate.confidence == score
    assert candidate.importance == score


def test_conversation_event_is_immutable():
    event = ConversationEvent(
        event_id="event-1",
        session_id="session-1",
        user_id=105,
        speaker=SpeakerType.USER,
        content="I like playing sniper.",
        created_at=datetime.now(timezone.utc),
    )

    with pytest.raises(FrozenInstanceError):
        event.content = "Modified content"

def test_same_slot_and_scope_produce_same_key():
    old = make_candidate(
        scope=MemoryScope.TEAMMATE_GAME,
        value="sniper",
        game_id="cod",
        teammate_id=250,
    )

    new = make_candidate(
        scope=MemoryScope.TEAMMATE_GAME,
        value="assault_rifle",
        game_id="cod",
        teammate_id=250,
    )

    assert old.to_key() == new.to_key()

def test_different_teammates_produce_different_keys():
    first = make_candidate(
        scope=MemoryScope.TEAMMATE_GAME,
        game_id="cod",
        teammate_id=250,
    )

    second = make_candidate(
        scope=MemoryScope.TEAMMATE_GAME,
        game_id="cod",
        teammate_id=300,
    )

    assert first.to_key() != second.to_key()

def test_memory_key_is_hashable():
    candidate = make_candidate()
    key = candidate.to_key()

    memories = {key: "sniper"}

    assert memories[key] == "sniper"

def test_updated_at_cannot_be_before_created_at():
    created_at = datetime(2026, 7, 24, tzinfo=timezone.utc)
    updated_at = datetime(2026, 7, 23, tzinfo=timezone.utc)

    with pytest.raises(
        ValueError,
        match="updated_at cannot be before created_at",
    ):
        StoredMemory(
            memory_id="memory-1",
            key=make_candidate().to_key(),
            value="sniper",
            content="User prefers playing sniper.",
            confidence=0.9,
            importance=0.8,
            source_event_ids=("event-1",),
            created_at=created_at,
            updated_at=updated_at,
        )

def test_memory_expiration():
    created_at = datetime(2026, 7, 20, tzinfo=timezone.utc)
    expires_at = datetime(2026, 7, 25, tzinfo=timezone.utc)

    memory = StoredMemory(
        memory_id="memory-1",
        key=make_candidate().to_key(),
        value="sniper",
        content="User prefers playing sniper.",
        confidence=0.9,
        importance=0.8,
        source_event_ids=("event-1",),
        created_at=created_at,
        updated_at=created_at,
        expires_at=expires_at,
    )

    assert not memory.is_expired(
        datetime(2026, 7, 24, tzinfo=timezone.utc)
    )
    assert memory.is_expired(
        datetime(2026, 7, 26, tzinfo=timezone.utc)
    )

