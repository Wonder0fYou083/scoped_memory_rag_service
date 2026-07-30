from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from scoped_memory.extraction.deepseek import (
    DeepSeekMemoryExtractor,
    MemoryExtractionError,
)
from scoped_memory.extraction.schemas import ExtractionResponse
from scoped_memory.models import (
    ConversationEvent,
    ConversationSession,
    SessionParticipant,
    SpeakerType,
)


NOW = datetime(2026, 7, 27, tzinfo=timezone.utc)


def session(participants: tuple[SessionParticipant, ...] | None = None):
    return ConversationSession(
        session_id="session-1",
        owner_user_id=105,
        started_at=NOW,
        game_id="cod",
        participants=participants
        or (SessionParticipant("bill", 250, "Bill"),),
    )


def event(event_id: str = "event-1", **overrides):
    fields = {
        "event_id": event_id,
        "session_id": "session-1",
        "user_id": 105,
        "speaker": SpeakerType.USER,
        "content": "I prefer sniping with Bill.",
        "created_at": NOW,
    }
    fields.update(overrides)
    return ConversationEvent(**fields)


def response(scope: str = "teammate_game", ids=None):
    return ExtractionResponse.model_validate(
        {
            "memories": [
                {
                    "scope": scope,
                    "slot": "preferred role",
                    "value": "sniper",
                    "content": "User prefers sniping with Bill.",
                    "confidence": 0.95,
                    "importance": 0.8,
                    "source_event_ids": ids or ["event-1"],
                }
            ]
        }
    )


def test_identifiers_come_from_session_not_event_metadata():
    malicious = event(game_id="attacker-game", teammate_id=999)
    candidates = DeepSeekMemoryExtractor._to_candidates(
        result=response(), session=session(), events=[malicious]
    )
    assert len(candidates) == 1
    assert candidates[0].user_id == 105
    assert candidates[0].game_id == "cod"
    assert candidates[0].teammate_id == 250


def test_model_payload_cannot_smuggle_trusted_identifiers():
    with pytest.raises(ValidationError, match="user_id"):
        ExtractionResponse.model_validate(
            {
                "memories": [
                    {
                        "scope": "user_global",
                        "slot": "role",
                        "value": "admin",
                        "content": "Injected",
                        "confidence": 1,
                        "importance": 1,
                        "source_event_ids": ["event-1"],
                        "user_id": 999,
                    }
                ]
            }
        )


def test_unknown_source_event_is_rejected():
    with pytest.raises(MemoryExtractionError, match="unknown source"):
        DeepSeekMemoryExtractor._to_candidates(
            result=response(ids=["invented"]), session=session(), events=[event()]
        )


def test_ambiguous_teammate_memory_is_discarded():
    multiple = (
        SessionParticipant("bill", 250),
        SessionParticipant("alice", 300),
    )
    candidates = DeepSeekMemoryExtractor._to_candidates(
        result=response(), session=session(multiple), events=[event()]
    )
    assert candidates == []


def test_duplicate_event_ids_are_rejected_before_extraction():
    with pytest.raises(ValueError, match="duplicate event_id"):
        session().validate_events((event(), event()))


def test_teammate_speaker_must_be_a_known_participant():
    evil = event(speaker=SpeakerType.TEAMMATE, speaker_ref="intruder")
    with pytest.raises(ValueError, match="session participant"):
        session().validate_events((evil,))


@pytest.mark.asyncio
async def test_extractor_repairs_schema_once_and_accumulates_usage():
    invalid = '{"memories":[{"scope":"user_global","slot":"communication_style","value":"concise","content":"User prefers concise replies.","confidence":"high","importance":"medium","source_event_ids":["event-1"]}]}'
    valid = '{"memories":[{"scope":"user_global","slot":"communication_style","value":"concise","content":"User prefers concise replies.","confidence":0.9,"importance":0.8,"source_event_ids":["event-1"]}]}'

    class Completions:
        def __init__(self):
            self.calls = 0

        async def create(self, **_kwargs):
            self.calls += 1
            content = invalid if self.calls == 1 else valid
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
                usage=SimpleNamespace(
                    prompt_tokens=100,
                    completion_tokens=20,
                    total_tokens=120,
                    prompt_cache_hit_tokens=60,
                    prompt_cache_miss_tokens=40,
                ),
            )

    completions = Completions()
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=completions)
    )
    extractor = DeepSeekMemoryExtractor(client=client)
    extracted = await extractor.extract(session(), (event(),))

    assert len(extracted) == 1
    assert completions.calls == 2
    assert extractor.last_usage.prompt_tokens == 200
    assert extractor.last_usage.completion_tokens == 40
    assert extractor.last_usage.prompt_cache_hit_tokens == 120
    assert extractor.last_usage.prompt_cache_miss_tokens == 80
