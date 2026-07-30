from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from scoped_memory.models import (
    ConversationEvent,
    ConversationSession,
    MemoryCandidate,
    MemoryScope,
    SessionParticipant,
    SpeakerType,
)
from scoped_memory.retrieval.models import RetrievalQuery


@dataclass(slots=True, frozen=True)
class SyntheticCase:
    case_id: str
    session: ConversationSession
    events: tuple[ConversationEvent, ...]
    expected: MemoryCandidate | None
    query: RetrievalQuery | None


def build_cases() -> list[SyntheticCase]:
    """Build 100 durable-memory cases and 20 abstention cases deterministically."""

    origin = datetime(2026, 1, 1, tzinfo=timezone.utc)
    styles = ("concise", "detailed", "calm", "direct", "encouraging")
    roles = ("sniper", "support", "scout", "tank", "medic")
    calls = ("call_targets", "watch_flanks", "share_resources", "stay_close", "rotate_early")
    cases: list[SyntheticCase] = []
    for index in range(25):
        user_id = 10_001 + index
        teammate_id = 20_001 + index
        game_id = f"game-{index % 5}"
        started = origin + timedelta(days=index)
        participant = SessionParticipant(
            speaker_ref=f"teammate-{index}",
            user_id=teammate_id,
            display_name=f"Teammate {index}",
        )
        definitions = (
            (
                "user-global",
                MemoryScope.USER_GLOBAL,
                "communication_style",
                styles[index % len(styles)],
                f"I always prefer {styles[index % len(styles)]} communication.",
                "What is my preferred communication style?",
                None,
                None,
            ),
            (
                "user-game",
                MemoryScope.USER_GAME,
                "preferred_role",
                roles[index % len(roles)],
                f"In this game I consistently prefer the {roles[index % len(roles)]} role.",
                "Which role should I play in this game?",
                game_id,
                None,
            ),
            (
                "teammate-global",
                MemoryScope.TEAMMATE_GLOBAL,
                "coordination_style",
                calls[index % len(calls)],
                f"Across all games with Teammate {index}, I want us to {calls[index % len(calls)]}.",
                "Across all games, what is my coordination style with this teammate?",
                None,
                teammate_id,
            ),
            (
                "teammate-game",
                MemoryScope.TEAMMATE_GAME,
                "game_coordination",
                calls[(index + 1) % len(calls)],
                f"In this game with Teammate {index}, we always {calls[(index + 1) % len(calls)]}.",
                "What is our game coordination habit with this teammate?",
                game_id,
                teammate_id,
            ),
        )
        for offset, (
            label,
            scope,
            slot,
            value,
            content,
            query_text,
            memory_game_id,
            memory_teammate_id,
        ) in enumerate(definitions):
            case_id = f"{label}-{index:02d}"
            session = ConversationSession(
                session_id=f"session-{case_id}",
                owner_user_id=user_id,
                started_at=started + timedelta(minutes=offset),
                game_id=game_id,
                participants=(participant,),
            )
            event = ConversationEvent(
                event_id=f"event-{case_id}",
                session_id=session.session_id,
                user_id=user_id,
                speaker=SpeakerType.USER,
                content=content,
                created_at=session.started_at,
            )
            expected = MemoryCandidate(
                user_id=user_id,
                scope=scope,
                slot=slot,
                value=value,
                content=content,
                confidence=0.9,
                importance=0.8,
                game_id=memory_game_id,
                teammate_id=memory_teammate_id,
                source_event_ids=(event.event_id,),
            )
            query = RetrievalQuery(
                user_id=user_id,
                text=query_text,
                game_id=game_id,
                teammate_ids=(teammate_id,),
                top_k=5,
                semantic_top_n=20,
                min_score=0,
            )
            cases.append(SyntheticCase(case_id, session, (event,), expected, query))

    for index in range(20):
        user_id = 30_001 + index
        case_id = f"transient-{index:02d}"
        session = ConversationSession(
            session_id=f"session-{case_id}",
            owner_user_id=user_id,
            started_at=origin + timedelta(days=40 + index),
        )
        event = ConversationEvent(
            event_id=f"event-{case_id}",
            session_id=session.session_id,
            user_id=user_id,
            speaker=SpeakerType.USER,
            content="I am waiting in the lobby right now. What time is it?",
            created_at=session.started_at,
        )
        cases.append(SyntheticCase(case_id, session, (event,), None, None))
    return cases
