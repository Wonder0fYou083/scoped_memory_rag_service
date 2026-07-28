import asyncio
from datetime import datetime, timezone

from dotenv import load_dotenv

from scoped_memory.extraction.deepseek import DeepSeekMemoryExtractor
from scoped_memory.models import (
    ConversationEvent,
    ConversationSession,
    SessionParticipant,
    SpeakerType,
)


async def main() -> None:
    load_dotenv()
    extractor = DeepSeekMemoryExtractor.from_env()
    now = datetime.now(timezone.utc)
    session = ConversationSession(
        session_id="session-1",
        owner_user_id=105,
        started_at=now,
        game_id="cod",
        participants=(SessionParticipant("bill", 250, "Bill"),),
    )
    events = [
        ConversationEvent(
            event_id="event-1",
            session_id=session.session_id,
            user_id=session.owner_user_id,
            speaker=SpeakerType.USER,
            content="I prefer playing sniper when I play Call of Duty with Bill.",
            created_at=now,
        ),
        ConversationEvent(
            event_id="event-2",
            session_id=session.session_id,
            user_id=session.owner_user_id,
            speaker=SpeakerType.USER,
            content="Push B right now.",
            created_at=now,
        ),
    ]
    candidates = await extractor.extract(session, events)
    for candidate in candidates:
        print(candidate)


if __name__ == "__main__":
    asyncio.run(main())
