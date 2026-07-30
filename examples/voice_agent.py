"""Voice-backend integration skeleton.

Audio transport/STT/TTS remain the voice product's responsibility. This module
shows exactly where memory calls enter the realtime loop.
"""

from datetime import datetime, timezone
from uuid import uuid4

from scoped_memory import MemoryClient, SpeakerType
from scoped_memory.models import ConversationEvent, ConversationSession


class VoiceMemoryBridge:
    def __init__(self, memory: MemoryClient, *, user_id: int, game_id: str | None):
        self.memory = memory
        self.user_id = user_id
        self.game_id = game_id
        self.session_id = f"voice-{uuid4()}"

    async def start(self) -> None:
        await self.memory.add_session(
            ConversationSession(
                session_id=self.session_id,
                owner_user_id=self.user_id,
                started_at=datetime.now(timezone.utc),
                game_id=self.game_id,
            )
        )

    async def on_final_stt_transcript(self, text: str) -> list[dict]:
        response = await self.memory.add_turn(
            session_id=self.session_id,
            event_id=f"stt-{uuid4()}",
            content=text,
        )
        # Prepend this list to the messages sent to the conversational model.
        return response["prompt_messages"]

    async def on_agent_reply(self, text: str) -> None:
        await self.memory.append_event(
            ConversationEvent(
                event_id=f"agent-{uuid4()}",
                session_id=self.session_id,
                user_id=self.user_id,
                speaker=SpeakerType.AGENT,
                content=text,
                created_at=datetime.now(timezone.utc),
            )
        )

    async def end(self) -> dict:
        return await self.memory.finalize_session(self.session_id)
