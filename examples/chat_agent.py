"""Minimal chat-agent integration using the async SDK.

Set MEMORY_SERVICE_URL and MEMORY_ACCESS_TOKEN, then run this file. Replace the
placeholder response function with your own chat model call.
"""

import asyncio
from datetime import datetime, timezone
import os
from uuid import uuid4

from scoped_memory import ConversationSession, MemoryClient, SpeakerType
from scoped_memory.models import ConversationEvent


async def call_chat_model(user_text: str, prompt_messages: list[dict]) -> str:
    memory_note = " with memory context" if prompt_messages else ""
    return f"Demo agent{memory_note}: you said {user_text!r}"


async def main() -> None:
    base_url = os.environ.get("MEMORY_SERVICE_URL", "http://localhost:8080")
    token = os.environ["MEMORY_ACCESS_TOKEN"]
    user_id = int(os.environ.get("MEMORY_USER_ID", "105"))
    session_id = f"chat-{uuid4()}"
    now = datetime.now(timezone.utc)
    async with MemoryClient(base_url=base_url, api_key=token) as memory:
        await memory.add_session(
            ConversationSession(
                session_id=session_id,
                owner_user_id=user_id,
                started_at=now,
                game_id=os.environ.get("MEMORY_GAME_ID") or None,
            )
        )
        while True:
            user_text = await asyncio.to_thread(input, "you> ")
            if user_text.strip().casefold() in {"quit", "exit"}:
                break
            turn = await memory.add_turn(
                session_id=session_id,
                event_id=str(uuid4()),
                content=user_text,
            )
            reply = await call_chat_model(user_text, turn["prompt_messages"])
            print(reply)
            await memory.append_event(
                ConversationEvent(
                    event_id=str(uuid4()),
                    session_id=session_id,
                    user_id=user_id,
                    speaker=SpeakerType.AGENT,
                    content=reply,
                    created_at=datetime.now(timezone.utc),
                )
            )
        result = await memory.finalize_session(session_id)
        print(f"stored {result['selected_count']} durable memories")


if __name__ == "__main__":
    asyncio.run(main())
