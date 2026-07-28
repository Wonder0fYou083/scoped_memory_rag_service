from collections.abc import Sequence
from typing import Protocol

from scoped_memory.models import (
    ConversationEvent,
    ConversationSession,
    MemoryCandidate,
)


class MemoryExtractor(Protocol):
    async def extract(
        self,
        session: ConversationSession,
        events: Sequence[ConversationEvent],
    ) -> list[MemoryCandidate]:
        ...
