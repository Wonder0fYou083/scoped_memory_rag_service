from typing import Protocol, Sequence

from scoped_memory.models import (
    ConversationEvent,
    MemoryCandidate
)

class MemoryExtractor(Protocol):
    def extract(
        self,
        events: Sequence[ConversationEvent],
    ) -> list[MemoryCandidate]:
        ...