from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from scoped_memory.extraction.base import MemoryExtractor
from scoped_memory.models import (
    ConversationEvent,
    StoredMemory,
)
from scoped_memory.policies.selective import (
    SelectiveMemoryPolicy,
)
from scoped_memory.storage.in_memory import (
    InMemoryMemoryRepository,
)

@dataclass(slots=True, frozen=True)
class FinalizeSessionResult:
    extracted_count: int
    selected_count: int
    stored_memories: tuple[StoredMemory, ...]

class SessionMemoryService:
    def __init__(
        self,
        *,
        extractor: MemoryExtractor,
        policy: SelectiveMemoryPolicy,
        repository: InMemoryMemoryRepository,
    ) -> None:
        self._extractor = extractor
        self._policy = policy
        self._repository = repository

    async def finalize_session(
        self,
        events: Sequence[ConversationEvent],
        *,
        now: datetime,
        expires_at: datetime | None = None,
    ) -> FinalizeSessionResult:
        candidates = await self._extractor.extract(events)
        selected = self._policy.select(candidates)

        stored = [
            self._repository.upsert(
                candidate,
                now=now,
                expires_at=expires_at,
            )
            for candidate in selected
        ]

        return FinalizeSessionResult(
            extracted_count=len(candidates),
            selected_count=len(selected),
            stored_memories=tuple(stored),
        )

    