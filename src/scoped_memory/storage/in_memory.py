from datetime import datetime
from uuid import uuid4

from scoped_memory.models import (
    MemoryCandidate,
    MemoryKey,
    StoredMemory,
)


class InMemoryMemoryRepository:
    def __init__(self) -> None:
        self._memories: dict[MemoryKey, StoredMemory] = {}

    def upsert(
        self,
        candidate: MemoryCandidate,
        *,
        now: datetime,
        expires_at: datetime | None = None,
    ) -> StoredMemory:
        key = candidate.to_key();
        existing = self._memories.get(key)
        if existing is None:
            memory = StoredMemory(
                memory_id=str(uuid4()),
                key=key,
                value=candidate.value,
                content=candidate.content,
                confidence=candidate.confidence,
                importance=candidate.importance,
                source_event_ids=candidate.source_event_ids,
                created_at=now,
                updated_at=now,
                expires_at=expires_at,
            )
        else:
            memory = StoredMemory(
                memory_id=existing.memory_id,
                key=key,
                value=candidate.value,
                content=candidate.content,
                confidence=candidate.confidence,
                importance=candidate.importance,
                source_event_ids=candidate.source_event_ids,
                created_at=existing.created_at,
                updated_at=now,
                expires_at=expires_at,
            )
        self._memories[key] = memory
        return memory
    
    def get(self, key: MemoryKey) -> StoredMemory | None:
        return self._memories.get(key)

    def list_active(
        self,
        *,
        user_id: int,
        at: datetime,
    ) -> list[StoredMemory]:
        return[memory for memory in self._memories.values() 
               if memory.key.user_id == user_id and not memory.is_expired(at)]

    def __len__(self) -> int:
        return len(self._memories)