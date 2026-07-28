from datetime import datetime
from dataclasses import replace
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
        embedding: tuple[float, ...] = (),
        embedding_model: str | None = None,
    ) -> StoredMemory:
        key = candidate.to_key()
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
                embedding=embedding,
                embedding_model=embedding_model,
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
                embedding=embedding,
                embedding_model=embedding_model,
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
        return [
            memory
            for memory in self._memories.values()
            if memory.key.user_id == user_id and not memory.is_expired(at)
        ]

    def __len__(self) -> int:
        return len(self._memories)

    def list_all(self, *, user_id: int) -> list[StoredMemory]:
        return [
            memory
            for memory in self._memories.values()
            if memory.key.user_id == user_id
        ]

    def get_by_id(self, *, user_id: int, memory_id: str) -> StoredMemory | None:
        return next(
            (
                memory
                for memory in self._memories.values()
                if memory.key.user_id == user_id and memory.memory_id == memory_id
            ),
            None,
        )

    def delete(self, *, user_id: int, memory_id: str) -> bool:
        memory = self.get_by_id(user_id=user_id, memory_id=memory_id)
        if memory is None:
            return False
        del self._memories[memory.key]
        return True

    def delete_user(self, *, user_id: int) -> int:
        keys = [key for key in self._memories if key.user_id == user_id]
        for key in keys:
            del self._memories[key]
        return len(keys)

    def update_embedding(
        self,
        *,
        user_id: int,
        memory_id: str,
        embedding: tuple[float, ...],
        embedding_model: str,
    ) -> StoredMemory | None:
        memory = self.get_by_id(user_id=user_id, memory_id=memory_id)
        if memory is None:
            return None
        updated = replace(
            memory, embedding=embedding, embedding_model=embedding_model
        )
        self._memories[memory.key] = updated
        return updated

    def health_check(self) -> bool:
        return True
