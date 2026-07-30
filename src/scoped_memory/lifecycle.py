from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import asyncio

from scoped_memory.embeddings.base import EmbeddingProvider
from scoped_memory.models import MemoryCandidate, StoredMemory
from scoped_memory.policies.canonicalization import RuleBasedCanonicalizer
from scoped_memory.storage.base import MemoryRepository


@dataclass(slots=True, frozen=True)
class ReindexResult:
    examined_count: int
    updated_count: int
    embedding_model: str


class MemoryLifecycleService:
    def __init__(
        self,
        *,
        repository: MemoryRepository,
        embedder: EmbeddingProvider,
        canonicalizer: RuleBasedCanonicalizer | None = None,
    ) -> None:
        self._repository = repository
        self._embedder = embedder
        self._canonicalizer = canonicalizer or RuleBasedCanonicalizer()

    def list_memories(self, *, user_id: int) -> list[StoredMemory]:
        return self._repository.list_all(user_id=user_id)

    def get_memory(self, *, user_id: int, memory_id: str) -> StoredMemory | None:
        return self._repository.get_by_id(user_id=user_id, memory_id=memory_id)

    def delete_memory(self, *, user_id: int, memory_id: str) -> bool:
        return self._repository.delete(user_id=user_id, memory_id=memory_id)

    def delete_all(self, *, user_id: int) -> int:
        return self._repository.delete_user(user_id=user_id)

    def delete_user_data(self, *, user_id: int) -> tuple[int, int]:
        """Delete memories plus managed sessions and their cascaded events."""
        return self._repository.delete_user_data(user_id=user_id)

    async def correct_memory(
        self,
        *,
        user_id: int,
        memory_id: str,
        now: datetime,
        value: str | None = None,
        content: str | None = None,
        confidence: float | None = None,
        importance: float | None = None,
        expires_at: datetime | None = None,
        clear_expiration: bool = False,
    ) -> StoredMemory | None:
        existing = self.get_memory(user_id=user_id, memory_id=memory_id)
        if existing is None:
            return None
        candidate = self._canonicalizer.canonicalize(
            MemoryCandidate(
                user_id=user_id,
                scope=existing.key.scope,
                slot=existing.key.slot,
                value=value if value is not None else existing.value,
                content=content if content is not None else existing.content,
                confidence=(
                    confidence if confidence is not None else existing.confidence
                ),
                importance=(
                    importance if importance is not None else existing.importance
                ),
                game_id=existing.key.game_id,
                teammate_id=existing.key.teammate_id,
                source_event_ids=existing.source_event_ids,
            )
        )
        text = f"{candidate.slot}: {candidate.value}. {candidate.content}"
        vectors = await self._embedder.embed([text])
        if len(vectors) != 1:
            raise RuntimeError("embedder returned the wrong number of vectors")
        expiration = (
            None
            if clear_expiration
            else expires_at if expires_at is not None else existing.expires_at
        )
        return await asyncio.to_thread(
            self._repository.upsert,
            candidate,
            now=now,
            expires_at=expiration,
            embedding=vectors[0],
            embedding_model=self._embedder.model_name,
        )

    async def reindex(self, *, user_id: int) -> ReindexResult:
        memories = await asyncio.to_thread(
            self._repository.list_all, user_id=user_id
        )
        stale = [
            memory
            for memory in memories
            if not memory.embedding
            or memory.embedding_model != self._embedder.model_name
        ]
        if not stale:
            return ReindexResult(
                examined_count=len(memories),
                updated_count=0,
                embedding_model=self._embedder.model_name,
            )
        vectors = await self._embedder.embed(
            [
                f"{memory.key.slot}: {memory.value}. {memory.content}"
                for memory in stale
            ]
        )
        if len(vectors) != len(stale):
            raise RuntimeError("embedder returned the wrong number of vectors")
        updated = 0
        for memory, vector in zip(stale, vectors, strict=True):
            persisted = await asyncio.to_thread(
                self._repository.update_embedding,
                user_id=user_id,
                memory_id=memory.memory_id,
                embedding=vector,
                embedding_model=self._embedder.model_name,
            )
            if persisted:
                updated += 1
        return ReindexResult(
            examined_count=len(memories),
            updated_count=updated,
            embedding_model=self._embedder.model_name,
        )
