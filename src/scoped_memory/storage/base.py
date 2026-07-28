from datetime import datetime
from typing import Protocol

from scoped_memory.models import (
    ConversationEvent,
    ConversationSession,
    ManagedConversationSession,
    MemoryCandidate,
    MemoryKey,
    StoredMemory,
)


class MemoryRepository(Protocol):
    def upsert(
        self,
        candidate: MemoryCandidate,
        *,
        now: datetime,
        expires_at: datetime | None = None,
        embedding: tuple[float, ...] = (),
        embedding_model: str | None = None,
    ) -> StoredMemory: ...

    def get(self, key: MemoryKey) -> StoredMemory | None: ...

    def list_active(self, *, user_id: int, at: datetime) -> list[StoredMemory]: ...

    def list_all(self, *, user_id: int) -> list[StoredMemory]: ...

    def get_by_id(self, *, user_id: int, memory_id: str) -> StoredMemory | None: ...

    def delete(self, *, user_id: int, memory_id: str) -> bool: ...

    def delete_user(self, *, user_id: int) -> int: ...

    def update_embedding(
        self,
        *,
        user_id: int,
        memory_id: str,
        embedding: tuple[float, ...],
        embedding_model: str,
    ) -> StoredMemory | None: ...

    def health_check(self) -> bool: ...

    def create_session(
        self, session: ConversationSession, *, created_at: datetime
    ) -> ManagedConversationSession: ...

    def get_session(
        self, *, user_id: int, session_id: str
    ) -> ManagedConversationSession | None: ...

    def append_session_event(
        self, event: ConversationEvent, *, max_events: int = 500
    ) -> ConversationEvent: ...

    def list_session_events(
        self, *, user_id: int, session_id: str
    ) -> list[ConversationEvent]: ...

    def finalize_managed_session(
        self,
        *,
        user_id: int,
        session_id: str,
        finalized_at: datetime,
        extracted_count: int,
        selected_count: int,
        memory_ids: tuple[str, ...],
    ) -> ManagedConversationSession: ...
