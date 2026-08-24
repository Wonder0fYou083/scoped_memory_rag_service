from datetime import datetime
from dataclasses import replace
from threading import RLock
from uuid import uuid4

from scoped_memory.models import (
    ConversationEvent,
    ConversationSession,
    FinalizationCommit,
    ManagedConversationSession,
    MemoryCandidate,
    MemoryKey,
    PreparedMemory,
    SessionStatus,
    StoredGameKnowledge,
    StoredGameSlang,
    StoredToxicPhrase,
    StoredMemory,
)
from scoped_memory.retrieval.keying import knowledge_index_keys, slang_index_keys
from scoped_memory.storage.base import (
    IndexedGameKnowledgeMatch,
    IndexedGameSlangMatch,
)


class InMemoryMemoryRepository:
    def __init__(self) -> None:
        self._memories: dict[MemoryKey, StoredMemory] = {}
        self._game_knowledge: dict[tuple[str, str], StoredGameKnowledge] = {}
        self._game_slang: dict[tuple[str, str], StoredGameSlang] = {}
        self._toxic_phrases: dict[str, StoredToxicPhrase] = {}
        self._sessions: dict[tuple[int, str], ManagedConversationSession] = {}
        self._events: dict[tuple[int, str], list[ConversationEvent]] = {}
        self._slot_aliases: dict[tuple[int, str], dict[str, float]] = {}
        self._lock = RLock()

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

    def get_active_by_keys(
        self, *, keys: tuple[MemoryKey, ...], at: datetime
    ) -> list[StoredMemory]:
        return [
            memory
            for key in keys
            for memory in [self._memories.get(key)]
            if memory is not None and not memory.is_expired(at)
        ]

    def get_slot_aliases(
        self, *, user_id: int, query_hash: str
    ) -> tuple[str, ...]:
        aliases = self._slot_aliases.get((user_id, query_hash), {})
        return tuple(
            slot
            for slot, _ in sorted(
                aliases.items(), key=lambda item: (-item[1], item[0])
            )
        )

    def upsert_slot_alias(
        self,
        *,
        user_id: int,
        query_hash: str,
        slot: str,
        confidence: float,
        now: datetime,
    ) -> None:
        del now
        if user_id <= 0 or not query_hash or not slot:
            raise ValueError("invalid slot alias")
        aliases = self._slot_aliases.setdefault((user_id, query_hash), {})
        aliases[slot] = max(confidence, aliases.get(slot, 0.0))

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

    def upsert_game_knowledge(
        self, knowledge: StoredGameKnowledge
    ) -> StoredGameKnowledge:
        self._game_knowledge[(knowledge.game_id, knowledge.knowledge_id)] = knowledge
        return knowledge

    def list_game_knowledge(self, *, game_id: str) -> list[StoredGameKnowledge]:
        if not game_id.strip():
            raise ValueError("game_id cannot be empty")
        return [
            knowledge
            for (stored_game_id, _), knowledge in self._game_knowledge.items()
            if stored_game_id == game_id
        ]

    def search_game_knowledge_keys(
        self, *, game_id: str, keys: tuple[str, ...], limit: int
    ) -> list[IndexedGameKnowledgeMatch]:
        requested = set(keys)
        matches = []
        for knowledge in self.list_game_knowledge(game_id=game_id):
            indexed = [item for item in knowledge_index_keys(knowledge) if item.value in requested]
            if indexed:
                best = max(indexed, key=lambda item: item.priority)
                matches.append(
                    IndexedGameKnowledgeMatch(
                        knowledge=knowledge,
                        priority=best.priority,
                        matched_key_count=len(indexed),
                        match_type=best.source,
                    )
                )
        matches.sort(
            key=lambda item: (
                -item.priority,
                -item.matched_key_count,
                -item.knowledge.importance,
                -item.knowledge.confidence,
                item.knowledge.knowledge_id,
            )
        )
        return matches[:limit]

    def upsert_game_slang(self, slang: StoredGameSlang) -> StoredGameSlang:
        self._game_slang[(slang.game_id, slang.slang_id)] = slang
        return slang

    def list_game_slang(self, *, game_id: str) -> list[StoredGameSlang]:
        if not game_id.strip():
            raise ValueError("game_id cannot be empty")
        return [
            slang
            for (stored_game_id, _), slang in self._game_slang.items()
            if stored_game_id == game_id
        ]

    def search_game_slang_keys(
        self, *, game_id: str, keys: tuple[str, ...], limit: int
    ) -> list[IndexedGameSlangMatch]:
        requested = set(keys)
        matches = []
        for slang in self.list_game_slang(game_id=game_id):
            indexed = [item for item in slang_index_keys(slang) if item.value in requested]
            if indexed:
                best = max(indexed, key=lambda item: item.priority)
                matches.append(
                    IndexedGameSlangMatch(
                        slang=slang,
                        priority=best.priority,
                        matched_key_count=len(indexed),
                        match_type=best.source,
                    )
                )
        matches.sort(
            key=lambda item: (
                -item.priority,
                -item.matched_key_count,
                -item.slang.importance,
                -item.slang.confidence,
                item.slang.slang_id,
            )
        )
        return matches[:limit]

    def upsert_toxic_phrase(self, phrase: StoredToxicPhrase) -> StoredToxicPhrase:
        self._toxic_phrases[phrase.phrase_id] = phrase
        return phrase

    def list_toxic_phrases(self) -> list[StoredToxicPhrase]:
        return list(self._toxic_phrases.values())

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
        alias_keys = [key for key in self._slot_aliases if key[0] == user_id]
        for key in alias_keys:
            del self._slot_aliases[key]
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

    def create_session(
        self, session: ConversationSession, *, created_at: datetime
    ) -> ManagedConversationSession:
        key = (session.owner_user_id, session.session_id)
        with self._lock:
            existing = self._sessions.get(key)
            if existing is not None:
                if existing.session != session:
                    raise ValueError("session_id already exists with different metadata")
                return existing
            managed = ManagedConversationSession(
                session=session,
                status=SessionStatus.ACTIVE,
                created_at=created_at,
            )
            self._sessions[key] = managed
            self._events[key] = []
            return managed

    def get_session(
        self, *, user_id: int, session_id: str
    ) -> ManagedConversationSession | None:
        return self._sessions.get((user_id, session_id))

    def append_session_event(
        self, event: ConversationEvent, *, max_events: int = 500
    ) -> ConversationEvent:
        key = (event.user_id, event.session_id)
        with self._lock:
            managed = self._sessions.get(key)
            if managed is None:
                raise KeyError("session not found")
            if managed.status != SessionStatus.ACTIVE:
                raise ValueError("session is already finalized")
            events = self._events[key]
            existing = next((item for item in events if item.event_id == event.event_id), None)
            if existing is not None:
                if existing != event:
                    raise ValueError("event_id already exists with different content")
                return existing
            if len(events) >= max_events:
                raise ValueError(f"session cannot contain more than {max_events} events")
            managed.session.validate_events(tuple(events + [event]))
            events.append(event)
            return event

    def list_session_events(
        self, *, user_id: int, session_id: str
    ) -> list[ConversationEvent]:
        key = (user_id, session_id)
        if key not in self._sessions:
            raise KeyError("session not found")
        return list(self._events[key])

    def finalize_managed_session(
        self,
        *,
        user_id: int,
        session_id: str,
        finalized_at: datetime,
        extracted_count: int,
        selected_count: int,
        memory_ids: tuple[str, ...],
    ) -> ManagedConversationSession:
        key = (user_id, session_id)
        with self._lock:
            existing = self._sessions.get(key)
            if existing is None:
                raise KeyError("session not found")
            if existing.status == SessionStatus.FINALIZED:
                return existing
            managed = ManagedConversationSession(
                session=existing.session,
                status=SessionStatus.FINALIZED,
                created_at=existing.created_at,
                finalized_at=finalized_at,
                extracted_count=extracted_count,
                selected_count=selected_count,
                memory_ids=memory_ids,
            )
            self._sessions[key] = managed
            return managed

    def commit_session_finalization(
        self,
        *,
        user_id: int,
        session_id: str,
        expected_event_ids: tuple[str, ...],
        finalized_at: datetime,
        extracted_count: int,
        prepared_memories: tuple[PreparedMemory, ...],
    ) -> FinalizationCommit:
        key = (user_id, session_id)
        with self._lock:
            existing = self._sessions.get(key)
            if existing is None:
                raise KeyError("session not found")
            if existing.status == SessionStatus.FINALIZED:
                memories = tuple(
                    memory
                    for memory_id in existing.memory_ids
                    for memory in [
                        self.get_by_id(user_id=user_id, memory_id=memory_id)
                    ]
                    if memory is not None
                )
                return FinalizationCommit(existing, memories, True)
            actual_event_ids = tuple(item.event_id for item in self._events[key])
            if actual_event_ids != expected_event_ids:
                raise ValueError("session changed during finalization; retry")
            memories = tuple(
                self.upsert(
                    item.candidate,
                    now=finalized_at,
                    expires_at=item.expires_at,
                    embedding=item.embedding,
                    embedding_model=item.embedding_model,
                )
                for item in prepared_memories
            )
            managed = ManagedConversationSession(
                session=existing.session,
                status=SessionStatus.FINALIZED,
                created_at=existing.created_at,
                finalized_at=finalized_at,
                extracted_count=extracted_count,
                selected_count=len(memories),
                memory_ids=tuple(item.memory_id for item in memories),
            )
            self._sessions[key] = managed
            return FinalizationCommit(managed, memories, False)

    def delete_user_data(self, *, user_id: int) -> tuple[int, int]:
        with self._lock:
            memory_count = self.delete_user(user_id=user_id)
            session_keys = [key for key in self._sessions if key[0] == user_id]
            for key in session_keys:
                del self._sessions[key]
                self._events.pop(key, None)
            return memory_count, len(session_keys)
