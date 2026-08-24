from datetime import datetime
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from scoped_memory.models import (
    ConversationEvent,
    ConversationSession,
    ManagedConversationSession,
    FinalizationCommit,
    MemoryCandidate,
    MemoryKey,
    PreparedMemory,
    StoredGameKnowledge,
    StoredGameSlang,
    StoredToxicPhrase,
    StoredMemory,
)


@dataclass(slots=True, frozen=True)
class SemanticMatch:
    memory: StoredMemory
    similarity: float


@dataclass(slots=True, frozen=True)
class SemanticSearchResult:
    matches: tuple[SemanticMatch, ...]
    eligible_count: int


@dataclass(slots=True, frozen=True)
class GameKnowledgeSemanticMatch:
    knowledge: StoredGameKnowledge
    similarity: float


@dataclass(slots=True, frozen=True)
class GameKnowledgeSemanticSearchResult:
    matches: tuple[GameKnowledgeSemanticMatch, ...]
    eligible_count: int


@dataclass(slots=True, frozen=True)
class GameSlangSemanticMatch:
    slang: StoredGameSlang
    similarity: float


@dataclass(slots=True, frozen=True)
class GameSlangSemanticSearchResult:
    matches: tuple[GameSlangSemanticMatch, ...]
    eligible_count: int


@dataclass(slots=True, frozen=True)
class ToxicPhraseSemanticMatch:
    phrase: StoredToxicPhrase
    similarity: float


@dataclass(slots=True, frozen=True)
class ToxicPhraseSemanticSearchResult:
    matches: tuple[ToxicPhraseSemanticMatch, ...]
    eligible_count: int


@dataclass(slots=True, frozen=True)
class IndexedGameKnowledgeMatch:
    knowledge: StoredGameKnowledge
    priority: int
    matched_key_count: int
    match_type: str


@dataclass(slots=True, frozen=True)
class IndexedGameSlangMatch:
    slang: StoredGameSlang
    priority: int
    matched_key_count: int
    match_type: str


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

    def commit_session_finalization(
        self,
        *,
        user_id: int,
        session_id: str,
        expected_event_ids: tuple[str, ...],
        finalized_at: datetime,
        extracted_count: int,
        prepared_memories: tuple[PreparedMemory, ...],
    ) -> FinalizationCommit: ...

    def delete_user_data(self, *, user_id: int) -> tuple[int, int]: ...


@runtime_checkable
class KeyedRetrievalRepository(Protocol):
    def get_active_by_keys(
        self, *, keys: tuple[MemoryKey, ...], at: datetime
    ) -> list[StoredMemory]: ...

    def get_slot_aliases(
        self, *, user_id: int, query_hash: str
    ) -> tuple[str, ...]: ...

    def upsert_slot_alias(
        self,
        *,
        user_id: int,
        query_hash: str,
        slot: str,
        confidence: float,
        now: datetime,
    ) -> None: ...

    def search_game_knowledge_keys(
        self, *, game_id: str, keys: tuple[str, ...], limit: int
    ) -> list[IndexedGameKnowledgeMatch]: ...

    def search_game_slang_keys(
        self, *, game_id: str, keys: tuple[str, ...], limit: int
    ) -> list[IndexedGameSlangMatch]: ...


@runtime_checkable
class VectorSearchRepository(Protocol):
    def semantic_search(
        self,
        *,
        user_id: int,
        at: datetime,
        game_id: str | None,
        teammate_ids: tuple[int, ...],
        query_embedding: tuple[float, ...],
        embedding_model: str,
        limit: int,
    ) -> SemanticSearchResult: ...


@runtime_checkable
class GameKnowledgeRepository(Protocol):
    def list_game_knowledge(self, *, game_id: str) -> list[StoredGameKnowledge]: ...


@runtime_checkable
class VectorGameKnowledgeRepository(Protocol):
    def semantic_search_game_knowledge(
        self,
        *,
        game_id: str,
        query_embedding: tuple[float, ...],
        embedding_model: str,
        limit: int,
    ) -> GameKnowledgeSemanticSearchResult: ...


@runtime_checkable
class GameSlangRepository(Protocol):
    def list_game_slang(self, *, game_id: str) -> list[StoredGameSlang]: ...


@runtime_checkable
class VectorGameSlangRepository(Protocol):
    def semantic_search_game_slang(
        self,
        *,
        game_id: str,
        query_embedding: tuple[float, ...],
        embedding_model: str,
        limit: int,
    ) -> GameSlangSemanticSearchResult: ...


@runtime_checkable
class ToxicPhraseRepository(Protocol):
    def list_toxic_phrases(self) -> list[StoredToxicPhrase]: ...


@runtime_checkable
class VectorToxicPhraseRepository(Protocol):
    def semantic_search_toxic_phrases(
        self,
        *,
        query_embedding: tuple[float, ...],
        embedding_model: str,
        limit: int,
    ) -> ToxicPhraseSemanticSearchResult: ...
