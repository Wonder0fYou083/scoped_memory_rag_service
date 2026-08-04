from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
import math


class SpeakerType(str, Enum):
    USER = "user"
    TEAMMATE = "teammate"
    AGENT = "agent"
    SYSTEM = "system"


class SessionStatus(str, Enum):
    ACTIVE = "active"
    FINALIZED = "finalized"


class MemoryScope(str, Enum):
    USER_GLOBAL = "user_global"
    USER_GAME = "user_game"
    TEAMMATE_GLOBAL = "teammate_global"
    TEAMMATE_GAME = "teammate_game"


GAME_SCOPES = frozenset(
    {MemoryScope.USER_GAME, MemoryScope.TEAMMATE_GAME}
)
TEAMMATE_SCOPES = frozenset(
    {MemoryScope.TEAMMATE_GLOBAL, MemoryScope.TEAMMATE_GAME}
)


def _require_aware(value: datetime, field_name: str) -> None:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware")


def _validate_scope_context(
    *,
    scope: MemoryScope,
    game_id: str | None,
    teammate_id: int | None,
) -> None:
    if scope in GAME_SCOPES and game_id is None:
        raise ValueError("game scope requires game_id")
    if scope not in GAME_SCOPES and game_id is not None:
        raise ValueError("non-game scope cannot include game_id")
    if scope in TEAMMATE_SCOPES and teammate_id is None:
        raise ValueError("teammate scope requires teammate_id")
    if scope not in TEAMMATE_SCOPES and teammate_id is not None:
        raise ValueError("non-teammate scope cannot include teammate_id")
    if game_id is not None and not game_id.strip():
        raise ValueError("game_id cannot be empty")
    if teammate_id is not None and teammate_id <= 0:
        raise ValueError("teammate_id must be positive")


@dataclass(slots=True, frozen=True)
class ConversationEvent:
    event_id: str
    session_id: str
    user_id: int
    speaker: SpeakerType
    content: str
    created_at: datetime
    game_id: str | None = None
    teammate_id: int | None = None
    speaker_ref: str | None = None

    def __post_init__(self) -> None:
        if not self.event_id.strip():
            raise ValueError("event id cannot be empty")
        if not self.session_id.strip():
            raise ValueError("session id cannot be empty")
        if self.user_id <= 0:
            raise ValueError("user_id must be positive")
        if not self.content.strip():
            raise ValueError("content cannot be empty")
        if self.game_id is not None and not self.game_id.strip():
            raise ValueError("game_id cannot be empty")
        if self.teammate_id is not None and self.teammate_id <= 0:
            raise ValueError("teammate_id must be positive")
        if self.speaker_ref is not None and not self.speaker_ref.strip():
            raise ValueError("speaker_ref cannot be empty")
        _require_aware(self.created_at, "created_at")


@dataclass(slots=True, frozen=True)
class MemoryKey:
    user_id: int
    scope: MemoryScope
    slot: str
    game_id: str | None = None
    teammate_id: int | None = None

    def __post_init__(self) -> None:
        if self.user_id <= 0:
            raise ValueError("user id cannot be less than 1")
        if not self.slot.strip():
            raise ValueError("slot cannot be empty")
        _validate_scope_context(
            scope=self.scope,
            game_id=self.game_id,
            teammate_id=self.teammate_id,
        )


@dataclass(slots=True, frozen=True)
class MemoryCandidate:
    user_id: int
    scope: MemoryScope
    slot: str
    value: str
    content: str
    confidence: float
    importance: float
    game_id: str | None = None
    teammate_id: int | None = None
    source_event_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.user_id <= 0:
            raise ValueError("user_id must be positive")
        if not 0 <= self.confidence <= 1:
            raise ValueError("confidence must be within [0, 1]")
        if not 0 <= self.importance <= 1:
            raise ValueError("importance must be within [0, 1]")
        if not self.slot.strip():
            raise ValueError("slot cannot be empty")
        if not self.value.strip():
            raise ValueError("value cannot be empty")
        if not self.content.strip():
            raise ValueError("content cannot be empty")
        if any(not event_id.strip() for event_id in self.source_event_ids):
            raise ValueError("source event IDs cannot be empty")
        _validate_scope_context(
            scope=self.scope,
            game_id=self.game_id,
            teammate_id=self.teammate_id,
        )

    def to_key(self) -> MemoryKey:
        return MemoryKey(
            user_id=self.user_id,
            scope=self.scope,
            slot=self.slot,
            game_id=self.game_id,
            teammate_id=self.teammate_id,
        )


@dataclass(slots=True, frozen=True)
class PreparedMemory:
    """A validated memory plus persistence metadata prepared outside a transaction."""

    candidate: MemoryCandidate
    expires_at: datetime | None = None
    embedding: tuple[float, ...] = ()
    embedding_model: str | None = None

    def __post_init__(self) -> None:
        if self.expires_at is not None:
            _require_aware(self.expires_at, "expires_at")
        if self.embedding and self.embedding_model is None:
            raise ValueError("embedding requires embedding_model")
        if self.embedding_model is not None and not self.embedding_model.strip():
            raise ValueError("embedding_model cannot be empty")
        if any(not math.isfinite(value) for value in self.embedding):
            raise ValueError("embedding values must be finite")


@dataclass(slots=True, frozen=True)
class StoredMemory:
    memory_id: str
    key: MemoryKey
    value: str
    content: str
    confidence: float
    importance: float
    source_event_ids: tuple[str, ...]
    created_at: datetime
    updated_at: datetime
    expires_at: datetime | None = None
    embedding: tuple[float, ...] = ()
    embedding_model: str | None = None

    def __post_init__(self) -> None:
        if not self.memory_id.strip():
            raise ValueError("memory id cannot be empty")
        if not self.value.strip():
            raise ValueError("value cannot be empty")
        if not self.content.strip():
            raise ValueError("content cannot be empty")
        if not 0 <= self.confidence <= 1:
            raise ValueError("confidence must be within [0, 1]")
        if not 0 <= self.importance <= 1:
            raise ValueError("importance must be within [0, 1]")
        if any(not event_id.strip() for event_id in self.source_event_ids):
            raise ValueError("source event IDs cannot be empty")
        _require_aware(self.created_at, "created_at")
        _require_aware(self.updated_at, "updated_at")
        if self.expires_at is not None:
            _require_aware(self.expires_at, "expires_at")
        if self.updated_at < self.created_at:
            raise ValueError("updated_at cannot be before created_at")
        if self.expires_at and self.expires_at < self.created_at:
            raise ValueError("expires_at cannot be before created_at")
        if self.embedding_model is not None and not self.embedding_model.strip():
            raise ValueError("embedding_model cannot be empty")
        if self.embedding and self.embedding_model is None:
            raise ValueError("embedding requires embedding_model")
        if any(not math.isfinite(value) for value in self.embedding):
            raise ValueError("embedding values must be finite")

    def is_expired(self, at: datetime) -> bool:
        _require_aware(at, "at")
        return self.expires_at is not None and self.expires_at <= at


@dataclass(slots=True, frozen=True)
class StoredGameKnowledge:
    """Public game knowledge shared by every user."""

    game_id: str
    knowledge_id: str
    category: str
    subcategory: str
    title: str
    content: str
    source: str
    source_url: str
    confidence: float
    importance: float
    created_at: datetime
    updated_at: datetime
    author: str = ""
    publish_date: str = ""
    tags: tuple[str, ...] = ()
    classification_reason: str = ""
    embedding: tuple[float, ...] = ()
    embedding_model: str | None = None

    def __post_init__(self) -> None:
        required = {
            "game_id": self.game_id,
            "knowledge_id": self.knowledge_id,
            "category": self.category,
            "subcategory": self.subcategory,
            "title": self.title,
            "content": self.content,
            "source": self.source,
            "source_url": self.source_url,
        }
        for field_name, value in required.items():
            if not value.strip():
                raise ValueError(f"{field_name} cannot be empty")
        if not 0 <= self.confidence <= 1:
            raise ValueError("confidence must be within [0, 1]")
        if not 0 <= self.importance <= 1:
            raise ValueError("importance must be within [0, 1]")
        if any(not tag.strip() for tag in self.tags):
            raise ValueError("tags cannot contain empty values")
        _require_aware(self.created_at, "created_at")
        _require_aware(self.updated_at, "updated_at")
        if self.updated_at < self.created_at:
            raise ValueError("updated_at cannot be before created_at")
        if self.embedding_model is not None and not self.embedding_model.strip():
            raise ValueError("embedding_model cannot be empty")
        if self.embedding and self.embedding_model is None:
            raise ValueError("embedding requires embedding_model")
        if any(not math.isfinite(value) for value in self.embedding):
            raise ValueError("embedding values must be finite")


@dataclass(slots=True, frozen=True)
class StoredGameSlang:
    """Public game slang/meme entry shared by every user."""

    game_id: str
    slang_id: str
    term: str
    meaning: str
    category: str
    category_label: str
    confidence: float
    importance: float
    created_at: datetime
    updated_at: datetime
    chinese_name: str = ""
    map_name: str = ""
    source: str = "dataset"
    tags: tuple[str, ...] = ()
    embedding: tuple[float, ...] = ()
    embedding_model: str | None = None

    def __post_init__(self) -> None:
        required = {
            "game_id": self.game_id,
            "slang_id": self.slang_id,
            "term": self.term,
            "meaning": self.meaning,
            "category": self.category,
            "category_label": self.category_label,
            "source": self.source,
        }
        for field_name, value in required.items():
            if not value.strip():
                raise ValueError(f"{field_name} cannot be empty")
        if not 0 <= self.confidence <= 1:
            raise ValueError("confidence must be within [0, 1]")
        if not 0 <= self.importance <= 1:
            raise ValueError("importance must be within [0, 1]")
        if any(not tag.strip() for tag in self.tags):
            raise ValueError("tags cannot contain empty values")
        _require_aware(self.created_at, "created_at")
        _require_aware(self.updated_at, "updated_at")
        if self.updated_at < self.created_at:
            raise ValueError("updated_at cannot be before created_at")
        if self.embedding_model is not None and not self.embedding_model.strip():
            raise ValueError("embedding_model cannot be empty")
        if self.embedding and self.embedding_model is None:
            raise ValueError("embedding requires embedding_model")
        if any(not math.isfinite(value) for value in self.embedding):
            raise ValueError("embedding values must be finite")


@dataclass(slots=True, frozen=True)
class StoredToxicPhrase:
    """Conditionally retrieved coarse-language style example."""

    phrase_id: str
    phrase: str
    intensity: float
    source_url: str
    created_at: datetime
    updated_at: datetime
    tags: tuple[str, ...] = ()
    embedding: tuple[float, ...] = ()
    embedding_model: str | None = None

    def __post_init__(self) -> None:
        for field_name, value in {
            "phrase_id": self.phrase_id,
            "phrase": self.phrase,
            "source_url": self.source_url,
        }.items():
            if not value.strip():
                raise ValueError(f"{field_name} cannot be empty")
        if not 0 <= self.intensity <= 1:
            raise ValueError("intensity must be within [0, 1]")
        if any(not tag.strip() for tag in self.tags):
            raise ValueError("tags cannot contain empty values")
        _require_aware(self.created_at, "created_at")
        _require_aware(self.updated_at, "updated_at")
        if self.updated_at < self.created_at:
            raise ValueError("updated_at cannot be before created_at")
        if self.embedding_model is not None and not self.embedding_model.strip():
            raise ValueError("embedding_model cannot be empty")
        if self.embedding and self.embedding_model is None:
            raise ValueError("embedding requires embedding_model")
        if any(not math.isfinite(value) for value in self.embedding):
            raise ValueError("embedding values must be finite")


@dataclass(slots=True, frozen=True)
class SessionParticipant:
    speaker_ref: str
    user_id: int
    display_name: str | None = None

    def __post_init__(self) -> None:
        if not self.speaker_ref.strip():
            raise ValueError("speaker_ref cannot be empty")
        if self.user_id <= 0:
            raise ValueError("participant user_id must be positive")
        if self.display_name is not None and not self.display_name.strip():
            raise ValueError("display_name cannot be empty")


@dataclass(slots=True, frozen=True)
class ConversationSession:
    session_id: str
    owner_user_id: int
    started_at: datetime
    game_id: str | None = None
    participants: tuple[SessionParticipant, ...] = ()

    def __post_init__(self) -> None:
        if not self.session_id.strip():
            raise ValueError("session_id cannot be empty")
        if self.owner_user_id <= 0:
            raise ValueError("owner_user_id must be positive")
        if self.game_id is not None and not self.game_id.strip():
            raise ValueError("game_id cannot be empty")
        _require_aware(self.started_at, "started_at")

        speaker_refs = [item.speaker_ref for item in self.participants]
        participant_ids = [item.user_id for item in self.participants]
        if len(speaker_refs) != len(set(speaker_refs)):
            raise ValueError("participant speaker_ref must be unique")
        if len(participant_ids) != len(set(participant_ids)):
            raise ValueError("participant user_id must be unique")
        if self.owner_user_id in participant_ids:
            raise ValueError("owner cannot also be a teammate participant")

    def participant_by_ref(self, speaker_ref: str) -> SessionParticipant | None:
        return next(
            (item for item in self.participants if item.speaker_ref == speaker_ref),
            None,
        )

    @property
    def teammate_ids(self) -> tuple[int, ...]:
        return tuple(item.user_id for item in self.participants)

    def validate_events(self, events: tuple[ConversationEvent, ...]) -> None:
        event_ids: set[str] = set()
        participant_refs = {item.speaker_ref for item in self.participants}
        for event in events:
            if event.event_id in event_ids:
                raise ValueError(f"duplicate event_id: {event.event_id}")
            event_ids.add(event.event_id)
            if event.session_id != self.session_id:
                raise ValueError("all events must belong to the session")
            if event.user_id != self.owner_user_id:
                raise ValueError("event user_id must match session owner")
            if (
                event.speaker == SpeakerType.TEAMMATE
                and event.speaker_ref not in participant_refs
            ):
                raise ValueError(
                    "teammate event speaker_ref must identify a session participant"
                )


@dataclass(slots=True, frozen=True)
class ManagedConversationSession:
    """A server-owned conversation and its memory-finalization state."""

    session: ConversationSession
    status: SessionStatus
    created_at: datetime
    finalized_at: datetime | None = None
    extracted_count: int | None = None
    selected_count: int | None = None
    memory_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_aware(self.created_at, "created_at")
        if self.finalized_at is not None:
            _require_aware(self.finalized_at, "finalized_at")
        if self.status == SessionStatus.ACTIVE and self.finalized_at is not None:
            raise ValueError("active session cannot have finalized_at")
        if self.status == SessionStatus.FINALIZED and self.finalized_at is None:
            raise ValueError("finalized session requires finalized_at")


@dataclass(slots=True, frozen=True)
class FinalizationCommit:
    """Atomic persistence result for a managed session finalization."""

    session: ManagedConversationSession
    memories: tuple[StoredMemory, ...]
    already_finalized: bool
