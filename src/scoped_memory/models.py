from enum import Enum
from datetime import datetime
from dataclasses import dataclass

class SpeakerType(str, Enum):
    USER = "user"
    TEAMMATE = "teammate"
    AGENT = "agent"
    SYSTEM = "system"

class MemoryScope(str, Enum):
    USER_GLOBAL = "user_global"
    USER_GAME = "user_game"
    TEAMMATE_GLOBAL = "teammate_global"
    TEAMMATE_GAME = "teammate_game"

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

    def __post_init__(self) -> None:
        if not self.event_id.strip():
            raise ValueError("event id cannot be empty")
        if not self.session_id.strip():
            raise ValueError("session id cannot be empty")
        if not self.content.strip():
            raise ValueError("content cannot be empty")

@dataclass(slots=True, frozen=True)
class MemoryKey:
    user_id: int
    scope: MemoryScope
    slot: str
    game_id: str | None = None
    teammate_id: str | None = None

    def __post_init__(self) -> None:
        if not self.user_id > 0:
            raise ValueError("user id cannot be less than 1")
        
        if not self.slot.strip():
            raise ValueError("slot cannot be empty")
        
        game_scopes = {
            MemoryScope.USER_GAME,
            MemoryScope.TEAMMATE_GAME,
        }

        teammate_scopes = {
            MemoryScope.TEAMMATE_GLOBAL,
            MemoryScope.TEAMMATE_GAME,
        }

        if self.scope in game_scopes and self.game_id is None:
            raise ValueError("game scope requires game_id")

        if self.scope in teammate_scopes and self.teammate_id is None:
            raise ValueError("teammate scope requires teammate_id")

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
        if not 0 <= self.confidence <= 1:
            raise ValueError("confidence must be within [0, 1].")
        
        if not 0 <= self.importance <= 1:
            raise ValueError("importance must be within [0, 1].")
        
        if not self.slot.strip():
            raise ValueError("slot cannot be empty")

        if not self.value.strip():
            raise ValueError("value cannot be empty")

        if not self.content.strip():
            raise ValueError("content cannot be empty")

        game_scopes = {
            MemoryScope.USER_GAME,
            MemoryScope.TEAMMATE_GAME,
        }

        teammate_scopes = {
            MemoryScope.TEAMMATE_GLOBAL,
            MemoryScope.TEAMMATE_GAME,
        }

        if self.scope in game_scopes and self.game_id is None:
            raise ValueError("game scope requires game_id")

        if self.scope in teammate_scopes and self.teammate_id is None:
            raise ValueError("teammate scope requires teammate_id")

    def to_key(self) -> MemoryKey:
        return MemoryKey(self.user_id, self.scope, 
                         self.slot, self.game_id, 
                         self.teammate_id)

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
        if self.updated_at < self.created_at:
            raise ValueError("updated_at cannot be before created_at")
        if self.expires_at and self.expires_at < self.created_at:
            raise ValueError("expires_at cannot be before created_at")

    def is_expired(self, at: datetime) -> bool:
        if not self.expires_at:
            return False
        return self.expires_at <= at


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

        if (
            self.display_name is not None
            and not self.display_name.strip()
        ):
            raise ValueError(
                "display_name cannot be empty"
            )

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
            raise ValueError(
                "owner_user_id must be positive"
            )

        if self.game_id is not None and not self.game_id.strip():
            raise ValueError("game_id cannot be empty")

        speaker_refs = [
            participant.speaker_ref
            for participant in self.participants
        ]

        if len(speaker_refs) != len(set(speaker_refs)):
            raise ValueError(
                "participant speaker_ref must be unique"
            )

        if any(
            participant.user_id == self.owner_user_id
            for participant in self.participants
        ):
            raise ValueError(
                "owner cannot also be a teammate participant"
            )

    def participant_by_ref(
        self,
        speaker_ref: str,
    ) -> SessionParticipant | None:
        return next(
            (
                participant
                for participant in self.participants
                if participant.speaker_ref == speaker_ref
            ),
            None,
        )

    @property
    def teammate_ids(self) -> tuple[int, ...]:
        return tuple(
            participant.user_id
            for participant in self.participants
        )


        
        


        


