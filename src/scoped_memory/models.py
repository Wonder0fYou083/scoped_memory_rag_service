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


        
        


        


