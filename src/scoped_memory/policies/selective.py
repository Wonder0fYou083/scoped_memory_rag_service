from dataclasses import dataclass
from typing import Sequence

from scoped_memory.models import MemoryCandidate

@dataclass(slots=True, frozen=True)
class SelectiveMemoryPolicy:
    min_confidence: float = 0.7
    min_importance: float = 0.5

    def __post_init__(self) -> None:
        if not 0 <= self.min_confidence <= 1:
            raise ValueError("min_confidence must be within [0, 1]")
        if not 0 <= self.min_importance <= 1:
            raise ValueError("min_importance must be within [0, 1]")

    def select(self,
               candidates: Sequence[MemoryCandidate]) -> list[MemoryCandidate]:
        return [candidate
                for candidate in candidates if
                candidate.confidence >= self.min_confidence and
                candidate.importance >= self.min_importance]