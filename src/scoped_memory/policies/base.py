from collections.abc import Sequence
from typing import Protocol

from scoped_memory.models import MemoryCandidate


class MemoryPolicy(Protocol):
    def select(
        self, candidates: Sequence[MemoryCandidate]
    ) -> list[MemoryCandidate]: ...
