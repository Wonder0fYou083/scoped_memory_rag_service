from collections.abc import Sequence
from datetime import datetime

from scoped_memory.models import (
    MemoryScope,
    StoredMemory,
)
from scoped_memory.retrieval.models import RetrievalQuery

class ScopeFilter:
    def apply(
        self,
        memories: Sequence[StoredMemory],
        *,
        query: RetrievalQuery,
        at: datetime,
    ) -> list[StoredMemory]:
        teammate_ids = set(query.teammate_ids)

        return [
            memory
            for memory in memories
            if self._is_eligible(
                memory=memory,
                query=query,
                teammate_ids=teammate_ids,
                at=at,
            )
        ]

    @staticmethod
    def _is_eligible(
        *,
        memory: StoredMemory,
        query: RetrievalQuery,
        teammate_ids: set[int],
        at: datetime,
    ) -> bool:
        key = memory.key

        if key.user_id != query.user_id:
            return False

        if memory.is_expired(at):
            return False

        if key.scope == MemoryScope.USER_GLOBAL:
            return True

        if key.scope == MemoryScope.USER_GAME:
            return (
                query.game_id is not None
                and key.game_id == query.game_id
            )

        if key.scope == MemoryScope.TEAMMATE_GLOBAL:
            return (
                key.teammate_id is not None
                and key.teammate_id in teammate_ids
            )

        if key.scope == MemoryScope.TEAMMATE_GAME:
            return (
                query.game_id is not None
                and key.game_id == query.game_id
                and key.teammate_id is not None
                and key.teammate_id in teammate_ids
            )

        return False