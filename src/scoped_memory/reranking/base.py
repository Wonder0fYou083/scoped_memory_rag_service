from collections.abc import Sequence
from typing import Protocol


class Reranker(Protocol):
    @property
    def model_name(self) -> str: ...

    async def score(self, query: str, documents: Sequence[str]) -> list[float]: ...
