from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections.abc import Sequence


_WORD_RE = re.compile(r"\w+", flags=re.UNICODE)


class HashingEmbeddingProvider:
    """Dependency-free deterministic embedding for tests and offline demos."""

    def __init__(self, dimensions: int = 256) -> None:
        if dimensions < 16:
            raise ValueError("dimensions must be at least 16")
        self._dimensions = dimensions

    @property
    def model_name(self) -> str:
        return f"local-hashing-{self._dimensions}"

    @property
    def dimensions(self) -> int:
        return self._dimensions

    async def embed(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> tuple[float, ...]:
        normalized = unicodedata.normalize("NFKC", text).casefold()
        words = _WORD_RE.findall(normalized)
        compact = "".join(character for character in normalized if not character.isspace())
        features = words + [compact[index : index + 3] for index in range(max(0, len(compact) - 2))]
        vector = [0.0] * self._dimensions
        for feature in features:
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "big") % self._dimensions
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(value * value for value in vector))
        if norm:
            vector = [value / norm for value in vector]
        return tuple(vector)
