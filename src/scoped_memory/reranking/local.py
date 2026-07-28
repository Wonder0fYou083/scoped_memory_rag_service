from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence


_TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(unicodedata.normalize("NFKC", text).casefold()))


class LocalLexicalReranker:
    """Deterministic offline fallback; production uses QwenReranker."""

    @property
    def model_name(self) -> str:
        return "local-lexical"

    async def score(self, query: str, documents: Sequence[str]) -> list[float]:
        query_tokens = _tokens(query)
        if not query_tokens:
            return [0.0] * len(documents)
        return [
            len(query_tokens & _tokens(document)) / len(query_tokens)
            for document in documents
        ]
