from __future__ import annotations

import os
import math
from collections.abc import Mapping, Sequence
from typing import Any

from openai import AsyncOpenAI


class QwenReranker:
    """Alibaba Model Studio adapter for the supported Qwen rerank model."""

    def __init__(
        self,
        *,
        client: AsyncOpenAI,
        model: str = "qwen3-rerank",
        max_documents: int = 500,
        max_document_characters: int = 16_000,
    ) -> None:
        if max_documents <= 0 or max_documents > 500:
            raise ValueError("max_documents must be within [1, 500]")
        self._client = client
        self._model = model
        self._max_documents = max_documents
        self._max_document_characters = max_document_characters

    @property
    def model_name(self) -> str:
        return self._model

    @classmethod
    def from_env(cls) -> "QwenReranker":
        api_key = os.environ.get("DASHSCOPE_API_KEY")
        if not api_key:
            raise ValueError("DASHSCOPE_API_KEY is not configured")
        return cls(
            client=AsyncOpenAI(
                api_key=api_key,
                base_url=os.environ.get(
                    "DASHSCOPE_RERANK_BASE_URL",
                    "https://dashscope.aliyuncs.com/compatible-api/v1",
                ),
                timeout=float(os.environ.get("DASHSCOPE_TIMEOUT_SECONDS", "20")),
                max_retries=int(os.environ.get("DASHSCOPE_MAX_RETRIES", "2")),
            ),
            model=os.environ.get("DASHSCOPE_RERANK_MODEL", "qwen3-rerank"),
        )

    async def score(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []
        if len(documents) > self._max_documents:
            raise ValueError("too many documents for Qwen reranking")
        response = await self._client.post(
            "/reranks",
            body={
                "model": self._model,
                "query": query,
                "documents": [
                    item[: self._max_document_characters] for item in documents
                ],
                "top_n": len(documents),
            },
            cast_to=object,
        )
        payload: Any = response
        if hasattr(response, "model_dump"):
            payload = response.model_dump()
        if not isinstance(payload, Mapping):
            raise RuntimeError("Qwen reranker returned an invalid response")
        results = payload.get("results")
        if not isinstance(results, list):
            raise RuntimeError("Qwen reranker response has no results")
        scores = [0.0] * len(documents)
        seen: set[int] = set()
        for item in results:
            if not isinstance(item, Mapping):
                raise RuntimeError("Qwen reranker result is invalid")
            index = item.get("index")
            relevance = item.get("relevance_score")
            if not isinstance(index, int) or not 0 <= index < len(documents):
                raise RuntimeError("Qwen reranker returned an invalid index")
            if (
                isinstance(relevance, bool)
                or not isinstance(relevance, (int, float))
                or not math.isfinite(float(relevance))
            ):
                raise RuntimeError("Qwen reranker returned an invalid score")
            scores[index] = max(0.0, min(1.0, float(relevance)))
            seen.add(index)
        if len(seen) != len(documents):
            raise RuntimeError("Qwen reranker returned incomplete scores")
        return scores
