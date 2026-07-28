from __future__ import annotations

import os
from collections.abc import Sequence

from openai import AsyncOpenAI


class DashScopeEmbeddingProvider:
    def __init__(
        self,
        *,
        client: AsyncOpenAI,
        model: str = "text-embedding-v4",
        dimensions: int = 1024,
        batch_size: int = 10,
    ) -> None:
        if dimensions <= 0 or batch_size <= 0:
            raise ValueError("dimensions and batch_size must be positive")
        self._client = client
        self._model = model
        self._dimensions = dimensions
        self._batch_size = batch_size

    @property
    def model_name(self) -> str:
        return self._model

    @classmethod
    def from_env(cls) -> "DashScopeEmbeddingProvider":
        api_key = os.environ.get("DASHSCOPE_API_KEY")
        if not api_key:
            raise ValueError("DASHSCOPE_API_KEY is not configured")
        client = AsyncOpenAI(
            api_key=api_key,
            base_url=os.environ.get(
                "DASHSCOPE_BASE_URL",
                "https://dashscope.aliyuncs.com/compatible-mode/v1",
            ),
            timeout=float(os.environ.get("DASHSCOPE_TIMEOUT_SECONDS", "20")),
            max_retries=int(os.environ.get("DASHSCOPE_MAX_RETRIES", "2")),
        )
        return cls(
            client=client,
            model=os.environ.get("DASHSCOPE_EMBEDDING_MODEL", "text-embedding-v4"),
            dimensions=int(os.environ.get("DASHSCOPE_EMBEDDING_DIMENSIONS", "1024")),
        )

    async def embed(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        if not texts:
            return []
        if any(not text.strip() for text in texts):
            raise ValueError("embedding input cannot be empty")
        output: list[tuple[float, ...]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = list(texts[start : start + self._batch_size])
            response = await self._client.embeddings.create(
                model=self._model,
                input=batch,
                dimensions=self._dimensions,
            )
            ordered = sorted(response.data, key=lambda item: item.index)
            if len(ordered) != len(batch):
                raise RuntimeError("embedding provider returned an incomplete batch")
            output.extend(tuple(item.embedding) for item in ordered)
        return output
