from __future__ import annotations

import math
from datetime import datetime

from scoped_memory.models import (
    MemoryScope,
    StoredGameKnowledge,
    StoredGameSlang,
    StoredMemory,
    StoredToxicPhrase,
)


SCOPE_SPECIFICITY = {
    MemoryScope.USER_GLOBAL: 0.25,
    MemoryScope.USER_GAME: 0.50,
    MemoryScope.TEAMMATE_GLOBAL: 0.75,
    MemoryScope.TEAMMATE_GAME: 1.00,
}


def cosine_similarity(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    if not left or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return 0.0
    score = dot / (left_norm * right_norm)
    if not math.isfinite(score):
        return 0.0
    return max(-1.0, min(1.0, score))


def normalized_cosine(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    return (cosine_similarity(left, right) + 1.0) / 2.0


def recency_score(
    memory: StoredMemory | StoredGameKnowledge | StoredGameSlang | StoredToxicPhrase,
    *,
    at: datetime,
    half_life_days: float,
) -> float:
    if half_life_days <= 0:
        raise ValueError("half_life_days must be positive")
    age_seconds = max(0.0, (at - memory.updated_at).total_seconds())
    age_days = age_seconds / 86_400
    decay_lambda = math.log(2.0) / half_life_days
    return math.exp(-decay_lambda * age_days)
