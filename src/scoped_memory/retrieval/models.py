from __future__ import annotations

import math
from dataclasses import dataclass

from scoped_memory.models import (
    StoredGameKnowledge,
    StoredGameSlang,
    StoredMemory,
    StoredToxicPhrase,
)


@dataclass(slots=True, frozen=True)
class RetrievalParticipant:
    teammate_id: int
    speaker_ref: str
    display_name: str | None = None

    def __post_init__(self) -> None:
        if self.teammate_id <= 0:
            raise ValueError("teammate_id must be positive")
        if not self.speaker_ref.strip():
            raise ValueError("speaker_ref cannot be empty")
        if self.display_name is not None and not self.display_name.strip():
            raise ValueError("display_name cannot be empty")


@dataclass(slots=True, frozen=True)
class RetrievalQuery:
    user_id: int
    text: str
    game_id: str | None = None
    teammate_ids: tuple[int, ...] = ()
    top_k: int = 5
    semantic_top_n: int = 20
    min_score: float = 0.35
    participants: tuple[RetrievalParticipant, ...] = ()

    def __post_init__(self) -> None:
        if self.user_id <= 0:
            raise ValueError("user_id must be positive")
        if not self.text.strip():
            raise ValueError("query text cannot be empty")
        if self.game_id is not None and not self.game_id.strip():
            raise ValueError("game_id cannot be empty")
        if self.top_k <= 0:
            raise ValueError("top_k must be positive")
        if not self.top_k <= self.semantic_top_n <= 500:
            raise ValueError("semantic_top_n must be between top_k and 500")
        if not math.isfinite(self.min_score) or not 0 <= self.min_score <= 1:
            raise ValueError("min_score must be within [0, 1]")
        if any(item <= 0 for item in self.teammate_ids):
            raise ValueError("teammate IDs must be positive")
        if len(self.teammate_ids) != len(set(self.teammate_ids)):
            raise ValueError("teammate IDs must be unique")
        participant_ids = tuple(item.teammate_id for item in self.participants)
        if len(participant_ids) != len(set(participant_ids)):
            raise ValueError("retrieval participant IDs must be unique")
        if any(item not in self.teammate_ids for item in participant_ids):
            raise ValueError("retrieval participants must be included in teammate_ids")


@dataclass(slots=True, frozen=True)
class RetrievalWeights:
    semantic: float = 0.65
    scope: float = 0.05
    importance: float = 0.15
    confidence: float = 0.10
    recency: float = 0.05

    def __post_init__(self) -> None:
        values = (
            self.semantic,
            self.scope,
            self.importance,
            self.confidence,
            self.recency,
        )
        if any(not math.isfinite(value) or value < 0 for value in values):
            raise ValueError("retrieval weights cannot be negative")
        if abs(sum(values) - 1.0) > 1e-9:
            raise ValueError("retrieval weights must sum to 1")


@dataclass(slots=True, frozen=True)
class RetrievalHit:
    memory: StoredMemory
    embedding_similarity: float | None
    rerank_score: float | None
    scope_score: float
    recency_score: float
    combined_score: float
    match_type: str = "semantic"


@dataclass(slots=True, frozen=True)
class GameKnowledgeHit:
    knowledge: StoredGameKnowledge
    embedding_similarity: float | None
    rerank_score: float | None
    scope_score: float
    recency_score: float
    combined_score: float
    match_type: str = "semantic"


@dataclass(slots=True, frozen=True)
class GameSlangHit:
    slang: StoredGameSlang
    embedding_similarity: float | None
    rerank_score: float | None
    scope_score: float
    recency_score: float
    combined_score: float
    match_type: str = "semantic"


@dataclass(slots=True, frozen=True)
class ToxicPhraseHit:
    phrase: StoredToxicPhrase


@dataclass(slots=True, frozen=True)
class RetrievalResult:
    hits: tuple[RetrievalHit, ...]
    game_knowledge_hit: GameKnowledgeHit | None
    game_slang_hit: GameSlangHit | None
    toxic_phrase_hits: tuple[ToxicPhraseHit, ...]
    context: str
    eligible_count: int
    semantic_candidate_count: int
    game_knowledge_eligible_count: int
    game_knowledge_semantic_candidate_count: int
    game_slang_eligible_count: int
    game_slang_semantic_candidate_count: int
    toxic_phrase_eligible_count: int
    toxic_phrase_semantic_candidate_count: int
    anger_score: float
    explicit_toxic_request: bool
    latency_ms: float
    reranker_model: str
    reranker_succeeded: bool
    retrieval_mode: str = "vector"
    route_source: str = "vector"
    router_confidence: float = 1.0
    indexed_candidate_count: int = 0
    stage_latency_ms: tuple[tuple[str, float], ...] = ()

    @property
    def toxic_phrase_hit(self) -> ToxicPhraseHit | None:
        """Backward-compatible access to the first recalled toxic phrase."""
        return self.toxic_phrase_hits[0] if self.toxic_phrase_hits else None
