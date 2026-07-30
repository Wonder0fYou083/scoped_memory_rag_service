from __future__ import annotations

from collections.abc import Sequence
import asyncio
from dataclasses import dataclass
from datetime import datetime

from scoped_memory.embeddings.base import EmbeddingProvider
from scoped_memory.extraction.base import MemoryExtractor
from scoped_memory.models import (
    ConversationEvent,
    ConversationSession,
    MemoryCandidate,
    PreparedMemory,
    SessionParticipant,
    StoredMemory,
)
from scoped_memory.policies.base import MemoryPolicy
from scoped_memory.policies.canonicalization import RuleBasedCanonicalizer
from scoped_memory.storage.base import MemoryRepository


@dataclass(slots=True, frozen=True)
class FinalizeSessionResult:
    extracted_count: int
    selected_count: int
    stored_memories: tuple[StoredMemory, ...]


@dataclass(slots=True, frozen=True)
class PreparedSessionResult:
    extracted_count: int
    selected_count: int
    prepared_memories: tuple[PreparedMemory, ...]


def _legacy_session(events: Sequence[ConversationEvent]) -> ConversationSession:
    if not events:
        raise ValueError("a session or at least one event is required")
    first = events[0]
    game_ids = {item.game_id for item in events if item.game_id is not None}
    teammate_ids = {
        item.teammate_id for item in events if item.teammate_id is not None
    }
    if len(game_ids) > 1:
        raise ValueError("legacy events contain conflicting game IDs")
    return ConversationSession(
        session_id=first.session_id,
        owner_user_id=first.user_id,
        started_at=min(item.created_at for item in events),
        game_id=next(iter(game_ids), None),
        participants=tuple(
            SessionParticipant(speaker_ref=f"teammate-{item}", user_id=item)
            for item in sorted(teammate_ids)
        ),
    )


class SessionMemoryService:
    def __init__(
        self,
        *,
        extractor: MemoryExtractor,
        policy: MemoryPolicy,
        repository: MemoryRepository,
        canonicalizer: RuleBasedCanonicalizer | None = None,
        embedder: EmbeddingProvider | None = None,
    ) -> None:
        self._extractor = extractor
        self._policy = policy
        self._repository = repository
        self._canonicalizer = canonicalizer or RuleBasedCanonicalizer()
        self._embedder = embedder

    async def finalize_session(
        self,
        session: ConversationSession | Sequence[ConversationEvent],
        events: Sequence[ConversationEvent] | None = None,
        *,
        now: datetime,
        expires_at: datetime | None = None,
    ) -> FinalizeSessionResult:
        prepared = await self.prepare_session(
            session,
            events,
            now=now,
            expires_at=expires_at,
        )
        stored = []
        for item in prepared.prepared_memories:
            memory = await asyncio.to_thread(
                self._repository.upsert,
                item.candidate,
                now=now,
                expires_at=item.expires_at,
                embedding=item.embedding,
                embedding_model=item.embedding_model,
            )
            stored.append(memory)
        return FinalizeSessionResult(
            extracted_count=prepared.extracted_count,
            selected_count=prepared.selected_count,
            stored_memories=tuple(stored),
        )

    async def prepare_session(
        self,
        session: ConversationSession | Sequence[ConversationEvent],
        events: Sequence[ConversationEvent] | None = None,
        *,
        now: datetime,
        expires_at: datetime | None = None,
    ) -> PreparedSessionResult:
        """Run model work without persistence so callers can commit atomically."""

        legacy_call = not isinstance(session, ConversationSession)
        if legacy_call:
            event_list = tuple(session)
            trusted_session = _legacy_session(event_list)
        else:
            trusted_session = session
            event_list = tuple(events or ())
        if expires_at is not None and expires_at < now:
            raise ValueError("expires_at cannot be before now")
        trusted_session.validate_events(event_list)

        if not event_list:
            # Empty voice/websocket sessions are valid lifecycle objects. Avoid a
            # provider call and commit an empty, finalized snapshot atomically.
            candidates = []
        elif legacy_call:
            # Compatibility with the original one-argument extractor protocol.
            candidates = await self._extractor.extract(event_list)  # type: ignore[call-arg]
        else:
            candidates = await self._extractor.extract(trusted_session, event_list)
        selected = [
            candidate
            for candidate in self._policy.select(candidates)
            if self._has_trusted_context(candidate, trusted_session)
        ]
        canonicalized = [
            self._canonicalizer.canonicalize(candidate) for candidate in selected
        ]
        canonicalized = self._deduplicate(canonicalized)

        embeddings: list[tuple[float, ...]]
        if self._embedder is None or not canonicalized:
            embeddings = [()] * len(canonicalized)
            embedding_model = None
        else:
            embeddings = await self._embedder.embed(
                [self._embedding_text(candidate) for candidate in canonicalized]
            )
            if len(embeddings) != len(canonicalized):
                raise RuntimeError("embedder returned the wrong number of vectors")
            embedding_model = self._embedder.model_name

        prepared = tuple(
            PreparedMemory(
                candidate=candidate,
                expires_at=expires_at,
                embedding=embedding,
                embedding_model=embedding_model,
            )
            for candidate, embedding in zip(canonicalized, embeddings, strict=True)
        )
        return PreparedSessionResult(
            extracted_count=len(candidates),
            selected_count=len(canonicalized),
            prepared_memories=prepared,
        )

    @staticmethod
    def _deduplicate(candidates: list[MemoryCandidate]) -> list[MemoryCandidate]:
        by_key: dict[object, MemoryCandidate] = {}
        for candidate in candidates:
            existing = by_key.get(candidate.to_key())
            if existing is None or (
                candidate.confidence + candidate.importance
                > existing.confidence + existing.importance
            ):
                by_key[candidate.to_key()] = candidate
        return list(by_key.values())

    @staticmethod
    def _embedding_text(candidate: MemoryCandidate) -> str:
        return f"{candidate.slot}: {candidate.value}. {candidate.content}"

    @staticmethod
    def _has_trusted_context(
        candidate: MemoryCandidate, session: ConversationSession
    ) -> bool:
        if candidate.user_id != session.owner_user_id:
            return False
        if candidate.game_id is not None and candidate.game_id != session.game_id:
            return False
        if (
            candidate.teammate_id is not None
            and candidate.teammate_id not in session.teammate_ids
        ):
            return False
        return True
