from __future__ import annotations

import logging
import asyncio
import secrets
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from time import perf_counter
from typing import Annotated, Any, Literal
from uuid import uuid4

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from openai import APIError
from pydantic import BaseModel, ConfigDict, Field

from scoped_memory.extraction.deepseek import MemoryExtractionError
from scoped_memory.factory import ServiceContainer, build_services
from scoped_memory.models import (
    ConversationEvent,
    ConversationSession,
    ManagedConversationSession,
    SessionParticipant,
    SessionStatus,
    SpeakerType,
    StoredMemory,
)
from scoped_memory.rate_limit import RateLimitExceeded
from scoped_memory.retrieval.models import (
    GameKnowledgeHit,
    GameSlangHit,
    RetrievalHit,
    RetrievalParticipant,
    RetrievalQuery,
    ToxicPhraseHit,
)
from scoped_memory.security import AuthContext, AuthenticationError


LOGGER = logging.getLogger("scoped_memory.api")
BearerHeader = Annotated[str | None, Header()]


class ParticipantPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    speaker_ref: str = Field(min_length=1, max_length=128)
    user_id: int = Field(gt=0)
    display_name: str | None = Field(default=None, min_length=1, max_length=256)


class SessionPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    session_id: str = Field(min_length=1, max_length=256)
    owner_user_id: int | None = Field(default=None, gt=0)
    started_at: datetime
    game_id: str | None = Field(default=None, min_length=1, max_length=256)
    participants: list[ParticipantPayload] = Field(default_factory=list, max_length=100)


class EventPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    event_id: str = Field(min_length=1, max_length=256)
    session_id: str = Field(min_length=1, max_length=256)
    user_id: int | None = Field(default=None, gt=0)
    speaker: SpeakerType
    content: str = Field(min_length=1, max_length=8_000)
    created_at: datetime
    speaker_ref: str | None = Field(default=None, min_length=1, max_length=128)


class FinalizeSessionPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session: SessionPayload
    events: list[EventPayload] = Field(min_length=1, max_length=500)
    expires_at: datetime | None = None


class CreateAgentSessionPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    session_id: str | None = Field(default=None, min_length=1, max_length=256)
    owner_user_id: int | None = Field(default=None, gt=0)
    started_at: datetime | None = None
    game_id: str | None = Field(default=None, min_length=1, max_length=256)
    participants: list[ParticipantPayload] = Field(default_factory=list, max_length=100)


class AppendAgentEventPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    event_id: str | None = Field(default=None, min_length=1, max_length=256)
    speaker: SpeakerType
    content: str = Field(min_length=1, max_length=8_000)
    created_at: datetime | None = None
    speaker_ref: str | None = Field(default=None, min_length=1, max_length=128)


class AgentTurnPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    event_id: str | None = Field(default=None, min_length=1, max_length=256)
    speaker: Literal["user", "teammate"] = "user"
    content: str = Field(min_length=1, max_length=8_000)
    created_at: datetime | None = None
    speaker_ref: str | None = Field(default=None, min_length=1, max_length=128)
    query_text: str | None = Field(default=None, min_length=1, max_length=8_000)
    top_k: int = Field(default=5, gt=0, le=100)
    semantic_top_n: int = Field(default=20, gt=0, le=500)
    min_score: float = Field(default=0.35, ge=0, le=1)


class FinalizeManagedSessionPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expires_at: datetime | None = None


class RetrievalPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    user_id: int | None = Field(default=None, gt=0)
    text: str = Field(min_length=1, max_length=8_000)
    game_id: str | None = Field(default=None, min_length=1, max_length=256)
    teammate_ids: list[int] = Field(default_factory=list, max_length=100)
    participants: list[ParticipantPayload] = Field(default_factory=list, max_length=100)
    top_k: int = Field(default=5, gt=0, le=100)
    semantic_top_n: int = Field(default=20, gt=0, le=500)
    min_score: float = Field(default=0.35, ge=0, le=1)


class TokenPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    user_id: int = Field(gt=0)
    ttl_seconds: int = Field(default=900, ge=60, le=86_400)
    scopes: list[Literal["memory:read", "memory:write", "memory:delete"]] = (
        Field(default_factory=lambda: ["memory:read", "memory:write"])
    )


class CorrectionPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    value: str | None = Field(default=None, min_length=1, max_length=2_000)
    content: str | None = Field(default=None, min_length=1, max_length=8_000)
    confidence: float | None = Field(default=None, ge=0, le=1)
    importance: float | None = Field(default=None, ge=0, le=1)
    expires_at: datetime | None = None
    clear_expiration: bool = False


class DeleteAllPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    confirmation: Literal["DELETE ALL MEMORIES"]
    user_id: int | None = Field(default=None, gt=0)


class DeleteUserDataPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    confirmation: Literal["DELETE ALL USER DATA"]
    user_id: int | None = Field(default=None, gt=0)


def _memory_payload(memory: StoredMemory) -> dict[str, Any]:
    return {
        "memory_id": memory.memory_id,
        "user_id": memory.key.user_id,
        "scope": memory.key.scope.value,
        "slot": memory.key.slot,
        "game_id": memory.key.game_id,
        "teammate_id": memory.key.teammate_id,
        "value": memory.value,
        "content": memory.content,
        "confidence": memory.confidence,
        "importance": memory.importance,
        "source_event_ids": list(memory.source_event_ids),
        "created_at": memory.created_at.isoformat(),
        "updated_at": memory.updated_at.isoformat(),
        "expires_at": memory.expires_at.isoformat() if memory.expires_at else None,
        "embedding_model": memory.embedding_model,
    }


def _hit_payload(hit: RetrievalHit) -> dict[str, Any]:
    return {
        "memory": _memory_payload(hit.memory),
        "scores": {
            "method": "semantic" if hit.embedding_similarity is not None else "keyed",
            "match_type": hit.match_type,
            "embedding_similarity": hit.embedding_similarity,
            "rerank": hit.rerank_score,
            "scope": hit.scope_score,
            "recency": hit.recency_score,
            "combined": hit.combined_score,
        },
    }


def _game_knowledge_hit_payload(hit: GameKnowledgeHit) -> dict[str, Any]:
    knowledge = hit.knowledge
    return {
        "knowledge": {
            "knowledge_id": knowledge.knowledge_id,
            "game_id": knowledge.game_id,
            "category": knowledge.category,
            "subcategory": knowledge.subcategory,
            "title": knowledge.title,
            "content": knowledge.content,
            "tags": list(knowledge.tags),
            "source": knowledge.source,
            "source_url": knowledge.source_url,
            "author": knowledge.author,
            "publish_date": knowledge.publish_date,
            "confidence": knowledge.confidence,
            "importance": knowledge.importance,
            "classification_reason": knowledge.classification_reason,
            "updated_at": knowledge.updated_at.isoformat(),
            "embedding_model": knowledge.embedding_model,
        },
        "scores": {
            "method": (
                "semantic" if hit.embedding_similarity is not None else "keyed"
            ),
            "match_type": hit.match_type,
            "embedding_similarity": hit.embedding_similarity,
            "rerank": hit.rerank_score,
            "scope": hit.scope_score,
            "recency": hit.recency_score,
            "combined": hit.combined_score,
        },
    }


def _game_slang_hit_payload(hit: GameSlangHit) -> dict[str, Any]:
    slang = hit.slang
    return {
        "slang": {
            "slang_id": slang.slang_id,
            "game_id": slang.game_id,
            "term": slang.term,
            "meaning": slang.meaning,
            "category": slang.category,
            "category_label": slang.category_label,
            "chinese_name": slang.chinese_name,
            "map_name": slang.map_name,
            "tags": list(slang.tags),
            "source": slang.source,
            "confidence": slang.confidence,
            "importance": slang.importance,
            "updated_at": slang.updated_at.isoformat(),
            "embedding_model": slang.embedding_model,
        },
        "scores": {
            "method": (
                "semantic" if hit.embedding_similarity is not None else "keyed"
            ),
            "match_type": hit.match_type,
            "embedding_similarity": hit.embedding_similarity,
            "rerank": hit.rerank_score,
            "scope": hit.scope_score,
            "recency": hit.recency_score,
            "combined": hit.combined_score,
        },
    }


def _toxic_phrase_hit_payload(hit: ToxicPhraseHit) -> dict[str, Any]:
    phrase = hit.phrase
    return {
        "phrase": {
            "phrase_id": phrase.phrase_id,
            "text": phrase.phrase,
            "intensity": phrase.intensity,
            "tags": list(phrase.tags),
            "source_url": phrase.source_url,
            "embedding_model": phrase.embedding_model,
        },
        "selection": "anger_gate_all",
    }


def _managed_session_payload(
    managed: ManagedConversationSession, *, event_count: int | None = None
) -> dict[str, Any]:
    session = managed.session
    result: dict[str, Any] = {
        "session_id": session.session_id,
        "owner_user_id": session.owner_user_id,
        "started_at": session.started_at.isoformat(),
        "game_id": session.game_id,
        "participants": [
            {
                "speaker_ref": item.speaker_ref,
                "user_id": item.user_id,
                "display_name": item.display_name,
            }
            for item in session.participants
        ],
        "status": managed.status.value,
        "created_at": managed.created_at.isoformat(),
        "finalized_at": (
            managed.finalized_at.isoformat() if managed.finalized_at else None
        ),
    }
    if event_count is not None:
        result["event_count"] = event_count
    return result


def _bearer_token(authorization: str | None) -> str:
    prefix = "Bearer "
    if authorization is None or not authorization.startswith(prefix):
        raise HTTPException(status_code=401, detail="bearer token required")
    return authorization[len(prefix) :]


def _resolve_user(context: AuthContext, supplied_user_id: int | None) -> int:
    if context.user_id is not None:
        if supplied_user_id is not None and supplied_user_id != context.user_id:
            raise HTTPException(status_code=403, detail="token is bound to another user")
        return context.user_id
    if supplied_user_id is None:
        raise HTTPException(status_code=422, detail="user_id is required for admin access")
    return supplied_user_id


def create_app(container: ServiceContainer | None = None) -> FastAPI:
    services = container or build_services()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        services.close()

    app = FastAPI(
        title="Scoped Memory RAG",
        version="0.5.0",
        description="Long-term scoped memory API for conversational voice agents.",
        lifespan=lifespan,
    )
    app.state.services = services

    @app.middleware("http")
    async def observe_requests(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or str(uuid4())
        started = perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            latency_ms = (perf_counter() - started) * 1_000
            if services.metrics is not None:
                services.metrics.observe_request(
                    method=request.method,
                    path=request.url.path,
                    status_code=status_code,
                    latency_ms=latency_ms,
                )
            LOGGER.info(
                "request_completed",
                extra={
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": status_code,
                    "latency_ms": round(latency_ms, 3),
                },
            )

    async def require_master(authorization: BearerHeader = None) -> None:
        token = _bearer_token(authorization)
        if services.api_key is None or not secrets.compare_digest(
            token, services.api_key
        ):
            raise HTTPException(status_code=401, detail="invalid master API key")

    async def current_context(authorization: BearerHeader = None) -> AuthContext:
        if services.api_key is None and services.token_service is None:
            context = AuthContext(
                user_id=None,
                scopes=frozenset({"memory:admin"}),
                principal="development",
            )
        else:
            token = _bearer_token(authorization)
            context = None
        if (
            context is None
            and services.api_key is not None
            and secrets.compare_digest(
            token, services.api_key
            )
        ):
            context = AuthContext(
                user_id=None,
                scopes=frozenset({"memory:admin"}),
                principal="master",
            )
        elif context is None and services.token_service is not None:
            try:
                context = services.token_service.verify(token)
            except AuthenticationError as error:
                raise HTTPException(status_code=401, detail=str(error)) from error
        elif context is None:
            raise HTTPException(status_code=401, detail="invalid bearer token")
        if services.rate_limiter is not None:
            try:
                services.rate_limiter.check(context.principal)
            except RateLimitExceeded as error:
                raise HTTPException(status_code=429, detail=str(error)) from error
        return context

    def require_scope(scope: str):
        async def dependency(
            context: AuthContext = Depends(current_context),
        ) -> AuthContext:
            if not context.has_scope(scope):
                raise HTTPException(status_code=403, detail=f"missing scope: {scope}")
            return context

        return dependency

    def require_scopes(*scopes: str):
        async def dependency(
            context: AuthContext = Depends(current_context),
        ) -> AuthContext:
            missing = [scope for scope in scopes if not context.has_scope(scope)]
            if missing:
                raise HTTPException(
                    status_code=403, detail=f"missing scope: {missing[0]}"
                )
            return context

        return dependency

    @app.exception_handler(ValueError)
    async def value_error_handler(_request: Any, error: ValueError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(error)})

    @app.get("/health/live")
    @app.get("/health")
    async def liveness() -> dict[str, str]:
        return {"status": "ok", "mode": services.mode}

    @app.get("/health/ready")
    async def readiness() -> JSONResponse:
        ready = services.repository.health_check()
        return JSONResponse(
            status_code=200 if ready else 503,
            content={"status": "ready" if ready else "unavailable"},
        )

    @app.get("/metrics", dependencies=[Depends(require_master)])
    async def metrics() -> PlainTextResponse:
        body = services.metrics.render() if services.metrics is not None else ""
        return PlainTextResponse(body, media_type="text/plain; version=0.0.4")

    @app.post("/v1/auth/token", dependencies=[Depends(require_master)])
    async def issue_token(payload: TokenPayload) -> dict[str, Any]:
        if services.token_service is None:
            raise HTTPException(status_code=503, detail="JWT authentication is disabled")
        token = services.token_service.issue(
            user_id=payload.user_id,
            scopes=tuple(payload.scopes),
            ttl_seconds=payload.ttl_seconds,
        )
        return {
            "access_token": token,
            "token_type": "bearer",
            "expires_in": payload.ttl_seconds,
            "user_id": payload.user_id,
            "scopes": payload.scopes,
        }

    async def managed_session_for(
        *,
        session_id: str,
        context: AuthContext,
        supplied_user_id: int | None,
    ) -> ManagedConversationSession:
        user_id = _resolve_user(context, supplied_user_id)
        managed = await asyncio.to_thread(
            services.repository.get_session,
            user_id=user_id,
            session_id=session_id,
        )
        if managed is None:
            raise HTTPException(status_code=404, detail="session not found")
        return managed

    async def retrieve_for_managed_session(
        managed: ManagedConversationSession,
        *,
        text: str,
        top_k: int,
        semantic_top_n: int,
        min_score: float,
    ):
        query = RetrievalQuery(
            user_id=managed.session.owner_user_id,
            text=text,
            game_id=managed.session.game_id,
            teammate_ids=managed.session.teammate_ids,
            participants=tuple(
                RetrievalParticipant(
                    teammate_id=item.user_id,
                    speaker_ref=item.speaker_ref,
                    display_name=item.display_name,
                )
                for item in managed.session.participants
            ),
            top_k=top_k,
            semantic_top_n=semantic_top_n,
            min_score=min_score,
        )
        try:
            result = await services.retrieval.retrieve(
                query, at=datetime.now(timezone.utc)
            )
        except APIError as error:
            raise HTTPException(
                status_code=502, detail="embedding provider failed"
            ) from error
        if not result.reranker_succeeded and services.metrics is not None:
            services.metrics.observe_rerank_fallback()
        if services.metrics is not None:
            services.metrics.observe_retrieval(result)
        return result

    @app.post("/v1/agent/sessions", status_code=201)
    async def create_agent_session(
        payload: CreateAgentSessionPayload,
        context: AuthContext = Depends(require_scope("memory:write")),
    ) -> dict[str, Any]:
        now = datetime.now(timezone.utc)
        owner_user_id = _resolve_user(context, payload.owner_user_id)
        session = ConversationSession(
            session_id=payload.session_id or str(uuid4()),
            owner_user_id=owner_user_id,
            started_at=payload.started_at or now,
            game_id=payload.game_id,
            participants=tuple(
                SessionParticipant(
                    speaker_ref=item.speaker_ref,
                    user_id=item.user_id,
                    display_name=item.display_name,
                )
                for item in payload.participants
            ),
        )
        managed = await asyncio.to_thread(
            services.repository.create_session, session, created_at=now
        )
        return {"session": _managed_session_payload(managed, event_count=0)}

    @app.get("/v1/agent/sessions/{session_id}")
    async def get_agent_session(
        session_id: str,
        user_id: int | None = Query(default=None, gt=0),
        context: AuthContext = Depends(require_scope("memory:read")),
    ) -> dict[str, Any]:
        managed = await managed_session_for(
            session_id=session_id,
            context=context,
            supplied_user_id=user_id,
        )
        events = await asyncio.to_thread(
            services.repository.list_session_events,
            user_id=managed.session.owner_user_id,
            session_id=session_id,
        )
        return {"session": _managed_session_payload(managed, event_count=len(events))}

    @app.post("/v1/agent/sessions/{session_id}/events", status_code=201)
    async def append_agent_event(
        session_id: str,
        payload: AppendAgentEventPayload,
        user_id: int | None = Query(default=None, gt=0),
        context: AuthContext = Depends(require_scope("memory:write")),
    ) -> dict[str, Any]:
        managed = await managed_session_for(
            session_id=session_id,
            context=context,
            supplied_user_id=user_id,
        )
        event = ConversationEvent(
            event_id=payload.event_id or str(uuid4()),
            session_id=session_id,
            user_id=managed.session.owner_user_id,
            speaker=payload.speaker,
            content=payload.content,
            created_at=payload.created_at or datetime.now(timezone.utc),
            speaker_ref=payload.speaker_ref,
        )
        try:
            stored = await asyncio.to_thread(
                services.repository.append_session_event, event
            )
        except KeyError as error:  # pragma: no cover - race with external storage
            raise HTTPException(status_code=404, detail="session not found") from error
        return {
            "event": {
                "event_id": stored.event_id,
                "session_id": stored.session_id,
                "speaker": stored.speaker.value,
                "content": stored.content,
                "created_at": stored.created_at.isoformat(),
                "speaker_ref": stored.speaker_ref,
            }
        }

    @app.post("/v1/agent/sessions/{session_id}/turn")
    async def process_agent_turn(
        session_id: str,
        payload: AgentTurnPayload,
        user_id: int | None = Query(default=None, gt=0),
        context: AuthContext = Depends(
            require_scopes("memory:read", "memory:write")
        ),
    ) -> dict[str, Any]:
        managed = await managed_session_for(
            session_id=session_id,
            context=context,
            supplied_user_id=user_id,
        )
        event = ConversationEvent(
            event_id=payload.event_id or str(uuid4()),
            session_id=session_id,
            user_id=managed.session.owner_user_id,
            speaker=SpeakerType(payload.speaker),
            content=payload.content,
            created_at=payload.created_at or datetime.now(timezone.utc),
            speaker_ref=payload.speaker_ref,
        )
        await asyncio.to_thread(services.repository.append_session_event, event)
        result = await retrieve_for_managed_session(
            managed,
            text=payload.query_text or payload.content,
            top_k=payload.top_k,
            semantic_top_n=payload.semantic_top_n,
            min_score=payload.min_score,
        )
        prompt_messages = (
            [{"role": "system", "content": result.context}]
            if result.context
            else []
        )
        return {
            "session_id": session_id,
            "event_id": event.event_id,
            "context": result.context,
            "prompt_messages": prompt_messages,
            "hits": [_hit_payload(item) for item in result.hits],
            "game_knowledge_hit": (
                _game_knowledge_hit_payload(result.game_knowledge_hit)
                if result.game_knowledge_hit is not None
                else None
            ),
            "game_slang_hit": (
                _game_slang_hit_payload(result.game_slang_hit)
                if result.game_slang_hit is not None
                else None
            ),
            "toxic_phrase_hit": (
                _toxic_phrase_hit_payload(result.toxic_phrase_hit)
                if result.toxic_phrase_hit is not None
                else None
            ),
            "toxic_phrase_hits": [
                _toxic_phrase_hit_payload(item)
                for item in result.toxic_phrase_hits
            ],
            "metrics": {
                "eligible_count": result.eligible_count,
                "semantic_candidate_count": result.semantic_candidate_count,
                "game_knowledge_eligible_count": (
                    result.game_knowledge_eligible_count
                ),
                "game_knowledge_semantic_candidate_count": (
                    result.game_knowledge_semantic_candidate_count
                ),
                "game_slang_eligible_count": result.game_slang_eligible_count,
                "game_slang_semantic_candidate_count": (
                    result.game_slang_semantic_candidate_count
                ),
                "toxic_phrase_eligible_count": (
                    result.toxic_phrase_eligible_count
                ),
                "toxic_phrase_semantic_candidate_count": (
                    result.toxic_phrase_semantic_candidate_count
                ),
                "toxic_phrase_recalled_count": len(result.toxic_phrase_hits),
                "anger_score": result.anger_score,
                "explicit_toxic_request": result.explicit_toxic_request,
                "latency_ms": result.latency_ms,
                "reranker_model": result.reranker_model,
                "reranker_succeeded": result.reranker_succeeded,
                "retrieval_mode": result.retrieval_mode,
                "route_source": result.route_source,
                "router_confidence": result.router_confidence,
                "indexed_candidate_count": result.indexed_candidate_count,
                "stage_latency_ms": dict(result.stage_latency_ms),
            },
        }

    @app.post("/v1/agent/sessions/{session_id}/finalize")
    async def finalize_agent_session(
        session_id: str,
        payload: FinalizeManagedSessionPayload,
        user_id: int | None = Query(default=None, gt=0),
        context: AuthContext = Depends(require_scope("memory:write")),
    ) -> dict[str, Any]:
        managed = await managed_session_for(
            session_id=session_id,
            context=context,
            supplied_user_id=user_id,
        )
        if managed.status == SessionStatus.FINALIZED:
            memories = [
                memory
                for memory_id in managed.memory_ids
                for memory in [
                    await asyncio.to_thread(
                        services.repository.get_by_id,
                        user_id=managed.session.owner_user_id,
                        memory_id=memory_id,
                    )
                ]
                if memory is not None
            ]
            return {
                "session_id": session_id,
                "status": managed.status.value,
                "already_finalized": True,
                "extracted_count": managed.extracted_count,
                "selected_count": managed.selected_count,
                "memories": [_memory_payload(item) for item in memories],
            }
        try:
            events = await asyncio.to_thread(
                services.repository.list_session_events,
                user_id=managed.session.owner_user_id,
                session_id=session_id,
            )
        except KeyError as error:  # pragma: no cover - race with external storage
            raise HTTPException(status_code=404, detail="session not found") from error
        now = datetime.now(timezone.utc)
        try:
            prepared = await services.memory.prepare_session(
                managed.session,
                tuple(events),
                now=now,
                expires_at=payload.expires_at,
            )
        except (APIError, MemoryExtractionError) as error:
            raise HTTPException(
                status_code=502, detail="memory extraction provider failed"
            ) from error
        try:
            committed = await asyncio.to_thread(
                services.repository.commit_session_finalization,
                user_id=managed.session.owner_user_id,
                session_id=session_id,
                expected_event_ids=tuple(item.event_id for item in events),
                finalized_at=now,
                extracted_count=prepared.extracted_count,
                prepared_memories=prepared.prepared_memories,
            )
        except ValueError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        except KeyError as error:
            raise HTTPException(status_code=404, detail="session not found") from error
        return {
            "session_id": session_id,
            "status": committed.session.status.value,
            "already_finalized": committed.already_finalized,
            "extracted_count": committed.session.extracted_count,
            "selected_count": committed.session.selected_count,
            "memories": [_memory_payload(item) for item in committed.memories],
        }

    @app.post("/v1/sessions/finalize")
    async def finalize(
        payload: FinalizeSessionPayload,
        context: AuthContext = Depends(require_scope("memory:write")),
    ) -> dict[str, Any]:
        owner_user_id = _resolve_user(context, payload.session.owner_user_id)
        session = ConversationSession(
            session_id=payload.session.session_id,
            owner_user_id=owner_user_id,
            started_at=payload.session.started_at,
            game_id=payload.session.game_id,
            participants=tuple(
                SessionParticipant(
                    speaker_ref=item.speaker_ref,
                    user_id=item.user_id,
                    display_name=item.display_name,
                )
                for item in payload.session.participants
            ),
        )
        events = tuple(
            ConversationEvent(
                event_id=item.event_id,
                session_id=item.session_id,
                user_id=_resolve_user(context, item.user_id),
                speaker=item.speaker,
                content=item.content,
                created_at=item.created_at,
                speaker_ref=item.speaker_ref,
            )
            for item in payload.events
        )
        try:
            result = await services.memory.finalize_session(
                session,
                events,
                now=datetime.now(timezone.utc),
                expires_at=payload.expires_at,
            )
        except (APIError, MemoryExtractionError) as error:
            raise HTTPException(
                status_code=502, detail="memory extraction provider failed"
            ) from error
        return {
            "extracted_count": result.extracted_count,
            "selected_count": result.selected_count,
            "memories": [_memory_payload(item) for item in result.stored_memories],
        }

    @app.post("/v1/memories/retrieve")
    async def retrieve(
        payload: RetrievalPayload,
        context: AuthContext = Depends(require_scope("memory:read")),
    ) -> dict[str, Any]:
        user_id = _resolve_user(context, payload.user_id)
        query = RetrievalQuery(
            user_id=user_id,
            text=payload.text,
            game_id=payload.game_id,
            teammate_ids=tuple(
                dict.fromkeys(
                    (*payload.teammate_ids, *(item.user_id for item in payload.participants))
                )
            ),
            participants=tuple(
                RetrievalParticipant(
                    teammate_id=item.user_id,
                    speaker_ref=item.speaker_ref,
                    display_name=item.display_name,
                )
                for item in payload.participants
            ),
            top_k=payload.top_k,
            semantic_top_n=payload.semantic_top_n,
            min_score=payload.min_score,
        )
        try:
            result = await services.retrieval.retrieve(
                query, at=datetime.now(timezone.utc)
            )
        except APIError as error:
            raise HTTPException(
                status_code=502, detail="embedding provider failed"
            ) from error
        if not result.reranker_succeeded and services.metrics is not None:
            services.metrics.observe_rerank_fallback()
        if services.metrics is not None:
            services.metrics.observe_retrieval(result)
        return {
            "context": result.context,
            "hits": [_hit_payload(item) for item in result.hits],
            "game_knowledge_hit": (
                _game_knowledge_hit_payload(result.game_knowledge_hit)
                if result.game_knowledge_hit is not None
                else None
            ),
            "game_slang_hit": (
                _game_slang_hit_payload(result.game_slang_hit)
                if result.game_slang_hit is not None
                else None
            ),
            "toxic_phrase_hit": (
                _toxic_phrase_hit_payload(result.toxic_phrase_hit)
                if result.toxic_phrase_hit is not None
                else None
            ),
            "toxic_phrase_hits": [
                _toxic_phrase_hit_payload(item)
                for item in result.toxic_phrase_hits
            ],
            "metrics": {
                "eligible_count": result.eligible_count,
                "semantic_candidate_count": result.semantic_candidate_count,
                "game_knowledge_eligible_count": (
                    result.game_knowledge_eligible_count
                ),
                "game_knowledge_semantic_candidate_count": (
                    result.game_knowledge_semantic_candidate_count
                ),
                "game_slang_eligible_count": result.game_slang_eligible_count,
                "game_slang_semantic_candidate_count": (
                    result.game_slang_semantic_candidate_count
                ),
                "toxic_phrase_eligible_count": (
                    result.toxic_phrase_eligible_count
                ),
                "toxic_phrase_semantic_candidate_count": (
                    result.toxic_phrase_semantic_candidate_count
                ),
                "toxic_phrase_recalled_count": len(result.toxic_phrase_hits),
                "anger_score": result.anger_score,
                "explicit_toxic_request": result.explicit_toxic_request,
                "latency_ms": result.latency_ms,
                "reranker_model": result.reranker_model,
                "reranker_succeeded": result.reranker_succeeded,
                "retrieval_mode": result.retrieval_mode,
                "route_source": result.route_source,
                "router_confidence": result.router_confidence,
                "indexed_candidate_count": result.indexed_candidate_count,
                "stage_latency_ms": dict(result.stage_latency_ms),
            },
        }

    def lifecycle_service():
        if services.lifecycle is None:
            raise HTTPException(status_code=503, detail="lifecycle service unavailable")
        return services.lifecycle

    @app.get("/v1/memories")
    async def list_memories(
        user_id: int | None = Query(default=None, gt=0),
        context: AuthContext = Depends(require_scope("memory:read")),
    ) -> dict[str, Any]:
        resolved = _resolve_user(context, user_id)
        memories = await asyncio.to_thread(
            lifecycle_service().list_memories, user_id=resolved
        )
        return {"count": len(memories), "memories": [_memory_payload(x) for x in memories]}

    @app.get("/v1/memories/export")
    async def export_memories(
        user_id: int | None = Query(default=None, gt=0),
        context: AuthContext = Depends(require_scope("memory:read")),
    ) -> dict[str, Any]:
        resolved = _resolve_user(context, user_id)
        memories = await asyncio.to_thread(
            lifecycle_service().list_memories, user_id=resolved
        )
        return {
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "user_id": resolved,
            "count": len(memories),
            "memories": [_memory_payload(item) for item in memories],
        }

    @app.patch("/v1/memories/{memory_id}")
    async def correct_memory(
        memory_id: str,
        payload: CorrectionPayload,
        user_id: int | None = Query(default=None, gt=0),
        context: AuthContext = Depends(require_scope("memory:write")),
    ) -> dict[str, Any]:
        resolved = _resolve_user(context, user_id)
        try:
            memory = await lifecycle_service().correct_memory(
                user_id=resolved,
                memory_id=memory_id,
                now=datetime.now(timezone.utc),
                value=payload.value,
                content=payload.content,
                confidence=payload.confidence,
                importance=payload.importance,
                expires_at=payload.expires_at,
                clear_expiration=payload.clear_expiration,
            )
        except APIError as error:
            raise HTTPException(status_code=502, detail="embedding provider failed") from error
        if memory is None:
            raise HTTPException(status_code=404, detail="memory not found")
        return {"memory": _memory_payload(memory)}

    @app.delete("/v1/memories/{memory_id}")
    async def delete_memory(
        memory_id: str,
        user_id: int | None = Query(default=None, gt=0),
        context: AuthContext = Depends(require_scope("memory:delete")),
    ) -> dict[str, bool]:
        resolved = _resolve_user(context, user_id)
        deleted = await asyncio.to_thread(
            lifecycle_service().delete_memory,
            user_id=resolved,
            memory_id=memory_id,
        )
        if not deleted:
            raise HTTPException(status_code=404, detail="memory not found")
        return {"deleted": True}

    @app.delete("/v1/memories")
    async def delete_all_memories(
        payload: DeleteAllPayload,
        context: AuthContext = Depends(require_scope("memory:delete")),
    ) -> dict[str, int]:
        resolved = _resolve_user(context, payload.user_id)
        deleted_count = await asyncio.to_thread(
            lifecycle_service().delete_all, user_id=resolved
        )
        return {"deleted_count": deleted_count}

    @app.delete("/v1/user-data")
    async def delete_user_data(
        payload: DeleteUserDataPayload,
        context: AuthContext = Depends(require_scope("memory:delete")),
    ) -> dict[str, int]:
        resolved = _resolve_user(context, payload.user_id)
        memories, sessions = await asyncio.to_thread(
            lifecycle_service().delete_user_data, user_id=resolved
        )
        return {"deleted_memories": memories, "deleted_sessions": sessions}

    @app.post("/v1/memories/reindex")
    async def reindex_memories(
        user_id: int | None = Query(default=None, gt=0),
        context: AuthContext = Depends(require_scope("memory:write")),
    ) -> dict[str, Any]:
        resolved = _resolve_user(context, user_id)
        try:
            result = await lifecycle_service().reindex(user_id=resolved)
        except APIError as error:
            raise HTTPException(status_code=502, detail="embedding provider failed") from error
        return {
            "examined_count": result.examined_count,
            "updated_count": result.updated_count,
            "embedding_model": result.embedding_model,
        }

    return app
