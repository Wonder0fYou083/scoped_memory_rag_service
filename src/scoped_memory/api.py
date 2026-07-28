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
    SessionParticipant,
    SpeakerType,
    StoredMemory,
)
from scoped_memory.rate_limit import RateLimitExceeded
from scoped_memory.retrieval.models import RetrievalHit, RetrievalQuery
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


class RetrievalPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    user_id: int | None = Field(default=None, gt=0)
    text: str = Field(min_length=1, max_length=8_000)
    game_id: str | None = Field(default=None, min_length=1, max_length=256)
    teammate_ids: list[int] = Field(default_factory=list, max_length=100)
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
            "embedding_similarity": hit.embedding_similarity,
            "rerank": hit.rerank_score,
            "scope": hit.scope_score,
            "recency": hit.recency_score,
            "combined": hit.combined_score,
        },
    }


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
        version="0.3.0",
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
            teammate_ids=tuple(payload.teammate_ids),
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
        return {
            "context": result.context,
            "hits": [_hit_payload(item) for item in result.hits],
            "metrics": {
                "eligible_count": result.eligible_count,
                "semantic_candidate_count": result.semantic_candidate_count,
                "latency_ms": result.latency_ms,
                "reranker_model": result.reranker_model,
                "reranker_succeeded": result.reranker_succeeded,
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
