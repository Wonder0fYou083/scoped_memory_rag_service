from datetime import datetime, timezone

import httpx
import pytest

from scoped_memory.api import create_app
from scoped_memory.embeddings.hashing import HashingEmbeddingProvider
from scoped_memory.factory import ServiceContainer
from scoped_memory.lifecycle import MemoryLifecycleService
from scoped_memory.models import MemoryCandidate, MemoryScope
from scoped_memory.policies.selective import SelectiveMemoryPolicy
from scoped_memory.reranking.local import LocalLexicalReranker
from scoped_memory.retrieval.service import MemoryRetrievalService
from scoped_memory.service import SessionMemoryService
from scoped_memory.storage.in_memory import InMemoryMemoryRepository
from scoped_memory.security import TokenService
from scoped_memory.rate_limit import SlidingWindowRateLimiter
from scoped_memory.observability import MetricsRegistry


NOW = datetime(2026, 7, 27, tzinfo=timezone.utc)


class StaticExtractor:
    async def extract(self, session, events):
        return [
            MemoryCandidate(
                user_id=session.owner_user_id,
                scope=MemoryScope.USER_GAME,
                slot="preferred role",
                value="Sniper Rifle",
                content="User prefers playing sniper in COD.",
                confidence=0.95,
                importance=0.9,
                game_id=session.game_id,
                source_event_ids=(events[0].event_id,),
            )
        ]


def make_app(api_key="test-secret", *, secure=False, requests_per_minute=600):
    repository = InMemoryMemoryRepository()
    embedder = HashingEmbeddingProvider()
    memory = SessionMemoryService(
        extractor=StaticExtractor(),
        policy=SelectiveMemoryPolicy(),
        repository=repository,
        embedder=embedder,
    )
    retrieval = MemoryRetrievalService(
        repository=repository,
        embedder=embedder,
        reranker=LocalLexicalReranker(),
    )
    lifecycle = MemoryLifecycleService(repository=repository, embedder=embedder)
    return create_app(
        ServiceContainer(
            memory=memory,
            retrieval=retrieval,
            repository=repository,
            api_key=api_key,
            mode="test",
            token_service=(
                TokenService(secret="a" * 48) if secure else None
            ),
            rate_limiter=SlidingWindowRateLimiter(requests_per_minute),
            metrics=MetricsRegistry(),
            lifecycle=lifecycle,
        )
    )


def finalize_payload():
    return {
        "session": {
            "session_id": "session-1",
            "owner_user_id": 105,
            "started_at": NOW.isoformat(),
            "game_id": "cod",
            "participants": [],
        },
        "events": [
            {
                "event_id": "event-1",
                "session_id": "session-1",
                "user_id": 105,
                "speaker": "user",
                "content": "I prefer sniping in COD.",
                "created_at": NOW.isoformat(),
            }
        ],
    }


@pytest.mark.asyncio
async def test_http_finalize_then_retrieve_for_voice_agent():
    app = make_app()
    transport = httpx.ASGITransport(app=app)
    headers = {"Authorization": "Bearer test-secret"}
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        finalized = await client.post(
            "/v1/sessions/finalize", json=finalize_payload(), headers=headers
        )
        assert finalized.status_code == 200
        assert finalized.json()["memories"][0]["value"] == "sniper"

        retrieved = await client.post(
            "/v1/memories/retrieve",
            json={
                "user_id": 105,
                "text": "What role does the user prefer?",
                "game_id": "cod",
                "min_score": 0,
            },
            headers=headers,
        )
        assert retrieved.status_code == 200
        body = retrieved.json()
        assert body["hits"][0]["memory"]["slot"] == "preferred_role"
        assert body["context"].startswith("LONG-TERM MEMORY DATA")


@pytest.mark.asyncio
async def test_http_api_rejects_missing_auth_and_cross_session_events():
    app = make_app()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        unauthorized = await client.post(
            "/v1/sessions/finalize", json=finalize_payload()
        )
        assert unauthorized.status_code == 401

        evil = finalize_payload()
        evil["events"][0]["session_id"] = "someone-elses-session"
        rejected = await client.post(
            "/v1/sessions/finalize",
            json=evil,
            headers={"Authorization": "Bearer test-secret"},
        )
        assert rejected.status_code == 422


@pytest.mark.asyncio
async def test_http_api_limits_oversized_event_content():
    app = make_app(api_key=None)
    payload = finalize_payload()
    payload["events"][0]["content"] = "x" * 8_001
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/v1/sessions/finalize", json=payload)
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_user_bound_token_prevents_cross_user_access():
    app = make_app(secure=True)
    transport = httpx.ASGITransport(app=app)
    master = {"Authorization": "Bearer test-secret"}
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        issued = await client.post(
            "/v1/auth/token",
            json={"user_id": 105},
            headers=master,
        )
        assert issued.status_code == 200
        user_headers = {
            "Authorization": f"Bearer {issued.json()['access_token']}"
        }

        payload = finalize_payload()
        payload["session"].pop("owner_user_id")
        payload["events"][0].pop("user_id")
        finalized = await client.post(
            "/v1/sessions/finalize", json=payload, headers=user_headers
        )
        assert finalized.status_code == 200

        forbidden = await client.post(
            "/v1/memories/retrieve",
            json={"user_id": 999, "text": "sniper"},
            headers=user_headers,
        )
        assert forbidden.status_code == 403

        no_delete_scope = await client.delete(
            "/v1/memories/not-allowed", headers=user_headers
        )
        assert no_delete_scope.status_code == 403


@pytest.mark.asyncio
async def test_memory_lifecycle_export_correction_reindex_and_delete():
    app = make_app(secure=True)
    repository = app.state.services.repository
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        issued = await client.post(
            "/v1/auth/token",
            json={
                "user_id": 105,
                "scopes": ["memory:read", "memory:write", "memory:delete"],
            },
            headers={"Authorization": "Bearer test-secret"},
        )
        headers = {"Authorization": f"Bearer {issued.json()['access_token']}"}
        finalized = await client.post(
            "/v1/sessions/finalize", json=finalize_payload(), headers=headers
        )
        memory_id = finalized.json()["memories"][0]["memory_id"]

        listed = await client.get("/v1/memories", headers=headers)
        assert listed.json()["count"] == 1
        exported = await client.get("/v1/memories/export", headers=headers)
        assert exported.json()["user_id"] == 105

        corrected = await client.patch(
            f"/v1/memories/{memory_id}",
            json={"value": "Assault Rifles"},
            headers=headers,
        )
        assert corrected.json()["memory"]["value"] == "assault_rifle"

        repository.update_embedding(
            user_id=105,
            memory_id=memory_id,
            embedding=(1.0,),
            embedding_model="old-model",
        )
        reindexed = await client.post("/v1/memories/reindex", headers=headers)
        assert reindexed.json()["updated_count"] == 1

        deleted = await client.delete(f"/v1/memories/{memory_id}", headers=headers)
        assert deleted.status_code == 200
        assert (await client.get("/v1/memories", headers=headers)).json()["count"] == 0


@pytest.mark.asyncio
async def test_rate_limit_and_metrics_endpoint():
    app = make_app(requests_per_minute=1)
    transport = httpx.ASGITransport(app=app)
    headers = {"Authorization": "Bearer test-secret"}
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        first = await client.post(
            "/v1/memories/retrieve",
            json={"user_id": 105, "text": "sniper"},
            headers=headers,
        )
        second = await client.post(
            "/v1/memories/retrieve",
            json={"user_id": 105, "text": "sniper"},
            headers=headers,
        )
        assert first.status_code == 200
        assert second.status_code == 429
        metrics = await client.get("/metrics", headers=headers)
        assert "scoped_memory_http_requests_total" in metrics.text
