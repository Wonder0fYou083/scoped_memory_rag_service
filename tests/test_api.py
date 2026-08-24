from datetime import datetime, timezone

import httpx
import pytest

from scoped_memory.api import create_app
from scoped_memory.embeddings.hashing import HashingEmbeddingProvider
from scoped_memory.factory import ServiceContainer
from scoped_memory.client import MemoryClient
from scoped_memory.lifecycle import MemoryLifecycleService
from scoped_memory.models import (
    ConversationSession,
    MemoryCandidate,
    MemoryScope,
    StoredGameKnowledge,
    StoredGameSlang,
    StoredToxicPhrase,
)
from scoped_memory.policies.selective import SelectiveMemoryPolicy
from scoped_memory.reranking.local import LocalLexicalReranker
from scoped_memory.retrieval.service import MemoryRetrievalService
from scoped_memory.retrieval.keyed_service import KeyedMemoryRetrievalService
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


def make_app(
    api_key="test-secret",
    *,
    secure=False,
    requests_per_minute=600,
    with_game_knowledge=False,
    with_game_slang=False,
    with_toxic_phrase=False,
    keyed=False,
):
    repository = InMemoryMemoryRepository()
    if with_game_knowledge:
        repository.upsert_game_knowledge(
            StoredGameKnowledge(
                game_id="cod",
                knowledge_id="sniper-basics",
                category="guide",
                subcategory="weapons",
                title="Sniper basics",
                content="Hold long angles when using a sniper rifle.",
                source="test",
                source_url="https://example.com/sniper-basics",
                confidence=0.95,
                importance=0.85,
                created_at=NOW,
                updated_at=NOW,
                tags=("sniper", "angles"),
            )
        )
    if with_game_slang:
        repository.upsert_game_slang(
            StoredGameSlang(
                game_id="cod",
                slang_id="slang-one-tap",
                term="one tap",
                meaning="Eliminating an enemy with a single headshot.",
                category="operations",
                category_label="Operations",
                confidence=0.95,
                importance=0.85,
                created_at=NOW,
                updated_at=NOW,
                tags=("one tap", "headshot"),
            )
        )
    if with_toxic_phrase:
        repository.upsert_toxic_phrase(
            StoredToxicPhrase(
                phrase_id="toxic-one",
                phrase="菜就多练，别他妈一边送一边嘴硬。",
                intensity=0.9,
                source_url="https://tieba.baidu.com/p/test",
                created_at=NOW,
                updated_at=NOW,
                tags=("菜", "嘴硬"),
            )
        )
        repository.upsert_toxic_phrase(
            StoredToxicPhrase(
                phrase_id="toxic-two",
                phrase="打成这样还甩锅，你是真会给队友添堵。",
                intensity=0.85,
                source_url="https://tieba.baidu.com/p/test-two",
                created_at=NOW,
                updated_at=NOW,
                tags=("甩锅", "队友"),
            )
        )
    embedder = HashingEmbeddingProvider()
    memory = SessionMemoryService(
        extractor=StaticExtractor(),
        policy=SelectiveMemoryPolicy(),
        repository=repository,
        embedder=embedder,
    )
    retrieval = (
        KeyedMemoryRetrievalService(repository=repository)
        if keyed
        else MemoryRetrievalService(
            repository=repository,
            embedder=embedder,
            reranker=LocalLexicalReranker(),
        )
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
async def test_keyed_api_preserves_context_shape_and_reports_keyed_scores():
    app = make_app(
        keyed=True,
        with_game_knowledge=True,
        with_game_slang=True,
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        finalized = await client.post(
            "/v1/sessions/finalize",
            headers={"Authorization": "Bearer test-secret"},
            json=finalize_payload(),
        )
        assert finalized.status_code == 200
        response = await client.post(
            "/v1/memories/retrieve",
            headers={"Authorization": "Bearer test-secret"},
            json={"user_id": 105, "text": "Which role should I play?", "game_id": "cod"},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["hits"][0]["memory"]["slot"] == "preferred_role"
    assert body["hits"][0]["scores"]["method"] == "keyed"
    assert body["hits"][0]["scores"]["embedding_similarity"] is None
    assert body["metrics"]["retrieval_mode"] == "keyed"
    assert body["metrics"]["route_source"] == "rule"
    assert "LONG-TERM MEMORY DATA" in body["context"]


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
async def test_http_retrieval_returns_one_separate_public_game_knowledge_hit():
    app = make_app(with_game_knowledge=True)
    transport = httpx.ASGITransport(app=app)
    headers = {"Authorization": "Bearer test-secret"}
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        retrieved = await client.post(
            "/v1/memories/retrieve",
            json={
                "user_id": 999,
                "text": "How should I use a sniper rifle?",
                "game_id": "cod",
                "min_score": 1,
            },
            headers=headers,
        )

    assert retrieved.status_code == 200
    body = retrieved.json()
    assert body["hits"] == []
    assert body["game_knowledge_hit"]["knowledge"]["knowledge_id"] == (
        "sniper-basics"
    )
    assert body["metrics"]["game_knowledge_eligible_count"] == 1
    assert '"record_type":"game_knowledge"' in body["context"]


@pytest.mark.asyncio
async def test_http_retrieval_returns_one_separate_public_game_slang_hit():
    app = make_app(with_game_slang=True)
    transport = httpx.ASGITransport(app=app)
    headers = {"Authorization": "Bearer test-secret"}
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        retrieved = await client.post(
            "/v1/memories/retrieve",
            json={
                "user_id": 999,
                "text": "What does one tap headshot mean?",
                "game_id": "cod",
                "min_score": 1,
            },
            headers=headers,
        )

    assert retrieved.status_code == 200
    body = retrieved.json()
    assert body["hits"] == []
    assert body["game_slang_hit"]["slang"]["slang_id"] == "slang-one-tap"
    assert body["metrics"]["game_slang_eligible_count"] == 1
    assert '"record_type":"game_slang"' in body["context"]


@pytest.mark.asyncio
async def test_http_retrieval_exposes_conditional_toxic_phrase_and_anger_metrics():
    app = make_app(with_toxic_phrase=True)
    transport = httpx.ASGITransport(app=app)
    headers = {"Authorization": "Bearer test-secret"}
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        neutral = await client.post(
            "/v1/memories/retrieve",
            json={"user_id": 105, "text": "How do I improve?"},
            headers=headers,
        )
        explicit = await client.post(
            "/v1/memories/retrieve",
            json={"user_id": 105, "text": "用脏话骂他一直送人头"},
            headers=headers,
        )

    assert neutral.json()["toxic_phrase_hit"] is None
    assert neutral.json()["toxic_phrase_hits"] == []
    body = explicit.json()
    assert body["toxic_phrase_hit"]["phrase"]["phrase_id"] == "toxic-one"
    assert [
        item["phrase"]["phrase_id"] for item in body["toxic_phrase_hits"]
    ] == ["toxic-one", "toxic-two"]
    assert all(
        item["selection"] == "anger_gate_all"
        for item in body["toxic_phrase_hits"]
    )
    assert body["metrics"]["explicit_toxic_request"] is True
    assert body["metrics"]["toxic_phrase_eligible_count"] == 2
    assert body["metrics"]["toxic_phrase_semantic_candidate_count"] == 0
    assert body["metrics"]["toxic_phrase_recalled_count"] == 2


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


@pytest.mark.asyncio
async def test_managed_agent_session_is_end_to_end_and_idempotent():
    app = make_app(secure=True)
    transport = httpx.ASGITransport(app=app)
    master = {"Authorization": "Bearer test-secret"}
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        issued = await client.post(
            "/v1/auth/token", json={"user_id": 105}, headers=master
        )
        headers = {"Authorization": f"Bearer {issued.json()['access_token']}"}

        created = await client.post(
            "/v1/agent/sessions",
            json={
                "session_id": "managed-1",
                "started_at": NOW.isoformat(),
                "game_id": "cod",
                "participants": [{"speaker_ref": "bill", "user_id": 250}],
            },
            headers=headers,
        )
        assert created.status_code == 201
        assert created.json()["session"]["owner_user_id"] == 105

        turn = await client.post(
            "/v1/agent/sessions/managed-1/turn",
            json={
                "event_id": "managed-event-1",
                "content": "I prefer playing sniper with Bill.",
                "created_at": NOW.isoformat(),
                "min_score": 0,
            },
            headers=headers,
        )
        assert turn.status_code == 200
        assert turn.json()["prompt_messages"] == []

        recorded_reply = await client.post(
            "/v1/agent/sessions/managed-1/events",
            json={
                "event_id": "managed-event-2",
                "speaker": "agent",
                "content": "I'll remember that preference.",
                "created_at": NOW.isoformat(),
            },
            headers=headers,
        )
        assert recorded_reply.status_code == 201

        finalized = await client.post(
            "/v1/agent/sessions/managed-1/finalize", json={}, headers=headers
        )
        assert finalized.status_code == 200
        assert finalized.json()["status"] == "finalized"
        assert not finalized.json()["already_finalized"]
        memory_id = finalized.json()["memories"][0]["memory_id"]

        repeated = await client.post(
            "/v1/agent/sessions/managed-1/finalize", json={}, headers=headers
        )
        assert repeated.status_code == 200
        assert repeated.json()["already_finalized"]
        assert repeated.json()["memories"][0]["memory_id"] == memory_id

        second = await client.post(
            "/v1/agent/sessions",
            json={
                "session_id": "managed-2",
                "started_at": NOW.isoformat(),
                "game_id": "cod",
                "participants": [{"speaker_ref": "bill", "user_id": 250}],
            },
            headers=headers,
        )
        assert second.status_code == 201
        retrieved = await client.post(
            "/v1/agent/sessions/managed-2/turn",
            json={
                "event_id": "managed-event-3",
                "content": "Which role should I play?",
                "created_at": NOW.isoformat(),
                "min_score": 0,
            },
            headers=headers,
        )
        assert retrieved.status_code == 200
        assert retrieved.json()["context"].startswith("LONG-TERM MEMORY DATA")
        assert retrieved.json()["prompt_messages"][0]["role"] == "system"


@pytest.mark.asyncio
async def test_empty_managed_session_can_finalize_idempotently():
    app = make_app(secure=True)
    transport = httpx.ASGITransport(app=app)
    master = {"Authorization": "Bearer test-secret"}
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        issued = await client.post(
            "/v1/auth/token", json={"user_id": 105}, headers=master
        )
        headers = {"Authorization": f"Bearer {issued.json()['access_token']}"}
        created = await client.post(
            "/v1/agent/sessions",
            json={"session_id": "empty-managed"},
            headers=headers,
        )
        assert created.status_code == 201

        finalized = await client.post(
            "/v1/agent/sessions/empty-managed/finalize",
            json={},
            headers=headers,
        )
        assert finalized.status_code == 200
        assert finalized.json()["status"] == "finalized"
        assert finalized.json()["extracted_count"] == 0
        assert finalized.json()["selected_count"] == 0
        assert finalized.json()["memories"] == []

        repeated = await client.post(
            "/v1/agent/sessions/empty-managed/finalize",
            json={},
            headers=headers,
        )
        assert repeated.status_code == 200
        assert repeated.json()["already_finalized"]


@pytest.mark.asyncio
async def test_managed_session_rejects_cross_user_and_conflicting_events():
    app = make_app(secure=True)
    transport = httpx.ASGITransport(app=app)
    master = {"Authorization": "Bearer test-secret"}
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        token_105 = await client.post(
            "/v1/auth/token", json={"user_id": 105}, headers=master
        )
        token_999 = await client.post(
            "/v1/auth/token", json={"user_id": 999}, headers=master
        )
        owner = {"Authorization": f"Bearer {token_105.json()['access_token']}"}
        attacker = {"Authorization": f"Bearer {token_999.json()['access_token']}"}
        await client.post(
            "/v1/agent/sessions",
            json={
                "session_id": "private-session",
                "started_at": NOW.isoformat(),
                "participants": [{"speaker_ref": "bill", "user_id": 250}],
            },
            headers=owner,
        )

        hidden = await client.get(
            "/v1/agent/sessions/private-session", headers=attacker
        )
        assert hidden.status_code == 404

        first = await client.post(
            "/v1/agent/sessions/private-session/events",
            json={
                "event_id": "stable-id",
                "speaker": "user",
                "content": "first payload",
                "created_at": NOW.isoformat(),
            },
            headers=owner,
        )
        assert first.status_code == 201
        conflict = await client.post(
            "/v1/agent/sessions/private-session/events",
            json={
                "event_id": "stable-id",
                "speaker": "user",
                "content": "tampered payload",
                "created_at": NOW.isoformat(),
            },
            headers=owner,
        )
        assert conflict.status_code == 422

        fake_teammate = await client.post(
            "/v1/agent/sessions/private-session/events",
            json={
                "event_id": "fake-teammate",
                "speaker": "teammate",
                "speaker_ref": "not-in-session",
                "content": "forged participant",
                "created_at": NOW.isoformat(),
            },
            headers=owner,
        )
        assert fake_teammate.status_code == 422


@pytest.mark.asyncio
async def test_python_sdk_runs_managed_session_and_privacy_deletion_end_to_end():
    app = make_app(secure=True)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as raw:
        issued = await raw.post(
            "/v1/auth/token",
            json={
                "user_id": 105,
                "scopes": ["memory:read", "memory:write", "memory:delete"],
            },
            headers={"Authorization": "Bearer test-secret"},
        )
    token = issued.json()["access_token"]
    async with MemoryClient(
        base_url="http://test", api_key=token, transport=transport
    ) as client:
        session = ConversationSession(
            session_id="sdk-session",
            owner_user_id=105,
            started_at=NOW,
            game_id="cod",
        )
        created = await client.add_session(session)
        assert created["session"]["session_id"] == "sdk-session"
        await client.add_turn(
            session_id="sdk-session",
            event_id="sdk-event",
            content="I prefer sniper.",
            created_at=NOW,
            min_score=0,
        )
        finalized = await client.finalize_session("sdk-session")
        assert finalized["selected_count"] == 1
        retrieved = await client.retrieve(
            query="Which role?", game_id="cod", min_score=0
        )
        assert retrieved["hits"][0]["memory"]["value"] == "sniper"
        deleted = await client.delete_user_data()
        assert deleted == {"deleted_memories": 1, "deleted_sessions": 1}
