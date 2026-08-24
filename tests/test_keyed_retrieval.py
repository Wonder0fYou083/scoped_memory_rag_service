import asyncio
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from scoped_memory.models import (
    MemoryCandidate,
    MemoryScope,
    StoredGameKnowledge,
    StoredGameSlang,
)
from scoped_memory.observability import MetricsRegistry
from scoped_memory.retrieval.keyed_service import (
    KeyedMemoryRetrievalService,
    RetrievalModeService,
)
from scoped_memory.retrieval.models import RetrievalParticipant, RetrievalQuery
from scoped_memory.retrieval.router import RouteDecision
from scoped_memory.storage.in_memory import InMemoryMemoryRepository


NOW = datetime(2026, 8, 24, tzinfo=timezone.utc)


def memory(
    slot: str,
    *,
    scope: MemoryScope = MemoryScope.USER_GLOBAL,
    value: str = "value",
    game_id: str | None = None,
    teammate_id: int | None = None,
    importance: float = 0.8,
):
    return MemoryCandidate(
        user_id=105,
        scope=scope,
        slot=slot,
        value=value,
        content=f"Stored {slot} is {value}.",
        confidence=0.9,
        importance=importance,
        game_id=game_id,
        teammate_id=teammate_id,
        source_event_ids=(f"event-{slot}-{value}",),
    )


class FakeClassifier:
    model_name = "fake-router"

    def __init__(self, decision: RouteDecision):
        self.decision = decision
        self.calls = 0

    async def route(self, text: str) -> RouteDecision:
        self.calls += 1
        return self.decision


@pytest.mark.asyncio
async def test_exact_key_uses_most_specific_scope_without_vectors():
    repository = InMemoryMemoryRepository()
    repository.upsert(memory("preferred_role", value="support"), now=NOW)
    specific = repository.upsert(
        memory(
            "preferred_role",
            scope=MemoryScope.USER_GAME,
            value="controller",
            game_id="valorant",
        ),
        now=NOW,
    )
    service = KeyedMemoryRetrievalService(repository=repository)

    result = await service.retrieve(
        RetrievalQuery(
            user_id=105,
            text="Which role should I play?",
            game_id="valorant",
        ),
        at=NOW,
    )

    assert [hit.memory.memory_id for hit in result.hits] == [specific.memory_id]
    assert result.hits[0].match_type == "exact_key"
    assert result.hits[0].embedding_similarity is None
    assert result.retrieval_mode == "keyed"
    assert result.route_source == "rule"


@pytest.mark.asyncio
async def test_unresolved_query_returns_only_top_five_eligible_memories():
    repository = InMemoryMemoryRepository()
    for index in range(7):
        repository.upsert(
            memory(f"custom_{index}", importance=0.5 + index * 0.05), now=NOW
        )
    repository.upsert(
        MemoryCandidate(
            user_id=999,
            scope=MemoryScope.USER_GLOBAL,
            slot="foreign",
            value="secret",
            content="Foreign secret.",
            confidence=1.0,
            importance=1.0,
            source_event_ids=("foreign",),
        ),
        now=NOW,
    )
    service = KeyedMemoryRetrievalService(repository=repository)

    result = await service.retrieve(
        RetrievalQuery(user_id=105, text="unrecognized request", top_k=7), at=NOW
    )

    assert len(result.hits) == 5
    assert all(hit.memory.key.user_id == 105 for hit in result.hits)
    assert all(hit.match_type == "eligible_fallback" for hit in result.hits)
    assert len(repository) == 8


@pytest.mark.asyncio
async def test_classifier_route_is_learned_as_alias_without_creating_memory():
    repository = InMemoryMemoryRepository()
    stored = repository.upsert(memory("mouse_sensitivity", value="low"), now=NOW)
    classifier = FakeClassifier(
        RouteDecision(
            slots=("mouse_sensitivity",),
            scope_intent="user",
            source="onnx",
            confidence=0.96,
        )
    )
    service = KeyedMemoryRetrievalService(
        repository=repository, classifier=classifier
    )
    query = RetrievalQuery(user_id=105, text="How sensitive should my aim be?")

    first = await service.retrieve(query, at=NOW)
    await asyncio.sleep(0)
    second = await service.retrieve(query, at=NOW + timedelta(seconds=1))

    assert first.hits[0].memory.memory_id == stored.memory_id
    assert second.hits[0].memory.memory_id == stored.memory_id
    assert first.route_source == "onnx"
    assert second.route_source == "alias"
    assert classifier.calls == 1
    assert len(repository) == 1


@pytest.mark.asyncio
async def test_public_knowledge_and_slang_use_deterministic_keys():
    repository = InMemoryMemoryRepository()
    repository.upsert_game_knowledge(
        StoredGameKnowledge(
            game_id="valorant",
            knowledge_id="knowledge-eco",
            category="游戏术语与黑话",
            subcategory="经济术语",
            title="经济局说明",
            content="队伍节省信用点的回合。",
            source="test",
            source_url="https://example.com/knowledge",
            confidence=0.95,
            importance=0.9,
            created_at=NOW,
            updated_at=NOW,
            tags=("eco", "经济局"),
        )
    )
    repository.upsert_game_slang(
        StoredGameSlang(
            game_id="valorant",
            slang_id="slang-eco",
            term="eco",
            meaning="节省经济的一局。",
            category="tactics",
            category_label="战术",
            confidence=0.95,
            importance=0.9,
            created_at=NOW,
            updated_at=NOW,
            chinese_name="经济局",
            tags=("eco", "经济局"),
        )
    )
    service = KeyedMemoryRetrievalService(repository=repository)

    result = await service.retrieve(
        RetrievalQuery(user_id=105, text="eco 是什么意思？", game_id="valorant"),
        at=NOW,
    )

    assert result.game_knowledge_hit.knowledge.knowledge_id == "knowledge-eco"
    assert result.game_slang_hit.slang.slang_id == "slang-eco"
    assert result.game_knowledge_hit.embedding_similarity is None
    assert result.game_slang_hit.rerank_score is None
    assert result.indexed_candidate_count == 2


@pytest.mark.asyncio
async def test_exact_slang_term_outranks_partial_term_matches():
    repository = InMemoryMemoryRepository()
    for slang_id, term, importance in (
        ("slang-exact", "wall bang", 0.5),
        ("slang-partial", "wall bang trick", 1.0),
    ):
        repository.upsert_game_slang(
            StoredGameSlang(
                game_id="valorant",
                slang_id=slang_id,
                term=term,
                meaning=term,
                category="mechanics",
                category_label="Mechanics",
                confidence=0.95,
                importance=importance,
                created_at=NOW,
                updated_at=NOW,
            )
        )
    service = KeyedMemoryRetrievalService(repository=repository)

    result = await service.retrieve(
        RetrievalQuery(user_id=105, text="wall bang", game_id="valorant"),
        at=NOW,
    )

    assert result.game_slang_hit.slang.slang_id == "slang-exact"
    assert result.game_slang_hit.match_type == "term"


@pytest.mark.asyncio
async def test_expired_exact_key_is_not_returned():
    repository = InMemoryMemoryRepository()
    repository.upsert(
        memory("preferred_role", value="expired"), now=NOW,
        expires_at=NOW + timedelta(seconds=1),
    )
    service = KeyedMemoryRetrievalService(repository=repository)

    result = await service.retrieve(
        RetrievalQuery(user_id=105, text="which role should I play?"),
        at=NOW + timedelta(seconds=1),
    )

    assert result.hits == ()
    assert result.context == ""


@pytest.mark.asyncio
async def test_named_participant_targets_only_that_teammate():
    repository = InMemoryMemoryRepository()
    bill = repository.upsert(
        memory(
            "game_coordination",
            scope=MemoryScope.TEAMMATE_GAME,
            value="hold B with Bill",
            game_id="valorant",
            teammate_id=250,
        ),
        now=NOW,
    )
    repository.upsert(
        memory(
            "game_coordination",
            scope=MemoryScope.TEAMMATE_GAME,
            value="rush A with Anna",
            game_id="valorant",
            teammate_id=251,
        ),
        now=NOW,
    )
    service = KeyedMemoryRetrievalService(repository=repository)

    result = await service.retrieve(
        RetrievalQuery(
            user_id=105,
            text="How should I coordinate with Bill this game?",
            game_id="valorant",
            teammate_ids=(250, 251),
            participants=(
                RetrievalParticipant(250, "bill", "Bill"),
                RetrievalParticipant(251, "anna", "Anna"),
            ),
        ),
        at=NOW,
    )

    assert [hit.memory.memory_id for hit in result.hits] == [bill.memory_id]


class StaticRetrievalService:
    def __init__(self, result):
        self.result = result
        self.calls = 0

    async def retrieve(self, query, *, at):
        self.calls += 1
        return self.result


@pytest.mark.asyncio
async def test_shadow_mode_returns_vector_result_and_records_comparison(monkeypatch):
    repository = InMemoryMemoryRepository()
    repository.upsert(memory("preferred_role", value="controller"), now=NOW)
    keyed_result = await KeyedMemoryRetrievalService(repository=repository).retrieve(
        RetrievalQuery(user_id=105, text="Which role should I play?"), at=NOW
    )
    vector_result = replace(
        keyed_result,
        retrieval_mode="vector",
        route_source="vector",
        stage_latency_ms=(("vector_total", 25.0),),
    )
    vector = StaticRetrievalService(vector_result)
    keyed = StaticRetrievalService(keyed_result)
    monkeypatch.setattr("scoped_memory.retrieval.keyed_service.random.random", lambda: 0)
    service = RetrievalModeService(
        mode="shadow", vector=vector, keyed=keyed, shadow_sample_rate=0.10
    )

    result = await service.retrieve(
        RetrievalQuery(user_id=105, text="Which role should I play?"), at=NOW
    )

    assert result.retrieval_mode == "shadow"
    assert result.hits == vector_result.hits
    assert vector.calls == 1
    assert keyed.calls == 1
    stages = dict(result.stage_latency_ms)
    assert stages["shadow_sampled"] == 1.0
    assert stages["shadow_agreement"] == 1.0
    assert stages["shadow_keyed_latency"] == keyed_result.latency_ms

    metrics = MetricsRegistry()
    metrics.observe_retrieval(result)
    rendered = metrics.render()
    assert 'scoped_memory_retrieval_mode_total{mode="shadow"} 1' in rendered
    assert 'stage="shadow_agreement"' in rendered
