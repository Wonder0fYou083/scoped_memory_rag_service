import pytest

from scoped_memory.policies.canonicalization import RuleBasedCanonicalizer
from scoped_memory.models import MemoryCandidate, MemoryScope
from scoped_memory.reranking.qwen import QwenReranker


class FakeQwenClient:
    def __init__(self):
        self.path = None
        self.body = None

    async def post(self, path, *, body, cast_to):
        self.path = path
        self.body = body
        return {
            "results": [
                {"index": 1, "relevance_score": 0.2},
                {"index": 0, "relevance_score": 0.9},
            ]
        }


class EvilQwenClient:
    async def post(self, path, *, body, cast_to):
        return {"results": [{"index": 0, "relevance_score": float("nan")}]}


@pytest.mark.asyncio
async def test_qwen_reranker_uses_supported_model_and_restores_input_order():
    client = FakeQwenClient()
    reranker = QwenReranker(client=client)
    scores = await reranker.score("sniper", ["sniper role", "cooking"])
    assert scores == [0.9, 0.2]
    assert client.path == "/reranks"
    assert client.body["model"] == "qwen3-rerank"


def test_equivalent_memory_values_are_canonicalized():
    item = MemoryCandidate(
        user_id=105,
        scope=MemoryScope.USER_GLOBAL,
        slot=" Preferred Role ",
        value="Sniper Rifle",
        content="User prefers sniping.",
        confidence=0.9,
        importance=0.8,
    )
    canonical = RuleBasedCanonicalizer().canonicalize(item)
    assert canonical.slot == "preferred_role"
    assert canonical.value == "sniper"


@pytest.mark.asyncio
async def test_qwen_reranker_rejects_nonfinite_scores():
    with pytest.raises(RuntimeError, match="invalid score"):
        await QwenReranker(client=EvilQwenClient()).score("q", ["document"])


def test_qwen_reranker_uses_its_own_api_base(monkeypatch):
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-key")
    monkeypatch.setenv(
        "DASHSCOPE_BASE_URL", "https://embedding.invalid/compatible-mode/v1"
    )
    monkeypatch.setenv(
        "DASHSCOPE_RERANK_BASE_URL", "https://rerank.invalid/compatible-api/v1"
    )

    reranker = QwenReranker.from_env()

    assert str(reranker._client.base_url) == (  # noqa: SLF001
        "https://rerank.invalid/compatible-api/v1/"
    )
