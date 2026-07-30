import httpx
import pytest

from scoped_memory.client import MemoryClient, MemoryClientError


@pytest.mark.asyncio
async def test_client_retries_transient_statuses():
    attempts = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            return httpx.Response(503, json={"detail": "temporarily unavailable"})
        return httpx.Response(200, json={"status": "ready"})

    async with MemoryClient(
        base_url="http://memory.test",
        api_key="secret",
        max_retries=2,
        transport=httpx.MockTransport(handler),
    ) as client:
        assert await client.health() == {"status": "ready"}
    assert attempts == 3


@pytest.mark.asyncio
async def test_client_surfaces_non_retryable_api_errors():
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, json={"detail": "token is bound to another user"})

    async with MemoryClient(
        base_url="http://memory.test",
        api_key="secret",
        transport=httpx.MockTransport(handler),
    ) as client:
        with pytest.raises(MemoryClientError) as captured:
            await client.retrieve(query="secret", user_id=999)
    assert captured.value.status_code == 403
