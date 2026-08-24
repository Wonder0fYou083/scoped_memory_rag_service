from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any

import httpx

from scoped_memory.models import ConversationEvent, ConversationSession


class MemoryClientError(RuntimeError):
    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class MemoryClient:
    """Async client for the Scoped Memory REST API.

    The credential may be a master API key or a user-bound access token. User-bound
    tokens are preferred in agent applications because the server then derives the
    authoritative user ID from the token.
    """

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        timeout: float = 10.0,
        max_retries: int = 2,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not base_url.strip() or not api_key.strip():
            raise ValueError("base_url and api_key are required")
        if timeout <= 0 or max_retries < 0:
            raise ValueError("timeout must be positive and max_retries cannot be negative")
        self._max_retries = max_retries
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=httpx.Timeout(timeout),
            transport=transport,
        )

    async def __aenter__(self) -> "MemoryClient":
        return self

    async def __aexit__(self, *_args: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._client.aclose()

    async def add_session(self, session: ConversationSession) -> dict[str, Any]:
        return await self._request(
            "POST",
            "/v1/agent/sessions",
            json={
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
            },
        )

    async def append_event(self, event: ConversationEvent) -> dict[str, Any]:
        return await self._request(
            "POST",
            f"/v1/agent/sessions/{event.session_id}/events",
            params={"user_id": event.user_id},
            json={
                "event_id": event.event_id,
                "speaker": event.speaker.value,
                "content": event.content,
                "created_at": event.created_at.isoformat(),
                "speaker_ref": event.speaker_ref,
            },
        )

    async def add_turn(
        self,
        *,
        session_id: str,
        content: str,
        event_id: str,
        user_id: int | None = None,
        query: str | None = None,
        speaker: str = "user",
        speaker_ref: str | None = None,
        created_at: datetime | None = None,
        top_k: int = 5,
        semantic_top_n: int = 20,
        min_score: float = 0.35,
    ) -> dict[str, Any]:
        return await self._request(
            "POST",
            f"/v1/agent/sessions/{session_id}/turn",
            params={"user_id": user_id} if user_id is not None else None,
            json={
                "event_id": event_id,
                "speaker": speaker,
                "content": content,
                "created_at": created_at.isoformat() if created_at else None,
                "speaker_ref": speaker_ref,
                "query_text": query,
                "top_k": top_k,
                "semantic_top_n": semantic_top_n,
                "min_score": min_score,
            },
        )

    async def finalize_session(
        self,
        session_id: str,
        *,
        user_id: int | None = None,
        expires_at: datetime | None = None,
    ) -> dict[str, Any]:
        return await self._request(
            "POST",
            f"/v1/agent/sessions/{session_id}/finalize",
            params={"user_id": user_id} if user_id is not None else None,
            json={"expires_at": expires_at.isoformat() if expires_at else None},
        )

    async def retrieve(
        self,
        *,
        query: str,
        user_id: int | None = None,
        game_id: str | int | None = None,
        teammate_ids: list[int] | tuple[int, ...] = (),
        participants: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
        top_k: int = 5,
        semantic_top_n: int = 20,
        min_score: float = 0.35,
    ) -> dict[str, Any]:
        return await self._request(
            "POST",
            "/v1/memories/retrieve",
            json={
                "user_id": user_id,
                "text": query,
                "game_id": str(game_id) if game_id is not None else None,
                "teammate_ids": list(teammate_ids),
                "participants": list(participants),
                "top_k": top_k,
                "semantic_top_n": semantic_top_n,
                "min_score": min_score,
            },
        )

    async def health(self) -> dict[str, Any]:
        return await self._request("GET", "/health/ready", authenticated=False)

    async def delete_user_data(self, *, user_id: int | None = None) -> dict[str, Any]:
        return await self._request(
            "DELETE",
            "/v1/user-data",
            json={"confirmation": "DELETE ALL USER DATA", "user_id": user_id},
        )

    async def _request(
        self,
        method: str,
        path: str,
        *,
        authenticated: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        retryable_statuses = {429, 502, 503, 504}
        for attempt in range(self._max_retries + 1):
            try:
                headers = None if authenticated else {"Authorization": ""}
                response = await self._client.request(
                    method, path, headers=headers, **kwargs
                )
                if (
                    response.status_code not in retryable_statuses
                    or attempt == self._max_retries
                ):
                    break
            except (httpx.TimeoutException, httpx.TransportError) as error:
                if attempt == self._max_retries:
                    raise MemoryClientError(str(error)) from error
            await asyncio.sleep(min(0.1 * (2**attempt), 1.0))
        if response.is_error:
            raise MemoryClientError(
                self._error_message(response), status_code=response.status_code
            )
        payload = response.json()
        if not isinstance(payload, dict):
            raise MemoryClientError("memory service returned a non-object response")
        return payload

    @staticmethod
    def _error_message(response: httpx.Response) -> str:
        try:
            detail = response.json().get("detail")
        except (ValueError, AttributeError):
            detail = None
        return str(detail or f"memory service returned HTTP {response.status_code}")
