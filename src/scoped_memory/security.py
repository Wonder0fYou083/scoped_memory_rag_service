from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import jwt


class AuthenticationError(ValueError):
    pass


@dataclass(slots=True, frozen=True)
class AuthContext:
    user_id: int | None
    scopes: frozenset[str]
    principal: str

    def has_scope(self, scope: str) -> bool:
        return scope in self.scopes or "memory:admin" in self.scopes


class TokenService:
    def __init__(
        self,
        *,
        secret: str,
        issuer: str = "scoped-memory-rag",
        audience: str = "voice-agent",
    ) -> None:
        if len(secret) < 32:
            raise ValueError("SCOPED_MEMORY_JWT_SECRET must be at least 32 characters")
        if not issuer.strip() or not audience.strip():
            raise ValueError("JWT issuer and audience cannot be empty")
        self._secret = secret
        self._issuer = issuer
        self._audience = audience

    def issue(
        self,
        *,
        user_id: int,
        scopes: tuple[str, ...] = ("memory:read", "memory:write"),
        ttl_seconds: int = 900,
        now: datetime | None = None,
    ) -> str:
        if user_id <= 0:
            raise ValueError("user_id must be positive")
        if not 60 <= ttl_seconds <= 86_400:
            raise ValueError("ttl_seconds must be within [60, 86400]")
        issued_at = now or datetime.now(timezone.utc)
        payload = {
            "iss": self._issuer,
            "aud": self._audience,
            "sub": str(user_id),
            "iat": issued_at,
            "nbf": issued_at,
            "exp": issued_at + timedelta(seconds=ttl_seconds),
            "scope": " ".join(sorted(set(scopes))),
        }
        return jwt.encode(payload, self._secret, algorithm="HS256")

    def verify(self, token: str) -> AuthContext:
        try:
            payload: dict[str, Any] = jwt.decode(
                token,
                self._secret,
                algorithms=["HS256"],
                issuer=self._issuer,
                audience=self._audience,
                options={"require": ["exp", "iat", "nbf", "sub", "scope"]},
            )
        except jwt.PyJWTError as error:
            raise AuthenticationError("invalid or expired access token") from error
        try:
            user_id = int(payload["sub"])
        except (TypeError, ValueError) as error:
            raise AuthenticationError("token subject must be a positive user ID") from error
        if user_id <= 0:
            raise AuthenticationError("token subject must be a positive user ID")
        raw_scopes = payload.get("scope")
        if not isinstance(raw_scopes, str):
            raise AuthenticationError("token scope is invalid")
        scopes = frozenset(raw_scopes.split())
        return AuthContext(
            user_id=user_id,
            scopes=scopes,
            principal=f"user:{user_id}",
        )
