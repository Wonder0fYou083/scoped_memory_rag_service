from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    normalized = value.strip().casefold()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean")


@dataclass(slots=True, frozen=True)
class Settings:
    database_path: Path = Path("data/scoped_memory.sqlite3")
    database_url: str | None = None
    vector_dimensions: int = 1024
    offline: bool = False
    api_key: str | None = None
    retrieval_half_life_days: float = 30.0
    anger_threshold: float = 0.20
    allow_reranker_fallback: bool = True
    auth_required: bool = False
    jwt_secret: str | None = None
    jwt_issuer: str = "scoped-memory-rag"
    jwt_audience: str = "voice-agent"
    requests_per_minute: int = 600
    log_level: str = "INFO"
    retrieval_mode: str = "shadow"
    router_model_path: Path | None = None
    router_confidence_threshold: float = 0.85
    router_timeout_ms: float = 100.0
    keyed_fallback_cap: int = 5
    shadow_sample_rate: float = 0.10

    def __post_init__(self) -> None:
        if self.retrieval_half_life_days <= 0:
            raise ValueError("retrieval_half_life_days must be positive")
        if not 0 <= self.anger_threshold <= 1:
            raise ValueError("anger_threshold must be within [0, 1]")
        if self.api_key is not None and not self.api_key.strip():
            raise ValueError("api_key cannot be empty")
        if self.requests_per_minute <= 0:
            raise ValueError("requests_per_minute must be positive")
        if self.database_url is not None and not self.database_url.startswith(
            ("postgresql://", "postgres://")
        ):
            raise ValueError("SCOPED_MEMORY_DATABASE_URL must be a PostgreSQL URL")
        if self.vector_dimensions <= 0:
            raise ValueError("vector_dimensions must be positive")
        if self.auth_required and not self.api_key:
            raise ValueError("SCOPED_MEMORY_API_KEY is required")
        if self.auth_required and self.api_key and len(self.api_key) < 32:
            raise ValueError("SCOPED_MEMORY_API_KEY must be at least 32 characters")
        if self.auth_required and not self.jwt_secret:
            raise ValueError("SCOPED_MEMORY_JWT_SECRET is required")
        if self.jwt_secret is not None and len(self.jwt_secret) < 32:
            raise ValueError("SCOPED_MEMORY_JWT_SECRET must be at least 32 characters")
        if self.retrieval_mode not in {"vector", "shadow", "keyed"}:
            raise ValueError("SCOPED_MEMORY_RETRIEVAL_MODE must be vector, shadow, or keyed")
        if self.retrieval_mode == "keyed" and self.router_model_path is None:
            raise ValueError("SCOPED_MEMORY_ROUTER_MODEL_PATH is required in keyed mode")
        if not 0 <= self.router_confidence_threshold <= 1:
            raise ValueError("router confidence threshold must be within [0, 1]")
        if self.router_timeout_ms <= 0:
            raise ValueError("router timeout must be positive")
        if self.keyed_fallback_cap <= 0:
            raise ValueError("keyed fallback cap must be positive")
        if not 0 <= self.shadow_sample_rate <= 1:
            raise ValueError("shadow sample rate must be within [0, 1]")

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            database_path=Path(
                os.environ.get(
                    "SCOPED_MEMORY_DATABASE", "data/scoped_memory.sqlite3"
                )
            ),
            database_url=os.environ.get("SCOPED_MEMORY_DATABASE_URL") or None,
            vector_dimensions=int(
                os.environ.get("DASHSCOPE_EMBEDDING_DIMENSIONS", "1024")
            ),
            offline=_env_bool("SCOPED_MEMORY_OFFLINE"),
            api_key=os.environ.get("SCOPED_MEMORY_API_KEY") or None,
            retrieval_half_life_days=float(
                os.environ.get("SCOPED_MEMORY_HALF_LIFE_DAYS", "30")
            ),
            anger_threshold=float(
                os.environ.get("SCOPED_MEMORY_ANGER_THRESHOLD", "0.20")
            ),
            allow_reranker_fallback=_env_bool(
                "SCOPED_MEMORY_ALLOW_RERANK_FALLBACK", True
            ),
            auth_required=_env_bool("SCOPED_MEMORY_AUTH_REQUIRED", True),
            jwt_secret=os.environ.get("SCOPED_MEMORY_JWT_SECRET") or None,
            jwt_issuer=os.environ.get(
                "SCOPED_MEMORY_JWT_ISSUER", "scoped-memory-rag"
            ),
            jwt_audience=os.environ.get(
                "SCOPED_MEMORY_JWT_AUDIENCE", "voice-agent"
            ),
            requests_per_minute=int(
                os.environ.get("SCOPED_MEMORY_REQUESTS_PER_MINUTE", "600")
            ),
            log_level=os.environ.get("SCOPED_MEMORY_LOG_LEVEL", "INFO"),
            retrieval_mode=os.environ.get(
                "SCOPED_MEMORY_RETRIEVAL_MODE", "shadow"
            ).strip().casefold(),
            router_model_path=(
                Path(os.environ["SCOPED_MEMORY_ROUTER_MODEL_PATH"])
                if os.environ.get("SCOPED_MEMORY_ROUTER_MODEL_PATH")
                else None
            ),
            router_confidence_threshold=float(
                os.environ.get("SCOPED_MEMORY_ROUTER_CONFIDENCE", "0.85")
            ),
            router_timeout_ms=float(
                os.environ.get("SCOPED_MEMORY_ROUTER_TIMEOUT_MS", "100")
            ),
            keyed_fallback_cap=int(
                os.environ.get("SCOPED_MEMORY_KEYED_FALLBACK_CAP", "5")
            ),
            shadow_sample_rate=float(
                os.environ.get("SCOPED_MEMORY_SHADOW_SAMPLE_RATE", "0.10")
            ),
        )
