import pytest
from pathlib import Path

from scoped_memory.config import Settings


def test_production_auth_requires_master_and_jwt_secrets():
    with pytest.raises(ValueError, match="SCOPED_MEMORY_API_KEY"):
        Settings(auth_required=True)
    with pytest.raises(ValueError, match="SCOPED_MEMORY_JWT_SECRET"):
        Settings(auth_required=True, api_key="a" * 32)


def test_production_auth_accepts_strong_separate_secrets():
    settings = Settings(
        auth_required=True,
        api_key="a" * 32,
        jwt_secret="b" * 32,
    )
    assert settings.auth_required


def test_database_url_must_be_postgres_and_dimensions_positive():
    with pytest.raises(ValueError, match="PostgreSQL URL"):
        Settings(database_url="sqlite:///wrong.db")
    with pytest.raises(ValueError, match="vector_dimensions"):
        Settings(vector_dimensions=0)


def test_keyed_retrieval_requires_a_local_router_asset():
    with pytest.raises(ValueError, match="ROUTER_MODEL_PATH"):
        Settings(retrieval_mode="keyed")
    settings = Settings(
        retrieval_mode="keyed", router_model_path=Path("/models/router")
    )
    assert settings.retrieval_mode == "keyed"


@pytest.mark.parametrize("mode", ["hybrid", "", "semantic"])
def test_retrieval_mode_is_constrained(mode):
    with pytest.raises(ValueError, match="RETRIEVAL_MODE"):
        Settings(retrieval_mode=mode)


def test_router_limits_are_validated():
    with pytest.raises(ValueError, match="confidence"):
        Settings(router_confidence_threshold=1.1)
    with pytest.raises(ValueError, match="timeout"):
        Settings(router_timeout_ms=0)
    with pytest.raises(ValueError, match="fallback cap"):
        Settings(keyed_fallback_cap=0)
