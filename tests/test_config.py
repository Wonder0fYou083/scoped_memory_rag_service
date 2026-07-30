import pytest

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
