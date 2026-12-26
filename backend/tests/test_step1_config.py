"""Offline validation tests for Step 1 configuration and lazy session setup."""

import asyncio
import importlib
import sys

import pytest
from pydantic import ValidationError

from app.core.config import Settings


def test_missing_required_env_fails_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    """Settings must fail when required production secrets or DATABASE_URL are missing."""
    for key in ("DATABASE_URL", "JWT_SECRET_KEY", "EVAL_API_SECRET"):
        monkeypatch.delenv(key, raising=False)
        monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://u:p@localhost:5432/twiggy_genie")
        monkeypatch.setenv("JWT_SECRET_KEY", "valid-jwt-secret")
        monkeypatch.setenv("EVAL_API_SECRET", "valid-eval-secret")
        monkeypatch.delenv(key, raising=False)

        with pytest.raises(ValidationError):
            Settings(_env_file=None)


def test_settings_allows_missing_test_database_url_and_validates_on_access(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Production startup succeeds without TEST_DATABASE_URL, while test URL access fails fast."""
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://u:p@localhost:5432/twiggy_genie")
    monkeypatch.setenv("JWT_SECRET_KEY", "valid-jwt-secret")
    monkeypatch.setenv("EVAL_API_SECRET", "valid-eval-secret")
    monkeypatch.delenv("TEST_DATABASE_URL", raising=False)

    settings = Settings(_env_file=None)
    assert settings.TEST_DATABASE_URL is None
    with pytest.raises(ValueError, match="TEST_DATABASE_URL must be configured"):
        _ = settings.async_test_database_url

    monkeypatch.setenv("TEST_DATABASE_URL", "   ")
    settings_empty = Settings(_env_file=None)
    assert settings_empty.TEST_DATABASE_URL is None
    with pytest.raises(ValueError, match="TEST_DATABASE_URL must be configured"):
        _ = settings_empty.async_test_database_url


def test_invalid_test_database_name_rejected_and_valid_url_normalized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """async_test_database_url rejects non-test DB names and normalizes valid postgresql:// URLs."""
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://u:p@localhost:5432/twiggy_genie")
    monkeypatch.setenv("JWT_SECRET_KEY", "valid-jwt-secret")
    monkeypatch.setenv("EVAL_API_SECRET", "valid-eval-secret")

    monkeypatch.setenv("TEST_DATABASE_URL", "postgresql+psycopg://u:p@localhost:5432/staging_db")
    bad_settings = Settings(_env_file=None)
    with pytest.raises(ValueError, match="dedicated test database"):
        _ = bad_settings.async_test_database_url

    monkeypatch.setenv("TEST_DATABASE_URL", "postgresql://u:p@localhost:5432/twiggy_genie_test")
    ok_settings = Settings(_env_file=None)
    assert ok_settings.async_test_database_url == "postgresql+psycopg://u:p@localhost:5432/twiggy_genie_test"


def test_placeholder_values_rejected_without_leaking_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Placeholder CHANGE_ME values must fail validation without exposing values."""
    secret_marker = "CHANGE_ME_SUPER_SECRET_MARKER"
    monkeypatch.setenv("DATABASE_URL", f"postgresql+psycopg://u:{secret_marker}@localhost:5432/twiggy_genie")
    monkeypatch.setenv("TEST_DATABASE_URL", "postgresql+psycopg://u:ok@localhost:5432/twiggy_genie_test")
    monkeypatch.setenv("JWT_SECRET_KEY", "valid-jwt-secret")
    monkeypatch.setenv("EVAL_API_SECRET", "valid-eval-secret")

    with pytest.raises(ValidationError) as exc_info:
        Settings(_env_file=None)
    assert secret_marker not in str(exc_info.value)


def test_test_database_cannot_match_dev_database(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """async_test_database_url must reject pointing to the development database."""
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://u:p@localhost:5432/twiggy_genie")
    monkeypatch.setenv("TEST_DATABASE_URL", "postgresql+psycopg://u:p@localhost:5432/twiggy_genie")
    monkeypatch.setenv("JWT_SECRET_KEY", "valid-jwt-secret")
    monkeypatch.setenv("EVAL_API_SECRET", "valid-eval-secret")

    settings = Settings(_env_file=None)
    with pytest.raises(ValueError, match="dedicated test database"):
        _ = settings.async_test_database_url


def test_session_import_is_lazy_and_does_not_mutate_loop_policy() -> None:
    """Importing app.db.session must not create an engine or change event-loop policy."""
    import app.db.session as session_mod

    before_policy = asyncio.get_event_loop_policy()
    reloaded = importlib.reload(session_mod)
    after_policy = asyncio.get_event_loop_policy()

    assert reloaded.get_engine.cache_info().currsize == 0
    assert reloaded.get_sessionmaker.cache_info().currsize == 0
    assert type(before_policy) is type(after_policy)
    if sys.platform == "win32":
        assert isinstance(after_policy, asyncio.WindowsSelectorEventLoopPolicy)
