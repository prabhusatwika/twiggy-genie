"""Database connectivity smoke test against the dedicated test database."""

from urllib.parse import urlparse

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import get_settings
from app.db.session import build_async_engine


@pytest.mark.asyncio
async def test_async_session_select_one() -> None:
    """Verify AsyncSession connects to twiggy_genie_test and never development DB."""
    settings = get_settings()
    test_url = settings.async_test_database_url
    parsed = urlparse(test_url)
    assert parsed.path.lstrip("/") == "twiggy_genie_test"

    test_engine = build_async_engine(test_url)
    session_factory = async_sessionmaker(
        bind=test_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    try:
        async with session_factory() as session:
            result = await session.execute(text("SELECT 1, current_database()"))
            row = result.one()
            assert row[0] == 1
            assert row[1] == "twiggy_genie_test"
    finally:
        await test_engine.dispose()
