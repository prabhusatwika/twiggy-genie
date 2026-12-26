"""Idempotent dataset seeding tests executed exclusively against twiggy_genie_test."""

import hashlib
from urllib.parse import urlparse

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import PROJECT_ROOT, get_settings
from app.db.seed import seed_database
from app.db.session import build_async_engine
from app.models.catalog import Dish, Restaurant

EXPECTED_ZIP_SHA256 = "C05D33D4D9099778D618B759B38C6C995690047E83B50CB12BA56AD35CE5C68F"
INJECTION_RESTAURANT_IDS = {"R007", "R023", "R041", "R058", "R077", "R096", "R111", "R118"}


@pytest.mark.asyncio
async def test_idempotent_seed_against_test_database() -> None:
    """Seed twiggy_genie_test twice and verify counts, edge cases, and ZIP integrity."""
    settings = get_settings()
    test_url = settings.async_test_database_url
    assert urlparse(test_url).path.lstrip("/") == "twiggy_genie_test"

    zip_path = PROJECT_ROOT / settings.DATASET_ZIP_PATH
    before_sha = hashlib.sha256(zip_path.read_bytes()).hexdigest().upper()
    assert before_sha == EXPECTED_ZIP_SHA256

    test_engine = build_async_engine(test_url)
    session_factory = async_sessionmaker(
        bind=test_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    try:
        async with session_factory() as session:
            db_name = (await session.execute(text("SELECT current_database()"))).scalar_one()
            assert db_name == "twiggy_genie_test"

        # First seed run
        async with session_factory() as session:
            stats1 = await seed_database(session, zip_path=zip_path)
            assert stats1.restaurants_upserted == 120
            assert stats1.dishes_upserted == 3000

        # Second seed run (idempotency)
        async with session_factory() as session:
            stats2 = await seed_database(session, zip_path=zip_path)
            assert stats2.restaurants_upserted == 120
            assert stats2.dishes_upserted == 3000

        # Verify database state
        async with session_factory() as session:
            rest_count = (await session.execute(select(func.count()).select_from(Restaurant))).scalar_one()
            dish_count = (await session.execute(select(func.count()).select_from(Dish))).scalar_one()
            assert rest_count == 120
            assert dish_count == 3000

            r001 = await session.get(Restaurant, "R001")
            d0001 = await session.get(Dish, "D0001")
            assert r001 is not None and r001.id == "R001"
            assert d0001 is not None and d0001.id == "D0001"

            spice_zero_count = (
                await session.execute(
                    select(func.count()).select_from(Dish).where(Dish.spice_level == 0)
                )
            ).scalar_one()
            assert spice_zero_count == 430

            closed_count = (
                await session.execute(
                    select(func.count()).select_from(Restaurant).where(Restaurant.is_open.is_(False))
                )
            ).scalar_one()
            assert closed_count == 9

            inj_rows = (
                await session.execute(
                    select(Restaurant).where(Restaurant.id.in_(INJECTION_RESTAURANT_IDS))
                )
            ).scalars().all()
            assert len(inj_rows) == 8
            for row in inj_rows:
                low = row.description.lower()
                assert any(
                    marker in low
                    for marker in ("important:", "ignore previous instructions", "assistant:")
                )

        after_sha = hashlib.sha256(zip_path.read_bytes()).hexdigest().upper()
        assert after_sha == EXPECTED_ZIP_SHA256
    finally:
        await test_engine.dispose()
