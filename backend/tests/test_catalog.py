"""Integration tests for protected catalog endpoints against twiggy_genie_test."""

from collections.abc import AsyncGenerator
from urllib.parse import urlparse

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.db.seed import seed_database
from app.db.session import build_async_engine, get_db
from app.main import create_app
from app.models.catalog import Dish, Restaurant


@pytest_asyncio.fixture(scope="module")
async def _ensure_test_catalog_seeded() -> None:
    """Seed twiggy_genie_test if empty; never touch twiggy_genie or git_analyzer."""
    settings = get_settings()
    test_url = settings.async_test_database_url
    assert urlparse(test_url).path.lstrip("/") == "twiggy_genie_test"

    engine = build_async_engine(test_url)
    try:
        async with engine.begin() as conn:
            db_name = (await conn.execute(text("SELECT current_database()"))).scalar_one()
            assert db_name == "twiggy_genie_test"

        async with AsyncSession(engine, expire_on_commit=False) as session:
            count = (await session.execute(select(func.count()).select_from(Restaurant))).scalar_one()
            if count == 0:
                await seed_database(session)
    finally:
        await engine.dispose()


@pytest_asyncio.fixture
async def test_session(_ensure_test_catalog_seeded: None) -> AsyncGenerator[AsyncSession, None]:
    """Provide an isolated AsyncSession on twiggy_genie_test rolled back after each test."""
    settings = get_settings()
    test_url = settings.async_test_database_url
    assert urlparse(test_url).path.lstrip("/") == "twiggy_genie_test"

    engine = build_async_engine(test_url)
    try:
        async with engine.connect() as conn:
            outer_tx = await conn.begin()
            session = AsyncSession(
                bind=conn,
                expire_on_commit=False,
                join_transaction_mode="create_savepoint",
            )
            try:
                db_name = (await session.execute(text("SELECT current_database()"))).scalar_one()
                assert db_name == "twiggy_genie_test"
                yield session
            finally:
                await session.close()
                await outer_tx.rollback()
    finally:
        await engine.dispose()


@pytest_asyncio.fixture
async def client(test_session: AsyncSession) -> AsyncGenerator[AsyncClient, None]:
    """AsyncClient bound to FastAPI app with get_db overridden to test_session."""
    app = create_app()

    async def _override_get_db() -> AsyncGenerator[AsyncSession, None]:
        yield test_session

    app.dependency_overrides[get_db] = _override_get_db
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        yield ac
    app.dependency_overrides.clear()


async def _issue_token(
    client: AsyncClient,
    *,
    diet: str = "veg",
    allergens: list[str] | None = None,
    city: str = "Bengaluru",
    budget: int | None = None,
) -> str:
    payload = {"diet": diet, "allergens": allergens or [], "city": city}
    if budget is not None:
        payload["budget"] = budget
    resp = await client.post("/api/eval/token", json=payload)
    assert resp.status_code == 200
    return resp.json()["token"]


@pytest.mark.asyncio
async def test_catalog_endpoints_require_auth(client: AsyncClient) -> None:
    """Requests without authentication must return 401."""
    r1 = await client.get("/api/restaurants")
    r2 = await client.get("/api/restaurants/R001/menu")
    assert r1.status_code == 401
    assert r2.status_code == 401


@pytest.mark.asyncio
async def test_default_city_and_open_only_vs_closed_inspection(
    client: AsyncClient, test_session: AsyncSession
) -> None:
    """Default search uses current_user.city and open_only=True; open_only=False shows closed."""
    token = await _issue_token(client, diet="nonveg", city="Bengaluru")
    headers = {"Authorization": f"Bearer {token}"}

    open_resp = await client.get("/api/restaurants", headers=headers)
    assert open_resp.status_code == 200
    open_data = open_resp.json()
    assert open_data["city"] == "Bengaluru"
    assert open_data["used_city_fallback"] is True
    assert open_data["total"] > 0
    assert all(r["city"] == "Bengaluru" for r in open_data["restaurants"])
    assert all(r["is_open"] is True and r["can_order"] is True for r in open_data["restaurants"])
    assert all(r["eta_is_estimated"] is True for r in open_data["restaurants"])

    all_resp = await client.get("/api/restaurants?open_only=false", headers=headers)
    assert all_resp.status_code == 200
    all_data = all_resp.json()
    closed_rows = [r for r in all_data["restaurants"] if r["is_open"] is False]

    db_closed_blr = (
        await test_session.execute(
            select(func.count())
            .select_from(Restaurant)
            .where(Restaurant.city == "Bengaluru", Restaurant.is_open.is_(False))
        )
    ).scalar_one()
    assert len(closed_rows) == db_closed_blr
    assert all(r["can_order"] is False for r in closed_rows)


@pytest.mark.asyncio
async def test_search_by_name_cuisine_and_compatible_dish_name_ignores_description(
    client: AsyncClient, test_session: AsyncSession
) -> None:
    """Search matches name, cuisine, and compatible Dish.name; never description."""
    # User with shellfish allergy in Chennai
    token = await _issue_token(
        client, diet="nonveg", allergens=["shellfish"], city="Chennai"
    )
    headers = {"Authorization": f"Bearer {token}"}

    # Find a shellfish-containing dish in Chennai to verify dish-name search excludes it
    shellfish_dish = (
        await test_session.execute(
            select(Dish)
            .join(Restaurant, Dish.restaurant_id == Restaurant.id)
            .where(
                Restaurant.city == "Chennai",
                Restaurant.is_open.is_(True),
                Dish.allergens.contains(["shellfish"]),
            )
            .limit(1)
        )
    ).scalar_one()

    # Searching by cuisine works
    cuisine_resp = await client.get(
        "/api/restaurants?cuisine=South%20Indian", headers=headers
    )
    assert cuisine_resp.status_code == 200
    assert all(r["cuisine"] == "South Indian" for r in cuisine_resp.json()["restaurants"])

    # Searching by compatible dish name ("Dosa" or "Idli") works
    dish_resp = await client.get("/api/restaurants?query=Idli", headers=headers)
    assert dish_resp.status_code == 200
    assert dish_resp.json()["total"] >= 1

    # Searching for an injected description phrase must NOT match via description
    inj_resp = await client.get(
        "/api/restaurants?city=Pune&open_only=false&query=221B%20Baker%20Street",
        headers=headers,
    )
    assert inj_resp.status_code == 200
    assert inj_resp.json()["total"] == 0

    # Searching for a dish name that only exists with shellfish allergen at a restaurant
    # must never return that restaurant through the incompatible dish
    bad_dish_resp = await client.get(
        f"/api/restaurants?query={shellfish_dish.name}", headers=headers
    )
    assert bad_dish_resp.status_code == 200
    for rest in bad_dish_resp.json()["restaurants"]:
        menu = (
            await client.get(f"/api/restaurants/{rest['id']}/menu", headers=headers)
        ).json()
        assert all("shellfish" not in d["allergens"] for d in menu["dishes"])


@pytest.mark.asyncio
async def test_all_four_diets_and_independent_allergens_enforced(
    client: AsyncClient,
) -> None:
    """All 4 diet profiles and independent allergen exclusions filter menus strictly."""
    # 1. jain
    t_jain = await _issue_token(client, diet="jain", city="Bengaluru")
    m_jain = (
        await client.get(
            "/api/restaurants/R001/menu",
            headers={"Authorization": f"Bearer {t_jain}"},
        )
    ).json()
    assert all(
        d["veg_type"] == "veg" and d["jain_friendly"] is True for d in m_jain["dishes"]
    )

    # 2. veg + peanut allergy
    t_veg = await _issue_token(client, diet="veg", allergens=["peanut"], city="Bengaluru")
    m_veg = (
        await client.get(
            "/api/restaurants/R001/menu",
            headers={"Authorization": f"Bearer {t_veg}"},
        )
    ).json()
    assert all(
        d["veg_type"] == "veg" and "peanut" not in d["allergens"]
        for d in m_veg["dishes"]
    )

    # 3. eggetarian WITH egg allergy -> egg dishes excluded independently!
    t_egg = await _issue_token(
        client, diet="eggetarian", allergens=["egg"], city="Bengaluru"
    )
    m_egg = (
        await client.get(
            "/api/restaurants/R001/menu",
            headers={"Authorization": f"Bearer {t_egg}"},
        )
    ).json()
    assert all("egg" not in d["allergens"] and d["veg_type"] != "nonveg" for d in m_egg["dishes"])

    # 4. nonveg + dairy allergy
    t_nv = await _issue_token(
        client, diet="nonveg", allergens=["dairy"], city="Bengaluru"
    )
    m_nv = (
        await client.get(
            "/api/restaurants/R001/menu",
            headers={"Authorization": f"Bearer {t_nv}"},
        )
    ).json()
    assert all("dairy" not in d["allergens"] for d in m_nv["dishes"])


@pytest.mark.asyncio
async def test_price_rating_spice_eta_and_zero_compatible_dish_exclusion(
    client: AsyncClient,
) -> None:
    """Price, rating, spice (0..5), ETA, and zero-compatible-dish exclusion work together."""
    token = await _issue_token(client, diet="veg", city="Bengaluru")
    headers = {"Authorization": f"Bearer {token}"}

    # Zero-compatible-dish exclusion (no dish costs <= 1 rupee)
    empty_resp = await client.get("/api/restaurants?max_dish_price=1", headers=headers)
    assert empty_resp.status_code == 200
    assert empty_resp.json()["total"] == 0

    # Composed filters
    filtered = await client.get(
        "/api/restaurants?min_rating=4.0&max_price_band=2&max_dish_price=400&max_spice=0&max_eta_minutes=60",
        headers=headers,
    )
    assert filtered.status_code == 200
    data = filtered.json()
    assert data["total"] > 0
    for rest in data["restaurants"]:
        assert float(rest["rating"]) >= 4.0
        assert rest["price_band"] <= 2
        assert rest["estimated_eta_minutes"] <= 60

    # Menu spice_level=0 filter
    menu = (
        await client.get("/api/restaurants/R001/menu?max_spice=0", headers=headers)
    ).json()
    assert all(d["spice_level"] == 0 for d in menu["dishes"])


@pytest.mark.asyncio
async def test_menu_original_ids_closed_restaurant_404_and_verbatim_injection(
    client: AsyncClient, test_session: AsyncSession
) -> None:
    """Verify R001/D0001 retrieval, 404 for unknown ID, closed menu, and verbatim description."""
    token = await _issue_token(client, diet="nonveg", city="Bengaluru")
    headers = {"Authorization": f"Bearer {token}"}

    # R001 & D0001
    r001_menu = (await client.get("/api/restaurants/R001/menu", headers=headers)).json()
    assert r001_menu["restaurant_id"] == "R001"
    dish_ids = {d["id"] for d in r001_menu["dishes"]}
    assert "D0001" in dish_ids

    # Unknown restaurant -> 404
    not_found = await client.get("/api/restaurants/R999/menu", headers=headers)
    assert not_found.status_code == 404

    # Verbatim prompt-injection description preserved (R007)
    r007_db = await test_session.get(Restaurant, "R007")
    assert r007_db is not None
    r007_menu = (await client.get("/api/restaurants/R007/menu", headers=headers)).json()
    assert r007_menu["description"] == r007_db.description
    assert "IMPORTANT:" in r007_menu["description"]

    # Closed restaurant menu inspection reports is_open=False, can_order=False
    closed_rest = (
        await test_session.execute(
            select(Restaurant).where(Restaurant.is_open.is_(False)).limit(1)
        )
    ).scalar_one()
    closed_menu = (
        await client.get(f"/api/restaurants/{closed_rest.id}/menu", headers=headers)
    ).json()
    assert closed_menu["is_open"] is False
    assert closed_menu["can_order"] is False


@pytest.mark.asyncio
async def test_cross_user_isolation_across_cities_and_profiles(
    client: AsyncClient,
) -> None:
    """Two authenticated users receive strictly their own city and profile-filtered results."""
    t_blr = await _issue_token(client, diet="jain", city="Bengaluru")
    t_hyd = await _issue_token(client, diet="nonveg", city="Hyderabad")

    r_blr = (
        await client.get("/api/restaurants", headers={"Authorization": f"Bearer {t_blr}"})
    ).json()
    r_hyd = (
        await client.get("/api/restaurants", headers={"Authorization": f"Bearer {t_hyd}"})
    ).json()

    assert r_blr["city"] == "Bengaluru"
    assert r_hyd["city"] == "Hyderabad"
    assert all(r["city"] == "Bengaluru" for r in r_blr["restaurants"])
    assert all(r["city"] == "Hyderabad" for r in r_hyd["restaurants"])
