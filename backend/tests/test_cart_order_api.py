"""Integration tests for protected Cart & Order REST endpoints on twiggy_genie_test."""

import uuid
from collections.abc import AsyncGenerator
from datetime import UTC, datetime, timedelta
from urllib.parse import urlparse

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.constants import OrderStatus
from app.db.seed import seed_database
from app.db.session import build_async_engine, get_db
from app.main import create_app
from app.models.catalog import Dish, Restaurant
from app.models.order import OrderPreview
from app.services.order_service import advance_order_status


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
    client: AsyncClient, *, diet: str = "nonveg", city: str = "Bengaluru"
) -> str:
    resp = await client.post(
        "/api/eval/token", json={"diet": diet, "allergens": [], "city": city}
    )
    assert resp.status_code == 200
    return resp.json()["token"]


@pytest.mark.asyncio
async def test_all_cart_and_order_endpoints_require_auth(client: AsyncClient) -> None:
    """All 10 cart and order endpoints must reject unauthenticated requests with 401."""
    oid = str(uuid.uuid4())
    responses = [
        await client.get("/api/cart"),
        await client.post("/api/cart/items", json={"dish_id": "D0001", "quantity": 1}),
        await client.patch("/api/cart/items/D0001", json={"quantity": 2}),
        await client.delete("/api/cart/items/D0001"),
        await client.delete("/api/cart"),
        await client.post("/api/orders/preview", json={"delivery_address": "1 MG Road"}),
        await client.post("/api/orders", json={"confirmation_id": oid}),
        await client.get("/api/orders"),
        await client.get(f"/api/orders/{oid}"),
        await client.post(f"/api/orders/{oid}/cancel"),
    ]
    assert all(r.status_code == 401 for r in responses)


@pytest.mark.asyncio
async def test_cart_api_crud_conflict_and_replace(
    client: AsyncClient, test_session: AsyncSession
) -> None:
    """Verify cart GET/POST/PATCH/DELETE, 409 single-restaurant conflict, and replace_cart."""
    token = await _issue_token(client)
    headers = {"Authorization": f"Bearer {token}"}

    # Empty cart
    r_empty = await client.get("/api/cart", headers=headers)
    assert r_empty.status_code == 200
    assert r_empty.json()["items"] == []

    # Add D0001 (R001)
    r_add = await client.post(
        "/api/cart/items", json={"dish_id": "D0001", "quantity": 1}, headers=headers
    )
    assert r_add.status_code == 200
    assert r_add.json()["restaurant_id"] == "R001"
    assert r_add.json()["item_count"] == 1

    # Patch quantity
    r_patch = await client.patch(
        "/api/cart/items/D0001", json={"quantity": 3}, headers=headers
    )
    assert r_patch.status_code == 200
    assert r_patch.json()["item_count"] == 3

    # Different open restaurant -> 409
    other_dish = (
        await test_session.execute(
            select(Dish)
            .join(Restaurant, Dish.restaurant_id == Restaurant.id)
            .where(Restaurant.is_open.is_(True), Dish.restaurant_id != "R001")
            .limit(1)
        )
    ).scalar_one()
    r_conflict = await client.post(
        "/api/cart/items",
        json={"dish_id": other_dish.id, "quantity": 1},
        headers=headers,
    )
    assert r_conflict.status_code == 409

    # Explicit replace_cart=true succeeds
    r_replace = await client.post(
        "/api/cart/items",
        json={"dish_id": other_dish.id, "quantity": 1, "replace_cart": True},
        headers=headers,
    )
    assert r_replace.status_code == 200
    assert r_replace.json()["restaurant_id"] == other_dish.restaurant_id

    # Delete item & clear cart
    r_del_item = await client.delete(f"/api/cart/items/{other_dish.id}", headers=headers)
    assert r_del_item.status_code == 200
    assert r_del_item.json()["items"] == []

    await client.post("/api/cart/items", json={"dish_id": "D0001", "quantity": 1}, headers=headers)
    r_clear = await client.delete("/api/cart", headers=headers)
    assert r_clear.status_code == 200
    assert r_clear.json()["items"] == []


@pytest.mark.asyncio
async def test_order_api_preview_place_replay_expiry_invalidation_and_isolation(
    client: AsyncClient, test_session: AsyncSession
) -> None:
    """Verify preview, 201 placement, replay 409, expiry 400, cart invalidation 409, and isolation."""
    t_a = await _issue_token(client)
    t_b = await _issue_token(client)
    h_a = {"Authorization": f"Bearer {t_a}"}
    h_b = {"Authorization": f"Bearer {t_b}"}

    await client.post("/api/cart/items", json={"dish_id": "D0001", "quantity": 1}, headers=h_a)

    # Preview without address fails 400
    r_no_addr = await client.post("/api/orders/preview", json={}, headers=h_a)
    assert r_no_addr.status_code == 400

    # Valid preview
    p1 = (
        await client.post(
            "/api/orders/preview", json={"delivery_address": "10 MG Road"}, headers=h_a
        )
    ).json()

    # Cross-user B cannot use A's confirmation_id -> 404
    r_cross = await client.post(
        "/api/orders", json={"confirmation_id": p1["confirmation_id"]}, headers=h_b
    )
    assert r_cross.status_code == 404

    # Cart mutation invalidates preview -> 409
    await client.post("/api/cart/items", json={"dish_id": "D0001", "quantity": 1}, headers=h_a)
    r_stale = await client.post(
        "/api/orders", json={"confirmation_id": p1["confirmation_id"]}, headers=h_a
    )
    assert r_stale.status_code == 409

    # Expired preview -> 400
    p2 = (
        await client.post(
            "/api/orders/preview", json={"delivery_address": "10 MG Road"}, headers=h_a
        )
    ).json()
    prev_row = await test_session.get(OrderPreview, uuid.UUID(p2["confirmation_id"]))
    assert prev_row is not None
    prev_row.expires_at = datetime.now(UTC) - timedelta(seconds=1)
    await test_session.flush()
    r_exp = await client.post(
        "/api/orders", json={"confirmation_id": p2["confirmation_id"]}, headers=h_a
    )
    assert r_exp.status_code == 400

    # Fresh preview + place -> 201, replay -> 409
    p3 = (
        await client.post(
            "/api/orders/preview", json={"delivery_address": "10 MG Road"}, headers=h_a
        )
    ).json()
    r_place = await client.post(
        "/api/orders", json={"confirmation_id": p3["confirmation_id"]}, headers=h_a
    )
    assert r_place.status_code == 201
    order_id = r_place.json()["id"]

    r_replay = await client.post(
        "/api/orders", json={"confirmation_id": p3["confirmation_id"]}, headers=h_a
    )
    assert r_replay.status_code == 409

    # User B cannot track or cancel User A's order
    assert (await client.get(f"/api/orders/{order_id}", headers=h_b)).status_code == 404
    assert (await client.post(f"/api/orders/{order_id}/cancel", headers=h_b)).status_code == 404
    assert (await client.get("/api/orders", headers=h_b)).json() == []


@pytest.mark.asyncio
async def test_order_api_high_value_and_cancellation_boundaries(
    client: AsyncClient, test_session: AsyncSession
) -> None:
    """Verify high-value >2000 API gate and cancel allowed in PLACED, rejected in PREPARING."""
    token = await _issue_token(client)
    headers = {"Authorization": f"Bearer {token}"}

    d0001 = await test_session.get(Dish, "D0001")
    assert d0001 is not None
    qty = (2000 // d0001.price) + 1
    await client.post("/api/cart/items", json={"dish_id": "D0001", "quantity": qty}, headers=headers)

    p = (
        await client.post(
            "/api/orders/preview", json={"delivery_address": "99 Indiranagar"}, headers=headers
        )
    ).json()
    assert p["requires_high_value_confirm"] is True

    # Missing confirmed_total -> 409
    r_missing = await client.post(
        "/api/orders",
        json={"confirmation_id": p["confirmation_id"], "high_value_confirmed": True},
        headers=headers,
    )
    assert r_missing.status_code == 409

    # Valid high-value placement -> 201
    r_ok = await client.post(
        "/api/orders",
        json={
            "confirmation_id": p["confirmation_id"],
            "high_value_confirmed": True,
            "confirmed_total": p["total"],
        },
        headers=headers,
    )
    assert r_ok.status_code == 201
    order_id = r_ok.json()["id"]

    # Advance to PREPARING via internal service helper -> API cancel must return 409
    await advance_order_status(
        test_session, order_id=uuid.UUID(order_id), target_status=OrderStatus.ACCEPTED
    )
    await advance_order_status(
        test_session, order_id=uuid.UUID(order_id), target_status=OrderStatus.PREPARING
    )
    r_cancel_late = await client.post(f"/api/orders/{order_id}/cancel", headers=headers)
    assert r_cancel_late.status_code == 409

    # New order cancelled while PLACED -> 200
    await client.post("/api/cart/items", json={"dish_id": "D0001", "quantity": 1}, headers=headers)
    p2 = (
        await client.post(
            "/api/orders/preview", json={"delivery_address": "99 Indiranagar"}, headers=headers
        )
    ).json()
    o2 = (
        await client.post(
            "/api/orders", json={"confirmation_id": p2["confirmation_id"]}, headers=headers
        )
    ).json()
    r_cancel_ok = await client.post(
        f"/api/orders/{o2['id']}/cancel",
        json={"reason": "No longer needed"},
        headers=headers,
    )
    assert r_cancel_ok.status_code == 200
    assert r_cancel_ok.json()["status"] == "CANCELLED"
    assert r_cancel_ok.json()["cancelled_at"] is not None
