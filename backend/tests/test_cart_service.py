"""Transactional cart service tests executed exclusively against twiggy_genie_test."""

from collections.abc import AsyncGenerator
from urllib.parse import urlparse

import pytest
import pytest_asyncio
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.db.seed import seed_database
from app.db.session import build_async_engine
from app.models.catalog import Dish, Restaurant
from app.models.user import User
from app.services.cart_service import (
    CartItemNotFoundError,
    CartRestaurantConflictError,
    DishIncompatibleError,
    DishNotFoundError,
    RestaurantClosedError,
    add_to_cart,
    clear_cart,
    remove_cart_item,
    update_cart_item,
    view_cart,
)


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
async def db_session(_ensure_test_catalog_seeded: None) -> AsyncGenerator[AsyncSession, None]:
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


async def _make_user(
    session: AsyncSession,
    *,
    diet: str = "nonveg",
    allergens: list[str] | None = None,
    city: str = "Bengaluru",
) -> User:
    user = User(is_eval=True, diet=diet, allergens=allergens or [], city=city)
    session.add(user)
    await session.flush()
    return user


@pytest.mark.asyncio
async def test_add_view_and_multi_item_eta_uses_max_prep(db_session: AsyncSession) -> None:
    """Adding dishes uses live DB prices and max(prep_minutes) for cart ETA."""
    user = await _make_user(db_session, diet="nonveg", city="Bengaluru")

    dishes = (
        await db_session.execute(
            select(Dish)
            .where(Dish.restaurant_id == "R001")
            .order_by(Dish.prep_minutes.asc())
        )
    ).scalars().all()
    fast_dish = dishes[0]
    slow_dish = dishes[-1]
    assert slow_dish.prep_minutes > fast_dish.prep_minutes

    c1 = await add_to_cart(db_session, user, dish_id=fast_dish.id, quantity=2)
    assert c1.restaurant_id == "R001"
    assert c1.subtotal == fast_dish.price * 2
    assert c1.delivery_fee == 30
    assert c1.estimated_total == c1.subtotal + 30

    c2 = await add_to_cart(db_session, user, dish_id=slow_dish.id, quantity=1)
    assert c2.item_count == 3
    assert c2.subtotal == (fast_dish.price * 2) + slow_dish.price
    assert c2.eta_minutes is not None and c1.eta_minutes is not None
    assert c2.eta_minutes == c1.eta_minutes + (slow_dish.prep_minutes - fast_dish.prep_minutes)


@pytest.mark.asyncio
async def test_closed_restaurant_and_unknown_dish_rejected(db_session: AsyncSession) -> None:
    """Closed restaurants and unknown dish IDs must be rejected."""
    user = await _make_user(db_session, diet="nonveg")

    closed_dish = (
        await db_session.execute(
            select(Dish)
            .join(Restaurant, Dish.restaurant_id == Restaurant.id)
            .where(Restaurant.is_open.is_(False))
            .limit(1)
        )
    ).scalar_one()

    with pytest.raises(RestaurantClosedError):
        await add_to_cart(db_session, user, dish_id=closed_dish.id, quantity=1)

    with pytest.raises(DishNotFoundError):
        await add_to_cart(db_session, user, dish_id="D9999", quantity=1)


@pytest.mark.asyncio
async def test_diet_and_independent_allergen_guardrails(db_session: AsyncSession) -> None:
    """Diet and allergen violations must be rejected at add_to_cart."""
    jain_user = await _make_user(db_session, diet="jain")
    non_jain_dish = (
        await db_session.execute(
            select(Dish)
            .join(Restaurant, Dish.restaurant_id == Restaurant.id)
            .where(Restaurant.is_open.is_(True), Dish.jain_friendly.is_(False))
            .limit(1)
        )
    ).scalar_one()
    with pytest.raises(DishIncompatibleError):
        await add_to_cart(db_session, jain_user, dish_id=non_jain_dish.id, quantity=1)

    egg_allergy_user = await _make_user(db_session, diet="eggetarian", allergens=["egg"])
    egg_dish = (
        await db_session.execute(
            select(Dish)
            .join(Restaurant, Dish.restaurant_id == Restaurant.id)
            .where(Restaurant.is_open.is_(True), Dish.veg_type == "egg")
            .limit(1)
        )
    ).scalar_one()
    with pytest.raises(DishIncompatibleError):
        await add_to_cart(db_session, egg_allergy_user, dish_id=egg_dish.id, quantity=1)


@pytest.mark.asyncio
async def test_single_restaurant_conflict_and_atomic_replace(db_session: AsyncSession) -> None:
    """Adding from a second restaurant fails unless replace_cart=True; failed replace preserves cart."""
    user = await _make_user(db_session, diet="nonveg", allergens=["shellfish"])

    open_rests = (
        await db_session.execute(
            select(Restaurant).where(Restaurant.is_open.is_(True)).order_by(Restaurant.id).limit(2)
        )
    ).scalars().all()
    r1, r2 = open_rests[0], open_rests[1]

    d1 = (await db_session.execute(select(Dish).where(Dish.restaurant_id == r1.id).limit(1))).scalar_one()
    d2 = (await db_session.execute(select(Dish).where(Dish.restaurant_id == r2.id).limit(1))).scalar_one()

    await add_to_cart(db_session, user, dish_id=d1.id, quantity=1)

    # Conflict by default
    with pytest.raises(CartRestaurantConflictError):
        await add_to_cart(db_session, user, dish_id=d2.id, quantity=1)

    # Failed replace_cart (closed restaurant) must preserve original cart!
    closed_dish = (
        await db_session.execute(
            select(Dish)
            .join(Restaurant, Dish.restaurant_id == Restaurant.id)
            .where(Restaurant.is_open.is_(False))
            .limit(1)
        )
    ).scalar_one()
    with pytest.raises(RestaurantClosedError):
        await add_to_cart(db_session, user, dish_id=closed_dish.id, quantity=1, replace_cart=True)

    preserved = await view_cart(db_session, user)
    assert preserved.restaurant_id == r1.id
    assert len(preserved.items) == 1 and preserved.items[0].dish_id == d1.id

    # Valid replace_cart=True switches atomically
    safe_d2 = (
        await db_session.execute(
            select(Dish)
            .where(Dish.restaurant_id == r2.id, ~Dish.allergens.contains(["shellfish"]))
            .limit(1)
        )
    ).scalar_one()
    replaced = await add_to_cart(db_session, user, dish_id=safe_d2.id, quantity=2, replace_cart=True)
    assert replaced.restaurant_id == r2.id
    assert len(replaced.items) == 1 and replaced.items[0].dish_id == safe_d2.id
    assert replaced.items[0].quantity == 2


@pytest.mark.asyncio
async def test_update_remove_clear_and_cross_user_isolation(db_session: AsyncSession) -> None:
    """Update, remove, clear, and cross-user isolation work cleanly."""
    user_a = await _make_user(db_session, diet="nonveg")
    user_b = await _make_user(db_session, diet="nonveg")

    await add_to_cart(db_session, user_a, dish_id="D0001", quantity=1)
    updated = await update_cart_item(db_session, user_a, dish_id="D0001", quantity=3)
    assert updated.items[0].quantity == 3

    # User B's cart is completely empty and cannot remove User A's item
    cart_b = await view_cart(db_session, user_b)
    assert cart_b.items == []
    with pytest.raises(CartItemNotFoundError):
        await remove_cart_item(db_session, user_b, dish_id="D0001")

    # Setting quantity=0 removes item and clears restaurant_id
    emptied = await update_cart_item(db_session, user_a, dish_id="D0001", quantity=0)
    assert emptied.items == []
    assert emptied.restaurant_id is None

    await add_to_cart(db_session, user_a, dish_id="D0001", quantity=2)
    cleared = await clear_cart(db_session, user_a)
    assert cleared.items == []
    assert cleared.restaurant_id is None
