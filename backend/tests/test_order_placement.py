"""Order preview and atomic placement tests against twiggy_genie_test."""

import asyncio
from collections.abc import AsyncGenerator
from datetime import UTC, datetime, timedelta
from urllib.parse import urlparse

import pytest
import pytest_asyncio
from sqlalchemy import delete, func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.db.seed import seed_database
from app.db.session import build_async_engine
from app.models.cart import Cart
from app.models.catalog import Dish, Restaurant
from app.models.order import Order, OrderPreview
from app.models.user import User
from app.services.cart_service import DishIncompatibleError, RestaurantClosedError, add_to_cart, view_cart
from app.services.order_service import (
    DeliveryAddressRequiredError,
    EmptyCartError,
    HighValueConfirmationRequiredError,
    PreviewAlreadyUsedError,
    PreviewExpiredError,
    PreviewMismatchError,
    PreviewNotFoundError,
    place_order,
    preview_order,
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
    default_address: str | None = "42 Residency Road, Bengaluru",
) -> User:
    user = User(
        is_eval=True,
        diet=diet,
        allergens=allergens or [],
        city=city,
        default_address=default_address,
    )
    session.add(user)
    await session.flush()
    return user


@pytest.mark.asyncio
async def test_preview_calculations_address_requirement_and_expiry(
    db_session: AsyncSession,
) -> None:
    """Preview enforces address, non-empty cart, live totals, 5-min expiry, and rejects expired."""
    user_no_addr = await _make_user(db_session, default_address=None)
    with pytest.raises(EmptyCartError):
        await preview_order(db_session, user_no_addr, delivery_address="100 MG Road")

    await add_to_cart(db_session, user_no_addr, dish_id="D0001", quantity=2)
    with pytest.raises(DeliveryAddressRequiredError):
        await preview_order(db_session, user_no_addr)

    preview = await preview_order(
        db_session, user_no_addr, delivery_address="100 MG Road, Bengaluru"
    )
    d0001 = await db_session.get(Dish, "D0001")
    assert d0001 is not None
    assert preview.subtotal == d0001.price * 2
    assert preview.delivery_fee == 30
    assert preview.total == preview.subtotal + 30
    assert preview.requires_high_value_confirm is False
    assert len(preview.snapshot_hash) == 64
    assert preview.expires_at > datetime.now(UTC) + timedelta(minutes=4)

    # Expire preview -> place_order must fail and leave cart intact
    preview_row = await db_session.get(OrderPreview, preview.confirmation_id)
    assert preview_row is not None
    preview_row.expires_at = datetime.now(UTC) - timedelta(seconds=1)
    await db_session.flush()

    with pytest.raises(PreviewExpiredError):
        await place_order(db_session, user_no_addr, confirmation_id=preview.confirmation_id)

    cart_after = await view_cart(db_session, user_no_addr)
    assert cart_after.item_count == 2


@pytest.mark.asyncio
async def test_cart_price_and_address_changes_invalidate_preview(
    db_session: AsyncSession,
) -> None:
    """Cart edits, dish price changes, and delivery address changes invalidate preview."""
    user = await _make_user(db_session)
    await add_to_cart(db_session, user, dish_id="D0001", quantity=1)
    preview = await preview_order(db_session, user)

    # 1. Address change rejected
    with pytest.raises(PreviewMismatchError):
        await place_order(
            db_session,
            user,
            confirmation_id=preview.confirmation_id,
            delivery_address="221B Baker Street",
        )

    # 2. Live dish price change invalidates preview
    d0001 = await db_session.get(Dish, "D0001")
    assert d0001 is not None
    orig_price = d0001.price
    d0001.price = orig_price + 25
    await db_session.flush()

    with pytest.raises(PreviewMismatchError):
        await place_order(db_session, user, confirmation_id=preview.confirmation_id)

    # Restore price, then mutate cart -> also invalidates preview
    d0001.price = orig_price
    await db_session.flush()
    await add_to_cart(db_session, user, dish_id="D0001", quantity=1)

    with pytest.raises(PreviewMismatchError):
        await place_order(db_session, user, confirmation_id=preview.confirmation_id)

    # Fresh preview succeeds
    fresh = await preview_order(db_session, user)
    order = await place_order(db_session, user, confirmation_id=fresh.confirmation_id)
    assert order.total == fresh.total
    assert (await view_cart(db_session, user)).items == []


@pytest.mark.asyncio
async def test_confirmation_ownership_and_replay_rejected(
    db_session: AsyncSession,
) -> None:
    """User B cannot use User A's confirmation_id, and User A cannot replay it."""
    user_a = await _make_user(db_session)
    user_b = await _make_user(db_session)

    await add_to_cart(db_session, user_a, dish_id="D0001", quantity=1)
    await add_to_cart(db_session, user_b, dish_id="D0001", quantity=1)

    preview_a = await preview_order(db_session, user_a)

    with pytest.raises(PreviewNotFoundError):
        await place_order(db_session, user_b, confirmation_id=preview_a.confirmation_id)

    order_a = await place_order(db_session, user_a, confirmation_id=preview_a.confirmation_id)
    assert order_a.status == "PLACED"

    with pytest.raises(PreviewAlreadyUsedError):
        await place_order(db_session, user_a, confirmation_id=preview_a.confirmation_id)


@pytest.mark.asyncio
async def test_closed_restaurant_and_diet_revalidation_at_checkout(
    db_session: AsyncSession,
) -> None:
    """If restaurant closes or user diet/allergen changes after preview, checkout rejects."""
    user = await _make_user(db_session, diet="nonveg")
    await add_to_cart(db_session, user, dish_id="D0001", quantity=1)
    preview = await preview_order(db_session, user)

    r001 = await db_session.get(Restaurant, "R001")
    assert r001 is not None
    r001.is_open = False
    await db_session.flush()

    with pytest.raises(RestaurantClosedError):
        await place_order(db_session, user, confirmation_id=preview.confirmation_id)

    r001.is_open = True
    user.diet = "jain"  # D0001 has jain_friendly=False
    await db_session.flush()

    with pytest.raises(DishIncompatibleError):
        await place_order(db_session, user, confirmation_id=preview.confirmation_id)


@pytest.mark.asyncio
async def test_high_value_order_requires_explicit_confirmation_for_exact_total(
    db_session: AsyncSession,
) -> None:
    """Orders above Rs 2,000 require explicit high_value_confirmed=True and exact total."""
    user = await _make_user(db_session)
    d0001 = await db_session.get(Dish, "D0001")
    assert d0001 is not None
    qty = (2000 // d0001.price) + 1
    await add_to_cart(db_session, user, dish_id="D0001", quantity=qty)

    preview = await preview_order(db_session, user)
    assert preview.total > 2000
    assert preview.requires_high_value_confirm is True

    # 1. Missing high_value_confirmed
    with pytest.raises(HighValueConfirmationRequiredError):
        await place_order(db_session, user, confirmation_id=preview.confirmation_id)

    # 2. high_value_confirmed=True but missing confirmed_total -> rejected
    with pytest.raises(HighValueConfirmationRequiredError):
        await place_order(
            db_session,
            user,
            confirmation_id=preview.confirmation_id,
            high_value_confirmed=True,
            confirmed_total=None,
        )

    # 3. Wrong confirmed_total rejected
    with pytest.raises(HighValueConfirmationRequiredError):
        await place_order(
            db_session,
            user,
            confirmation_id=preview.confirmation_id,
            high_value_confirmed=True,
            confirmed_total=preview.total - 10,
        )

    # Preview still unused & cart still intact
    assert (await view_cart(db_session, user)).item_count == qty

    # 4. If cart changes after preview, even passing old confirmed_total fails with PreviewMismatchError
    await add_to_cart(db_session, user, dish_id="D0001", quantity=1)
    with pytest.raises(PreviewMismatchError):
        await place_order(
            db_session,
            user,
            confirmation_id=preview.confirmation_id,
            high_value_confirmed=True,
            confirmed_total=preview.total,
        )

    # 5. Fresh preview + explicit confirmation for exact new total succeeds
    fresh_preview = await preview_order(db_session, user)
    order = await place_order(
        db_session,
        user,
        confirmation_id=fresh_preview.confirmation_id,
        high_value_confirmed=True,
        confirmed_total=fresh_preview.total,
    )
    assert order.high_value_confirmed_at is not None
    assert order.total == fresh_preview.total
    assert len(order.items) == 1
    assert order.items[0].dish_name == d0001.name
    assert order.items[0].unit_price == d0001.price
    assert (await view_cart(db_session, user)).items == []


@pytest.mark.asyncio
async def test_normal_order_at_or_below_2000_does_not_require_high_value_confirm(
    db_session: AsyncSession,
) -> None:
    """Orders with total <= Rs 2,000 succeed without high_value_confirmed."""
    user = await _make_user(db_session)
    await add_to_cart(db_session, user, dish_id="D0001", quantity=1)
    preview = await preview_order(db_session, user)
    assert preview.total <= 2000
    assert preview.requires_high_value_confirm is False

    order = await place_order(db_session, user, confirmation_id=preview.confirmation_id)
    assert order.high_value_confirmed_at is None
    assert order.total == preview.total


@pytest.mark.asyncio
async def test_concurrent_place_order_same_confirmation_id_creates_exactly_one_order(
    _ensure_test_catalog_seeded: None,
) -> None:
    """Two concurrent place_order calls on one confirmation_id create exactly 1 order."""
    settings = get_settings()
    engine = build_async_engine(settings.async_test_database_url)
    user_id = None
    try:
        async with AsyncSession(engine, expire_on_commit=False) as setup_sess:
            user = User(
                is_eval=True,
                diet="nonveg",
                allergens=[],
                city="Bengaluru",
                default_address="1 MG Road, Bengaluru",
            )
            setup_sess.add(user)
            await setup_sess.flush()
            user_id = user.id
            await add_to_cart(setup_sess, user, dish_id="D0001", quantity=1)
            preview = await preview_order(setup_sess, user)
            conf_id = preview.confirmation_id

        async def _attempt_place() -> object:
            async with AsyncSession(engine, expire_on_commit=False) as s:
                u = await s.get(User, user_id)
                assert u is not None
                return await place_order(s, u, confirmation_id=conf_id)

        results = await asyncio.gather(
            _attempt_place(), _attempt_place(), return_exceptions=True
        )
        successes = [r for r in results if not isinstance(r, Exception)]
        failures = [r for r in results if isinstance(r, Exception)]
        assert len(successes) == 1
        assert len(failures) == 1
        assert isinstance(failures[0], PreviewAlreadyUsedError)

        async with AsyncSession(engine, expire_on_commit=False) as verify_sess:
            order_count = (
                await verify_sess.execute(
                    select(func.count()).select_from(Order).where(Order.user_id == user_id)
                )
            ).scalar_one()
            assert order_count == 1
    finally:
        if user_id is not None:
            async with AsyncSession(engine, expire_on_commit=False) as cleanup_sess:
                await cleanup_sess.execute(delete(Order).where(Order.user_id == user_id))
                await cleanup_sess.execute(delete(OrderPreview).where(OrderPreview.user_id == user_id))
                await cleanup_sess.execute(delete(Cart).where(Cart.user_id == user_id))
                await cleanup_sess.execute(delete(User).where(User.id == user_id))
                await cleanup_sess.commit()
        await engine.dispose()
