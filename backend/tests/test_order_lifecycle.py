"""Order lifecycle, tracking, cancellation, and concurrency tests on twiggy_genie_test."""

import asyncio
from collections.abc import AsyncGenerator
from urllib.parse import urlparse

import pytest
import pytest_asyncio
from sqlalchemy import delete, func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.constants import OrderStatus
from app.db.seed import seed_database
from app.db.session import build_async_engine
from app.models.cart import Cart
from app.models.catalog import Dish, Restaurant
from app.models.order import Order, OrderPreview
from app.models.user import User
from app.services.cart_service import add_to_cart
from app.services.order_service import (
    InvalidOrderTransitionError,
    OrderCancellationNotAllowedError,
    OrderNotFoundError,
    advance_order_status,
    cancel_order,
    list_orders,
    place_order,
    preview_order,
    track_order,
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


async def _create_placed_order(session: AsyncSession, user: User) -> str:
    await add_to_cart(session, user, dish_id="D0001", quantity=1)
    preview = await preview_order(session, user)
    order = await place_order(session, user, confirmation_id=preview.confirmation_id)
    return str(order.id)


async def _make_user(session: AsyncSession) -> User:
    user = User(
        is_eval=True,
        diet="nonveg",
        allergens=[],
        city="Bengaluru",
        default_address="10 Church Street, Bengaluru",
    )
    session.add(user)
    await session.flush()
    return user


@pytest.mark.asyncio
async def test_valid_lifecycle_and_invalid_transitions_rejected(
    db_session: AsyncSession,
) -> None:
    """PLACED->ACCEPTED->PREPARING->OUT_FOR_DELIVERY->DELIVERED succeeds; skipped/invalid fail."""
    user = await _make_user(db_session)
    await add_to_cart(db_session, user, dish_id="D0001", quantity=1)
    preview = await preview_order(db_session, user)
    order = await place_order(db_session, user, confirmation_id=preview.confirmation_id)
    assert order.status == OrderStatus.PLACED.value

    # Skipping PLACED -> PREPARING must fail
    with pytest.raises(InvalidOrderTransitionError):
        await advance_order_status(
            db_session, order_id=order.id, target_status=OrderStatus.PREPARING
        )

    for target in (
        OrderStatus.ACCEPTED,
        OrderStatus.PREPARING,
        OrderStatus.OUT_FOR_DELIVERY,
        OrderStatus.DELIVERED,
    ):
        updated = await advance_order_status(
            db_session, order_id=order.id, target_status=target
        )
        assert updated.status == target.value

    # Terminal DELIVERED cannot transition further
    with pytest.raises(InvalidOrderTransitionError):
        await advance_order_status(
            db_session, order_id=order.id, target_status=OrderStatus.ACCEPTED
        )


@pytest.mark.asyncio
async def test_cancellation_boundaries_and_timestamp(db_session: AsyncSession) -> None:
    """Cancellation allowed in PLACED and ACCEPTED; rejected in PREPARING/OUT_FOR_DELIVERY/DELIVERED/CANCELLED."""
    user = await _make_user(db_session)

    # 1. Cancel from PLACED
    await add_to_cart(db_session, user, dish_id="D0001", quantity=1)
    p1 = await preview_order(db_session, user)
    o1 = await place_order(db_session, user, confirmation_id=p1.confirmation_id)
    c1 = await cancel_order(db_session, user, order_id=o1.id, reason="Changed mind")
    assert c1.status == OrderStatus.CANCELLED.value
    assert c1.cancelled_at is not None
    assert c1.cancel_reason == "Changed mind"

    # Cannot cancel an already CANCELLED order or advance it
    with pytest.raises(OrderCancellationNotAllowedError):
        await cancel_order(db_session, user, order_id=o1.id)
    with pytest.raises(InvalidOrderTransitionError):
        await advance_order_status(db_session, order_id=o1.id, target_status=OrderStatus.ACCEPTED)

    # 2. Cancel from ACCEPTED
    await add_to_cart(db_session, user, dish_id="D0001", quantity=1)
    p2 = await preview_order(db_session, user)
    o2 = await place_order(db_session, user, confirmation_id=p2.confirmation_id)
    await advance_order_status(db_session, order_id=o2.id, target_status=OrderStatus.ACCEPTED)
    c2 = await cancel_order(db_session, user, order_id=o2.id)
    assert c2.status == OrderStatus.CANCELLED.value
    assert c2.cancelled_at is not None

    # 3. Reject cancel in PREPARING, OUT_FOR_DELIVERY, DELIVERED
    await add_to_cart(db_session, user, dish_id="D0001", quantity=1)
    p3 = await preview_order(db_session, user)
    o3 = await place_order(db_session, user, confirmation_id=p3.confirmation_id)
    await advance_order_status(db_session, order_id=o3.id, target_status=OrderStatus.ACCEPTED)
    await advance_order_status(db_session, order_id=o3.id, target_status=OrderStatus.PREPARING)
    with pytest.raises(OrderCancellationNotAllowedError):
        await cancel_order(db_session, user, order_id=o3.id)

    await advance_order_status(db_session, order_id=o3.id, target_status=OrderStatus.OUT_FOR_DELIVERY)
    with pytest.raises(OrderCancellationNotAllowedError):
        await cancel_order(db_session, user, order_id=o3.id)

    await advance_order_status(db_session, order_id=o3.id, target_status=OrderStatus.DELIVERED)
    with pytest.raises(OrderCancellationNotAllowedError):
        await cancel_order(db_session, user, order_id=o3.id)


@pytest.mark.asyncio
async def test_ownership_isolation_and_immutable_order_item_snapshots(
    db_session: AsyncSession,
) -> None:
    """User B cannot track/cancel User A's order; catalog edits do not mutate order_items."""
    user_a = await _make_user(db_session)
    user_b = await _make_user(db_session)

    d0001 = await db_session.get(Dish, "D0001")
    assert d0001 is not None
    orig_name, orig_price = d0001.name, d0001.price

    await add_to_cart(db_session, user_a, dish_id="D0001", quantity=2)
    p_a = await preview_order(db_session, user_a)
    o_a = await place_order(db_session, user_a, confirmation_id=p_a.confirmation_id)

    # Mutate catalog dish after order placement
    d0001.name = "Renamed Dish"
    d0001.price = orig_price + 100
    await db_session.flush()

    tracked = await track_order(db_session, user_a, order_id=o_a.id)
    assert tracked.items[0].dish_name == orig_name
    assert tracked.items[0].unit_price == orig_price
    assert tracked.items[0].line_total == orig_price * 2

    # User A sees 1 order; User B sees 0 and cannot track/cancel User A's order
    assert len(await list_orders(db_session, user_a)) == 1
    assert len(await list_orders(db_session, user_b)) == 0
    with pytest.raises(OrderNotFoundError):
        await track_order(db_session, user_b, order_id=o_a.id)
    with pytest.raises(OrderNotFoundError):
        await cancel_order(db_session, user_b, order_id=o_a.id)


@pytest.mark.asyncio
async def test_concurrent_cancel_and_advance_to_preparing_no_conflict(
    _ensure_test_catalog_seeded: None,
) -> None:
    """Concurrent cancel_order and advance_order_status(PREPARING) serialize via FOR UPDATE."""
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
                default_address="10 Church Street, Bengaluru",
            )
            setup_sess.add(user)
            await setup_sess.flush()
            user_id = user.id
            await add_to_cart(setup_sess, user, dish_id="D0001", quantity=1)
            prev = await preview_order(setup_sess, user)
            order = await place_order(setup_sess, user, confirmation_id=prev.confirmation_id)
            await advance_order_status(
                setup_sess, order_id=order.id, target_status=OrderStatus.ACCEPTED
            )
            order_id = order.id

        async def _do_cancel() -> object:
            async with AsyncSession(engine, expire_on_commit=False) as s:
                u = await s.get(User, user_id)
                assert u is not None
                return await cancel_order(s, u, order_id=order_id)

        async def _do_advance() -> object:
            async with AsyncSession(engine, expire_on_commit=False) as s:
                return await advance_order_status(
                    s, order_id=order_id, target_status=OrderStatus.PREPARING
                )

        results = await asyncio.gather(_do_cancel(), _do_advance(), return_exceptions=True)
        successes = [r for r in results if not isinstance(r, Exception)]
        failures = [r for r in results if isinstance(r, Exception)]
        assert len(successes) == 1
        assert len(failures) == 1
        assert isinstance(
            failures[0],
            (OrderCancellationNotAllowedError, InvalidOrderTransitionError),
        )
    finally:
        if user_id is not None:
            async with AsyncSession(engine, expire_on_commit=False) as cleanup_sess:
                await cleanup_sess.execute(delete(Order).where(Order.user_id == user_id))
                await cleanup_sess.execute(delete(OrderPreview).where(OrderPreview.user_id == user_id))
                await cleanup_sess.execute(delete(Cart).where(Cart.user_id == user_id))
                await cleanup_sess.execute(delete(User).where(User.id == user_id))
                await cleanup_sess.commit()
        await engine.dispose()


@pytest.mark.asyncio
async def test_simulator_full_progression_and_repeated_tracking(db_session: AsyncSession) -> None:
    """Verify cumulative elapsed-time progression PLACED -> ACCEPTED -> PREPARING -> OUT_FOR_DELIVERY -> DELIVERED."""
    from datetime import UTC, datetime, timedelta

    user = await _make_user(db_session)
    db_session.add(user)
    await db_session.flush()

    order_id = await _create_placed_order(db_session, user)
    order_row = await db_session.get(Order, order_id)
    assert order_row is not None
    base_now = datetime.now(UTC)
    settings = get_settings()

    # 1. At 0s elapsed -> PLACED
    tracked = await track_order(db_session, user, order_id=order_row.id)
    assert tracked.status == OrderStatus.PLACED

    # 2. Cross ACCEPTED threshold
    order_row.created_at = base_now - timedelta(seconds=settings.ORDER_ACCEPT_SECONDS + 1)
    await db_session.flush()
    tracked = await track_order(db_session, user, order_id=order_row.id)
    assert tracked.status == OrderStatus.ACCEPTED

    # Repeated tracking at same elapsed time stays ACCEPTED without invalid transitions
    tracked_again = await track_order(db_session, user, order_id=order_row.id)
    assert tracked_again.status == OrderStatus.ACCEPTED

    # 3. Cross PREPARING threshold
    order_row.created_at = base_now - timedelta(seconds=settings.ORDER_PREPARE_SECONDS + 1)
    await db_session.flush()
    tracked = await track_order(db_session, user, order_id=order_row.id)
    assert tracked.status == OrderStatus.PREPARING

    # 4. Cross OUT_FOR_DELIVERY threshold
    order_row.created_at = base_now - timedelta(seconds=settings.ORDER_OUT_FOR_DELIVERY_SECONDS + 1)
    await db_session.flush()
    tracked = await track_order(db_session, user, order_id=order_row.id)
    assert tracked.status == OrderStatus.OUT_FOR_DELIVERY

    # 5. Cross DELIVERED threshold
    order_row.created_at = base_now - timedelta(seconds=settings.ORDER_DELIVER_SECONDS + 10)
    await db_session.flush()
    tracked = await track_order(db_session, user, order_id=order_row.id)
    assert tracked.status == OrderStatus.DELIVERED

    # Repeated tracking after DELIVERED stays DELIVERED
    tracked_final = await track_order(db_session, user, order_id=order_row.id)
    assert tracked_final.status == OrderStatus.DELIVERED


@pytest.mark.asyncio
async def test_simulator_never_advances_cancelled_or_delivered_and_blocks_late_cancel(
    db_session: AsyncSession,
) -> None:
    """Verify CANCELLED/DELIVERED stay terminal, early cancel works, and elapsed PREPARING blocks cancel."""
    from datetime import UTC, datetime, timedelta

    user = await _make_user(db_session)
    other_user = await _make_user(db_session)
    db_session.add_all([user, other_user])
    await db_session.flush()

    settings = get_settings()
    base_now = datetime.now(UTC)

    # 1. Cancel while ACCEPTED -> CANCELLED, stays CANCELLED even after DELIVER threshold
    oid_cancel = await _create_placed_order(db_session, user)
    row_cancel = await db_session.get(Order, oid_cancel)
    assert row_cancel is not None
    row_cancel.created_at = base_now - timedelta(seconds=settings.ORDER_ACCEPT_SECONDS + 1)
    await db_session.flush()
    cancelled = await cancel_order(db_session, user, order_id=row_cancel.id, reason="Changed mind")
    assert cancelled.status == OrderStatus.CANCELLED

    row_cancel.created_at = base_now - timedelta(seconds=settings.ORDER_DELIVER_SECONDS + 60)
    await db_session.flush()
    tracked_cancel = await track_order(db_session, user, order_id=row_cancel.id)
    assert tracked_cancel.status == OrderStatus.CANCELLED

    # 2. Elapsed into PREPARING -> cancel_order reconciles first and rejects cancellation
    oid_late = await _create_placed_order(db_session, user)
    row_late = await db_session.get(Order, oid_late)
    assert row_late is not None
    row_late.created_at = base_now - timedelta(seconds=settings.ORDER_PREPARE_SECONDS + 1)
    await db_session.flush()
    with pytest.raises(OrderCancellationNotAllowedError):
        await cancel_order(db_session, user, order_id=row_late.id)
    assert row_late.status == OrderStatus.PREPARING

    # 3. User B cannot track or trigger progression on User A's order
    with pytest.raises(OrderNotFoundError):
        await track_order(db_session, other_user, order_id=row_late.id)

    # 4. list_orders reconciles User A's orders cleanly
    listed = await list_orders(db_session, user)
    statuses = {str(o.id): o.status for o in listed}
    assert statuses[oid_cancel] == OrderStatus.CANCELLED
    assert statuses[oid_late] == OrderStatus.PREPARING


@pytest.mark.asyncio
async def test_simulator_disabled_does_not_progress(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify ORDER_SIMULATOR_ENABLED=False keeps order in PLACED."""
    from datetime import UTC, datetime, timedelta

    user = await _make_user(db_session)
    db_session.add(user)
    await db_session.flush()

    oid = await _create_placed_order(db_session, user)
    row = await db_session.get(Order, oid)
    assert row is not None
    row.created_at = datetime.now(UTC) - timedelta(hours=2)
    await db_session.flush()

    monkeypatch.setattr(get_settings(), "ORDER_SIMULATOR_ENABLED", False)
    tracked = await track_order(db_session, user, order_id=row.id)
    assert tracked.status == OrderStatus.PLACED


@pytest.mark.asyncio
async def test_concurrent_track_order_postgresql_no_invalid_transitions(
    _ensure_test_catalog_seeded: None,
) -> None:
    """Verify concurrent track_order() calls on PostgreSQL serialize safely via FOR UPDATE."""
    import uuid
    from datetime import UTC, datetime, timedelta

    settings = get_settings()
    engine = build_async_engine(settings.async_test_database_url)
    user_id: uuid.UUID | None = None
    try:
        async with AsyncSession(engine, expire_on_commit=False) as setup_sess:
            user = User(
                is_eval=True,
                diet="nonveg",
                allergens=[],
                city="Bengaluru",
                default_address="10 Church Street, Bengaluru",
            )
            setup_sess.add(user)
            await setup_sess.flush()
            user_id = user.id
            await add_to_cart(setup_sess, user, dish_id="D0001", quantity=1)
            prev = await preview_order(setup_sess, user)
            order = await place_order(setup_sess, user, confirmation_id=prev.confirmation_id)
            row = await setup_sess.get(Order, order.id)
            assert row is not None
            row.created_at = datetime.now(UTC) - timedelta(
                seconds=settings.ORDER_OUT_FOR_DELIVERY_SECONDS + 5
            )
            await setup_sess.commit()
            order_id = order.id

        async def _do_track() -> OrderStatus:
            async with AsyncSession(engine, expire_on_commit=False) as s:
                u = await s.get(User, user_id)
                assert u is not None
                res = await track_order(s, u, order_id=order_id)
                return res.status

        results = await asyncio.gather(_do_track(), _do_track(), _do_track())
        assert all(st == OrderStatus.OUT_FOR_DELIVERY for st in results)
    finally:
        if user_id is not None:
            async with AsyncSession(engine, expire_on_commit=False) as cleanup_sess:
                await cleanup_sess.execute(delete(Order).where(Order.user_id == user_id))
                await cleanup_sess.execute(delete(OrderPreview).where(OrderPreview.user_id == user_id))
                await cleanup_sess.execute(delete(Cart).where(Cart.user_id == user_id))
                await cleanup_sess.execute(delete(User).where(User.id == user_id))
                await cleanup_sess.commit()
        await engine.dispose()

