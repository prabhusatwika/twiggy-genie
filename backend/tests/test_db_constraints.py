"""PostgreSQL schema, constraint, and JSONB tests against twiggy_genie_test."""

import uuid
from collections.abc import AsyncGenerator
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from urllib.parse import urlparse

import pytest
import pytest_asyncio
from sqlalchemy import select, text
from sqlalchemy.dialects.postgresql import array
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.db.session import build_async_engine
from app.models.cart import Cart, CartItem
from app.models.catalog import Dish, Restaurant
from app.models.conversation import Conversation, ConversationMessage
from app.models.order import Order, OrderItem, OrderPreview
from app.models.user import User


@pytest_asyncio.fixture
async def db_session() -> AsyncGenerator[AsyncSession, None]:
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


async def _ensure_sample_restaurant_and_dish(session: AsyncSession) -> tuple[Restaurant, Dish]:
    """Ensure a test restaurant and dish exist inside the rolled-back test transaction."""
    rest = await session.get(Restaurant, "R001")
    if rest is None:
        rest = Restaurant(
            id="R001",
            name="Test Restaurant",
            city="Bengaluru",
            cuisine="South Indian",
            description="Test description",
            lat=12.97,
            lng=77.59,
            rating=Decimal("4.5"),
            open_hours="10:00-23:00",
            is_open=True,
            price_band=2,
        )
        session.add(rest)
        await session.flush()

    dish = await session.get(Dish, "D0001")
    if dish is None:
        dish = Dish(
            id="D0001",
            restaurant_id="R001",
            name="Test Dosa",
            veg_type="veg",
            jain_friendly=False,
            spice_level=2,
            allergens=[],
            price=250,
            prep_minutes=15,
            rating=Decimal("4.2"),
        )
        session.add(dish)
        await session.flush()
    return rest, dish


@pytest.mark.asyncio
async def test_users_constraints_and_partial_unique_email(db_session: AsyncSession) -> None:
    """Verify users CHECK constraints and partial unique index on email."""
    # Multiple eval users with NULL email must succeed
    e1 = User(is_eval=True, diet="veg", allergens=[], city="Bengaluru")
    e2 = User(is_eval=True, diet="jain", allergens=["dairy"], city="Mumbai", budget=500)
    db_session.add_all([e1, e2])
    await db_session.flush()

    # Invalid diet
    with pytest.raises(IntegrityError):
        async with db_session.begin_nested():
            db_session.add(User(is_eval=True, diet="vegan", allergens=[], city="Delhi"))
            await db_session.flush()

    # Non-array allergens
    with pytest.raises(IntegrityError):
        async with db_session.begin_nested():
            db_session.add(User(is_eval=True, diet="veg", allergens={"bad": True}, city="Delhi"))  # type: ignore[arg-type]
            await db_session.flush()

    # Non-positive budget
    with pytest.raises(IntegrityError):
        async with db_session.begin_nested():
            db_session.add(User(is_eval=True, diet="veg", allergens=[], city="Delhi", budget=0))
            await db_session.flush()

    # Eval user with email must fail ck_users_eval_vs_web
    with pytest.raises(IntegrityError):
        async with db_session.begin_nested():
            db_session.add(User(is_eval=True, email="bad@example.com", diet="veg", allergens=[], city="Delhi"))
            await db_session.flush()

    # Web user without password_hash must fail ck_users_eval_vs_web
    with pytest.raises(IntegrityError):
        async with db_session.begin_nested():
            db_session.add(User(is_eval=False, email="web@example.com", diet="veg", allergens=[], city="Delhi"))
            await db_session.flush()

    # Duplicate non-null web email must fail uq_users_email_not_null
    db_session.add(User(is_eval=False, email="dup@example.com", password_hash="hash1", diet="veg", allergens=[], city="Pune"))
    await db_session.flush()
    with pytest.raises(IntegrityError):
        async with db_session.begin_nested():
            db_session.add(User(is_eval=False, email="dup@example.com", password_hash="hash2", diet="nonveg", allergens=[], city="Pune"))
            await db_session.flush()


@pytest.mark.asyncio
async def test_dishes_constraints_and_jsonb_overlap(db_session: AsyncSession) -> None:
    """Verify dish spice_level 0..5, veg_type, and PostgreSQL JSONB ?| overlap query."""
    await _ensure_sample_restaurant_and_dish(db_session)

    # spice_level = -1 and 6 must fail
    for bad_spice in (-1, 6):
        with pytest.raises(IntegrityError):
            async with db_session.begin_nested():
                db_session.add(
                    Dish(
                        id=f"T_SP_{bad_spice}",
                        restaurant_id="R001",
                        name="Bad Spice",
                        veg_type="veg",
                        jain_friendly=False,
                        spice_level=bad_spice,
                        allergens=[],
                        price=100,
                        prep_minutes=10,
                        rating=Decimal("4.0"),
                    )
                )
                await db_session.flush()

    # Invalid veg_type must fail
    with pytest.raises(IntegrityError):
        async with db_session.begin_nested():
            db_session.add(
                Dish(
                    id="T_VT_BAD",
                    restaurant_id="R001",
                    name="Bad VegType",
                    veg_type="vegan",
                    jain_friendly=False,
                    spice_level=1,
                    allergens=[],
                    price=100,
                    prep_minutes=10,
                    rating=Decimal("4.0"),
                )
            )
            await db_session.flush()

    # JSONB ?| overlap exclusion query
    peanut_dish = Dish(
        id="T_PEANUT",
        restaurant_id="R001",
        name="Peanut Chutney",
        veg_type="veg",
        jain_friendly=False,
        spice_level=0,
        allergens=["peanut"],
        price=120,
        prep_minutes=10,
        rating=Decimal("4.1"),
    )
    safe_dish = Dish(
        id="T_SAFE",
        restaurant_id="R001",
        name="Plain Idli",
        veg_type="veg",
        jain_friendly=True,
        spice_level=0,
        allergens=[],
        price=100,
        prep_minutes=10,
        rating=Decimal("4.3"),
    )
    db_session.add_all([peanut_dish, safe_dish])
    await db_session.flush()

    safe_ids = set(
        (
            await db_session.execute(
                select(Dish.id).where(
                    Dish.id.in_(["T_PEANUT", "T_SAFE"]),
                    ~Dish.allergens.has_any(array(["peanut"])),
                )
            )
        ).scalars().all()
    )
    assert safe_ids == {"T_SAFE"}


@pytest.mark.asyncio
async def test_duplicate_cart_item_rejected(db_session: AsyncSession) -> None:
    """UNIQUE(cart_id, dish_id) must reject duplicate dish entries in the same cart."""
    await _ensure_sample_restaurant_and_dish(db_session)
    user = User(is_eval=True, diet="veg", allergens=[], city="Bengaluru")
    db_session.add(user)
    await db_session.flush()

    cart = Cart(user_id=user.id, restaurant_id="R001")
    db_session.add(cart)
    await db_session.flush()

    db_session.add(CartItem(cart_id=cart.id, dish_id="D0001", quantity=1))
    await db_session.flush()

    with pytest.raises(IntegrityError):
        async with db_session.begin_nested():
            db_session.add(CartItem(cart_id=cart.id, dish_id="D0001", quantity=2))
            await db_session.flush()


@pytest.mark.asyncio
async def test_composite_confirmation_ownership_and_single_use(db_session: AsyncSession) -> None:
    """orders composite FK blocks cross-user confirmation_id and duplicate confirmation reuse."""
    await _ensure_sample_restaurant_and_dish(db_session)
    user_a = User(is_eval=True, diet="veg", allergens=[], city="Bengaluru")
    user_b = User(is_eval=True, diet="veg", allergens=[], city="Bengaluru")
    db_session.add_all([user_a, user_b])
    await db_session.flush()

    preview_a = OrderPreview(
        user_id=user_a.id,
        restaurant_id="R001",
        delivery_address="123 MG Road",
        delivery_lat=12.97,
        delivery_lng=77.59,
        cart_snapshot={"restaurant_id": "R001", "items": [{"dish_id": "D0001", "quantity": 1, "unit_price": 250}]},
        snapshot_hash="a" * 64,
        subtotal=250,
        delivery_fee=30,
        total=280,
        eta_minutes=25,
        requires_high_value_confirm=False,
        expires_at=datetime.now(UTC) + timedelta(minutes=5),
    )
    db_session.add(preview_a)
    await db_session.flush()

    # User B trying to use User A's confirmation_id must fail fk_orders_preview_user
    with pytest.raises(IntegrityError):
        async with db_session.begin_nested():
            db_session.add(
                Order(
                    user_id=user_b.id,
                    restaurant_id="R001",
                    confirmation_id=preview_a.confirmation_id,
                    delivery_address="123 MG Road",
                    delivery_lat=12.97,
                    delivery_lng=77.59,
                    subtotal=250,
                    delivery_fee=30,
                    total=280,
                    eta_minutes=25,
                    status="PLACED",
                )
            )
            await db_session.flush()

    # User A succeeds once
    db_session.add(
        Order(
            user_id=user_a.id,
            restaurant_id="R001",
            confirmation_id=preview_a.confirmation_id,
            delivery_address="123 MG Road",
            delivery_lat=12.97,
            delivery_lng=77.59,
            subtotal=250,
            delivery_fee=30,
            total=280,
            eta_minutes=25,
            status="PLACED",
        )
    )
    await db_session.flush()

    # Reusing the same confirmation_id must fail uq_orders_confirmation_id
    with pytest.raises(IntegrityError):
        async with db_session.begin_nested():
            db_session.add(
                Order(
                    user_id=user_a.id,
                    restaurant_id="R001",
                    confirmation_id=preview_a.confirmation_id,
                    delivery_address="123 MG Road",
                    delivery_lat=12.97,
                    delivery_lng=77.59,
                    subtotal=250,
                    delivery_fee=30,
                    total=280,
                    eta_minutes=25,
                    status="PLACED",
                )
            )
            await db_session.flush()


@pytest.mark.asyncio
async def test_high_value_order_amounts_cancellation_and_line_total(db_session: AsyncSession) -> None:
    """Verify high_value_confirmed_at, amounts, cancellation, line_total, and message role CHECKs."""
    await _ensure_sample_restaurant_and_dish(db_session)
    user = User(is_eval=True, diet="veg", allergens=[], city="Bengaluru")
    db_session.add(user)
    await db_session.flush()

    def make_preview(subtotal: int, fee: int = 30) -> OrderPreview:
        return OrderPreview(
            confirmation_id=uuid.uuid4(),
            user_id=user.id,
            restaurant_id="R001",
            delivery_address="123 MG Road",
            delivery_lat=12.97,
            delivery_lng=77.59,
            cart_snapshot={"restaurant_id": "R001", "items": []},
            snapshot_hash="b" * 64,
            subtotal=subtotal,
            delivery_fee=fee,
            total=subtotal + fee,
            eta_minutes=25,
            requires_high_value_confirm=(subtotal + fee) > 2000,
            expires_at=datetime.now(UTC) + timedelta(minutes=5),
        )

    p_high = make_preview(2000)  # total=2030 > 2000
    p_low = make_preview(500)    # total=530 <= 2000
    db_session.add_all([p_high, p_low])
    await db_session.flush()

    # total > 2000 without high_value_confirmed_at must fail
    with pytest.raises(IntegrityError):
        async with db_session.begin_nested():
            db_session.add(
                Order(
                    user_id=user.id,
                    restaurant_id="R001",
                    confirmation_id=p_high.confirmation_id,
                    delivery_address="123 MG Road",
                    delivery_lat=12.97,
                    delivery_lng=77.59,
                    subtotal=2000,
                    delivery_fee=30,
                    total=2030,
                    eta_minutes=25,
                    status="PLACED",
                    high_value_confirmed_at=None,
                )
            )
            await db_session.flush()

    # total <= 2000 with high_value_confirmed_at set must fail
    with pytest.raises(IntegrityError):
        async with db_session.begin_nested():
            db_session.add(
                Order(
                    user_id=user.id,
                    restaurant_id="R001",
                    confirmation_id=p_low.confirmation_id,
                    delivery_address="123 MG Road",
                    delivery_lat=12.97,
                    delivery_lng=77.59,
                    subtotal=500,
                    delivery_fee=30,
                    total=530,
                    eta_minutes=25,
                    status="PLACED",
                    high_value_confirmed_at=datetime.now(UTC),
                )
            )
            await db_session.flush()

    # Mismatched total != subtotal + delivery_fee must fail
    with pytest.raises(IntegrityError):
        async with db_session.begin_nested():
            db_session.add(
                Order(
                    user_id=user.id,
                    restaurant_id="R001",
                    confirmation_id=p_low.confirmation_id,
                    delivery_address="123 MG Road",
                    delivery_lat=12.97,
                    delivery_lng=77.59,
                    subtotal=500,
                    delivery_fee=30,
                    total=999,
                    eta_minutes=25,
                    status="PLACED",
                )
            )
            await db_session.flush()

    # CANCELLED without cancelled_at must fail
    with pytest.raises(IntegrityError):
        async with db_session.begin_nested():
            db_session.add(
                Order(
                    user_id=user.id,
                    restaurant_id="R001",
                    confirmation_id=p_low.confirmation_id,
                    delivery_address="123 MG Road",
                    delivery_lat=12.97,
                    delivery_lng=77.59,
                    subtotal=500,
                    delivery_fee=30,
                    total=530,
                    eta_minutes=25,
                    status="CANCELLED",
                    cancelled_at=None,
                )
            )
            await db_session.flush()

    # Valid high-value order succeeds
    valid_high_order = Order(
        user_id=user.id,
        restaurant_id="R001",
        confirmation_id=p_high.confirmation_id,
        delivery_address="123 MG Road",
        delivery_lat=12.97,
        delivery_lng=77.59,
        subtotal=2000,
        delivery_fee=30,
        total=2030,
        eta_minutes=25,
        status="PLACED",
        high_value_confirmed_at=datetime.now(UTC),
    )
    db_session.add(valid_high_order)
    await db_session.flush()

    # Mismatched order_items.line_total must fail
    with pytest.raises(IntegrityError):
        async with db_session.begin_nested():
            db_session.add(
                OrderItem(
                    order_id=valid_high_order.id,
                    dish_id="D0001",
                    dish_name="Test Dosa",
                    quantity=2,
                    unit_price=250,
                    line_total=999,
                )
            )
            await db_session.flush()

    # Invalid conversation_messages.role must fail
    conv = Conversation(user_id=user.id, state={})
    db_session.add(conv)
    await db_session.flush()
    with pytest.raises(IntegrityError):
        async with db_session.begin_nested():
            db_session.add(ConversationMessage(conversation_id=conv.id, role="system", content="bad"))
            await db_session.flush()
