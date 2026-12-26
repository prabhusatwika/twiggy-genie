"""Order preview and atomic order placement service.

Consistent checkout lock order (preserving cart_service's carts -> dishes -> restaurants):
    1. carts (FOR UPDATE)
    2. order_previews (FOR UPDATE, during place_order)
    3. dishes (FOR UPDATE, sorted by Dish.id ASC)
    4. restaurants (FOR UPDATE)
"""

import hashlib
import json
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.core.config import get_settings
from app.core.constants import HIGH_VALUE_ORDER_THRESHOLD_INR, OrderStatus
from app.models.cart import Cart, CartItem
from app.models.catalog import Dish, Restaurant
from app.models.order import Order, OrderItem, OrderPreview
from app.models.user import User
from app.schemas.order import (
    OrderItemResponse,
    OrderPreviewResponse,
    OrderResponse,
    PreviewOrderItem,
)
from app.services.cart_service import (
    DishIncompatibleError,
    DishNotFoundError,
    RestaurantClosedError,
)
from app.services.catalog_service import is_dish_compatible_with_user
from app.services.eta_service import calculate_multi_item_eta, resolve_delivery_coordinates


class OrderError(Exception):
    """Base error for order domain operations."""


class EmptyCartError(OrderError):
    """Raised when previewing or placing an order with an empty cart."""


class DeliveryAddressRequiredError(OrderError):
    """Raised when neither request nor user profile supplies a delivery address."""


class PreviewNotFoundError(OrderError):
    """Raised when confirmation_id does not exist for the authenticated user."""


class PreviewExpiredError(OrderError):
    """Raised when an order preview has passed its 5-minute expiry."""


class PreviewAlreadyUsedError(OrderError):
    """Raised when a confirmation_id has already been consumed."""


class PreviewMismatchError(OrderError):
    """Raised when cart items, prices, restaurant, or address changed after preview."""


class HighValueConfirmationRequiredError(OrderError):
    """Raised when an order above Rs 2,000 lacks explicit confirmation for its exact total."""


class OrderNotFoundError(OrderError):
    """Raised when an order ID does not exist for the authenticated user."""


class OrderCancellationNotAllowedError(OrderError):
    """Raised when cancellation is attempted outside PLACED or ACCEPTED."""


class InvalidOrderTransitionError(OrderError):
    """Raised when an order status transition is invalid or skipped."""


CANCELLABLE_ORDER_STATUSES: frozenset[str] = frozenset(
    {OrderStatus.PLACED.value, OrderStatus.ACCEPTED.value}
)

VALID_ORDER_TRANSITIONS: dict[str, str] = {
    OrderStatus.PLACED.value: OrderStatus.ACCEPTED.value,
    OrderStatus.ACCEPTED.value: OrderStatus.PREPARING.value,
    OrderStatus.PREPARING.value: OrderStatus.OUT_FOR_DELIVERY.value,
    OrderStatus.OUT_FOR_DELIVERY.value: OrderStatus.DELIVERED.value,
}


def _to_order_response(order: Order) -> OrderResponse:
    return OrderResponse(
        id=order.id,
        restaurant_id=order.restaurant_id,
        confirmation_id=order.confirmation_id,
        delivery_address=order.delivery_address,
        subtotal=order.subtotal,
        delivery_fee=order.delivery_fee,
        total=order.total,
        eta_minutes=order.eta_minutes,
        status=order.status,
        high_value_confirmed_at=order.high_value_confirmed_at,
        cancel_reason=order.cancel_reason,
        cancelled_at=order.cancelled_at,
        created_at=order.created_at,
        items=[OrderItemResponse.model_validate(oi) for oi in order.items],
    )


def build_canonical_snapshot_and_hash(
    *,
    restaurant_id: str,
    delivery_address: str,
    delivery_lat: float,
    delivery_lng: float,
    delivery_fee: int,
    items: list[tuple[str, int, int]],
) -> tuple[dict[str, Any], str]:
    """Build deterministic canonical snapshot dict and SHA-256 hex digest.

    `items` is a sequence of (dish_id, quantity, unit_price).
    """
    sorted_items = sorted(items, key=lambda x: x[0])
    snapshot: dict[str, Any] = {
        "restaurant_id": restaurant_id,
        "delivery_address": delivery_address.strip(),
        "delivery_lat": round(delivery_lat, 6),
        "delivery_lng": round(delivery_lng, 6),
        "delivery_fee": delivery_fee,
        "items": [
            {"dish_id": d_id, "quantity": qty, "unit_price": price}
            for d_id, qty, price in sorted_items
        ],
    }
    canonical = json.dumps(snapshot, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return snapshot, digest


def _resolve_address(user: User, request_address: str | None) -> str:
    candidate = request_address if request_address is not None else user.default_address
    cleaned = (candidate or "").strip()
    if not cleaned:
        raise DeliveryAddressRequiredError(
            "A delivery address is required in the request or user profile."
        )
    return cleaned


async def preview_order(
    session: AsyncSession,
    user: User,
    *,
    delivery_address: str | None = None,
    delivery_lat: float | None = None,
    delivery_lng: float | None = None,
) -> OrderPreviewResponse:
    """Validate cart and create an expiring, single-use OrderPreview."""
    settings = get_settings()
    resolved_address = _resolve_address(user, delivery_address)

    # Lock order: 1) carts
    cart = (
        await session.execute(
            select(Cart).where(Cart.user_id == user.id).with_for_update()
        )
    ).scalar_one_or_none()
    if cart is None or cart.restaurant_id is None:
        raise EmptyCartError("Cannot preview order: cart is empty.")

    cart_items = (
        await session.execute(
            select(CartItem)
            .where(CartItem.cart_id == cart.id)
            .order_by(CartItem.dish_id.asc())
        )
    ).scalars().all()
    if not cart_items:
        raise EmptyCartError("Cannot preview order: cart is empty.")

    # Lock order: 3) dishes (sorted by id ASC) -> 4) restaurants
    dish_ids = [ci.dish_id for ci in cart_items]
    dishes = (
        await session.execute(
            select(Dish)
            .where(Dish.id.in_(dish_ids))
            .order_by(Dish.id.asc())
            .with_for_update()
        )
    ).scalars().all()
    dish_by_id = {d.id: d for d in dishes}

    restaurant = (
        await session.execute(
            select(Restaurant)
            .where(Restaurant.id == cart.restaurant_id)
            .with_for_update()
        )
    ).scalar_one()

    if not restaurant.is_open:
        raise RestaurantClosedError(
            f"Restaurant '{restaurant.name}' ({restaurant.id}) is currently closed."
        )

    # Resolve delivery coordinates
    same_city = restaurant.city.strip().casefold() == user.city.strip().casefold()
    u_lat = delivery_lat if delivery_lat is not None else (user.lat if same_city else None)
    u_lng = delivery_lng if delivery_lng is not None else (user.lng if same_city else None)
    resolved_lat, resolved_lng, _ = resolve_delivery_coordinates(
        city=restaurant.city, user_lat=u_lat, user_lng=u_lng
    )

    preview_items: list[PreviewOrderItem] = []
    snapshot_tuples: list[tuple[str, int, int]] = []
    prep_times: list[int] = []
    subtotal = 0

    for ci in cart_items:
        dish = dish_by_id.get(ci.dish_id)
        if dish is None:
            raise DishNotFoundError(f"Dish '{ci.dish_id}' is no longer available.")
        if not is_dish_compatible_with_user(dish, user):
            raise DishIncompatibleError(
                f"Dish '{dish.name}' ({dish.id}) violates your diet or allergen restrictions."
            )
        line_total = dish.price * ci.quantity
        subtotal += line_total
        prep_times.append(dish.prep_minutes)
        snapshot_tuples.append((dish.id, ci.quantity, dish.price))
        preview_items.append(
            PreviewOrderItem(
                dish_id=dish.id,
                dish_name=dish.name,
                quantity=ci.quantity,
                unit_price=dish.price,
                line_total=line_total,
            )
        )

    delivery_fee = settings.FLAT_DELIVERY_FEE
    total = subtotal + delivery_fee
    eta_minutes = calculate_multi_item_eta(
        restaurant_lat=restaurant.lat,
        restaurant_lng=restaurant.lng,
        delivery_lat=resolved_lat,
        delivery_lng=resolved_lng,
        item_prep_minutes=prep_times,
    )

    snapshot, snapshot_hash = build_canonical_snapshot_and_hash(
        restaurant_id=restaurant.id,
        delivery_address=resolved_address,
        delivery_lat=resolved_lat,
        delivery_lng=resolved_lng,
        delivery_fee=delivery_fee,
        items=snapshot_tuples,
    )

    now = datetime.now(UTC)
    expires_at = now + timedelta(seconds=settings.PREVIEW_EXPIRE_SECONDS)
    requires_high_value = total > HIGH_VALUE_ORDER_THRESHOLD_INR

    preview = OrderPreview(
        confirmation_id=uuid.uuid4(),
        user_id=user.id,
        restaurant_id=restaurant.id,
        delivery_address=resolved_address,
        delivery_lat=resolved_lat,
        delivery_lng=resolved_lng,
        cart_snapshot=snapshot,
        snapshot_hash=snapshot_hash,
        subtotal=subtotal,
        delivery_fee=delivery_fee,
        total=total,
        eta_minutes=eta_minutes,
        requires_high_value_confirm=requires_high_value,
        expires_at=expires_at,
    )
    session.add(preview)
    await session.commit()

    return OrderPreviewResponse(
        confirmation_id=preview.confirmation_id,
        restaurant_id=restaurant.id,
        restaurant_name=restaurant.name,
        delivery_address=preview.delivery_address,
        items=preview_items,
        subtotal=subtotal,
        delivery_fee=delivery_fee,
        total=total,
        eta_minutes=eta_minutes,
        requires_high_value_confirm=requires_high_value,
        expires_at=expires_at,
        snapshot_hash=snapshot_hash,
    )


async def place_order(
    session: AsyncSession,
    user: User,
    *,
    confirmation_id: uuid.UUID,
    delivery_address: str | None = None,
    high_value_confirmed: bool = False,
    confirmed_total: int | None = None,
) -> OrderResponse:
    """Atomically validate preview + live cart and place an order.

    Lock order: 1) carts -> 2) order_previews -> 3) dishes (sorted) -> 4) restaurants.
    """
    settings = get_settings()

    # 1) Lock carts
    cart = (
        await session.execute(
            select(Cart).where(Cart.user_id == user.id).with_for_update()
        )
    ).scalar_one_or_none()

    # 2) Lock order_previews (owned by authenticated user)
    preview = (
        await session.execute(
            select(OrderPreview)
            .where(
                OrderPreview.confirmation_id == confirmation_id,
                OrderPreview.user_id == user.id,
            )
            .with_for_update()
        )
    ).scalar_one_or_none()
    if preview is None:
        raise PreviewNotFoundError("Invalid or unknown confirmation_id.")

    now = datetime.now(UTC)
    if preview.used_at is not None:
        raise PreviewAlreadyUsedError("This confirmation_id has already been used.")
    if preview.expires_at <= now:
        raise PreviewExpiredError("This confirmation_id has expired.")

    if delivery_address is not None and delivery_address.strip() != preview.delivery_address:
        raise PreviewMismatchError(
            "Delivery address changed since preview; please request a new preview."
        )

    if cart is None or cart.restaurant_id != preview.restaurant_id:
        raise PreviewMismatchError(
            "Cart no longer matches the previewed restaurant; please request a new preview."
        )

    cart_items = (
        await session.execute(
            select(CartItem)
            .where(CartItem.cart_id == cart.id)
            .order_by(CartItem.dish_id.asc())
        )
    ).scalars().all()
    if not cart_items:
        raise EmptyCartError("Cannot place order: cart is empty.")

    # 3) Lock dishes (sorted by id ASC) -> 4) Lock restaurant
    dish_ids = [ci.dish_id for ci in cart_items]
    dishes = (
        await session.execute(
            select(Dish)
            .where(Dish.id.in_(dish_ids))
            .order_by(Dish.id.asc())
            .with_for_update()
        )
    ).scalars().all()
    dish_by_id = {d.id: d for d in dishes}

    restaurant = (
        await session.execute(
            select(Restaurant)
            .where(Restaurant.id == cart.restaurant_id)
            .with_for_update()
        )
    ).scalar_one()

    if not restaurant.is_open:
        raise RestaurantClosedError(
            f"Restaurant '{restaurant.name}' ({restaurant.id}) is currently closed."
        )

    live_tuples: list[tuple[str, int, int]] = []
    order_item_models: list[OrderItem] = []
    live_subtotal = 0

    for ci in cart_items:
        dish = dish_by_id.get(ci.dish_id)
        if dish is None:
            raise DishNotFoundError(f"Dish '{ci.dish_id}' is no longer available.")
        if not is_dish_compatible_with_user(dish, user):
            raise DishIncompatibleError(
                f"Dish '{dish.name}' ({dish.id}) violates your diet or allergen restrictions."
            )
        line_total = dish.price * ci.quantity
        live_subtotal += line_total
        live_tuples.append((dish.id, ci.quantity, dish.price))
        order_item_models.append(
            OrderItem(
                dish_id=dish.id,
                dish_name=dish.name,
                quantity=ci.quantity,
                unit_price=dish.price,
                line_total=line_total,
            )
        )

    live_fee = settings.FLAT_DELIVERY_FEE
    _, live_hash = build_canonical_snapshot_and_hash(
        restaurant_id=restaurant.id,
        delivery_address=preview.delivery_address,
        delivery_lat=preview.delivery_lat,
        delivery_lng=preview.delivery_lng,
        delivery_fee=live_fee,
        items=live_tuples,
    )
    if live_hash != preview.snapshot_hash:
        raise PreviewMismatchError(
            "Cart items or prices changed since preview; please request a new preview."
        )

    live_total = live_subtotal + live_fee
    high_value_ts: datetime | None = None
    if live_total > HIGH_VALUE_ORDER_THRESHOLD_INR:
        if not high_value_confirmed or confirmed_total is None:
            raise HighValueConfirmationRequiredError(
                f"Order total Rs {live_total} exceeds Rs {HIGH_VALUE_ORDER_THRESHOLD_INR} "
                "and requires explicit high_value_confirmed=True and exact confirmed_total."
            )
        if confirmed_total != live_total:
            raise HighValueConfirmationRequiredError(
                "High-value confirmation total does not match the validated preview total."
            )
        high_value_ts = now

    order = Order(
        user_id=user.id,
        restaurant_id=restaurant.id,
        confirmation_id=preview.confirmation_id,
        delivery_address=preview.delivery_address,
        delivery_lat=preview.delivery_lat,
        delivery_lng=preview.delivery_lng,
        subtotal=live_subtotal,
        delivery_fee=live_fee,
        total=live_total,
        eta_minutes=preview.eta_minutes,
        status=OrderStatus.PLACED.value,
        high_value_confirmed_at=high_value_ts,
        items=order_item_models,
    )
    session.add(order)
    preview.used_at = now

    await session.execute(delete(CartItem).where(CartItem.cart_id == cart.id))
    cart.restaurant_id = None

    await session.commit()

    return _to_order_response(order)


def _reconcile_order_lifecycle(
    order: Order,
    *,
    now: datetime | None = None,
) -> bool:
    """Advance an order sequentially through VALID_ORDER_TRANSITIONS based on elapsed time.

    Thresholds are cumulative seconds elapsed since Order.created_at.
    Never advances CANCELLED or DELIVERED orders or skips transition validation.
    """
    settings = get_settings()
    if not settings.ORDER_SIMULATOR_ENABLED:
        return False
    if order.status in {OrderStatus.DELIVERED.value, OrderStatus.CANCELLED.value}:
        return False

    current_time = now or datetime.now(UTC)
    created_at = order.created_at
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=UTC)
    elapsed_seconds = max(0.0, (current_time - created_at).total_seconds())

    cumulative_thresholds = {
        OrderStatus.ACCEPTED.value: settings.ORDER_ACCEPT_SECONDS,
        OrderStatus.PREPARING.value: settings.ORDER_PREPARE_SECONDS,
        OrderStatus.OUT_FOR_DELIVERY.value: settings.ORDER_OUT_FOR_DELIVERY_SECONDS,
        OrderStatus.DELIVERED.value: settings.ORDER_DELIVER_SECONDS,
    }

    changed = False
    while True:
        expected_next = VALID_ORDER_TRANSITIONS.get(order.status)
        if expected_next is None:
            break
        threshold = cumulative_thresholds.get(expected_next)
        if threshold is None or elapsed_seconds < threshold:
            break
        order.status = expected_next
        order.updated_at = current_time
        changed = True
    return changed


async def list_orders(session: AsyncSession, user: User) -> list[OrderResponse]:
    """List all orders belonging exclusively to the authenticated user, reconciling lifecycle."""
    stmt = (
        select(Order)
        .options(selectinload(Order.items))
        .where(Order.user_id == user.id)
        .order_by(Order.created_at.desc())
        .with_for_update()
    )
    orders = (await session.execute(stmt)).scalars().all()
    if any(_reconcile_order_lifecycle(o) for o in orders):
        await session.commit()
    return [_to_order_response(o) for o in orders]


async def track_order(
    session: AsyncSession,
    user: User,
    *,
    order_id: uuid.UUID,
) -> OrderResponse:
    """Retrieve current status and immutable items for an order owned by user."""
    stmt = (
        select(Order)
        .options(selectinload(Order.items))
        .where(Order.id == order_id, Order.user_id == user.id)
        .with_for_update()
    )
    order = (await session.execute(stmt)).scalar_one_or_none()
    if order is None:
        raise OrderNotFoundError(f"Order '{order_id}' not found.")
    if _reconcile_order_lifecycle(order):
        await session.commit()
    return _to_order_response(order)


async def cancel_order(
    session: AsyncSession,
    user: User,
    *,
    order_id: uuid.UUID,
    reason: str | None = None,
) -> OrderResponse:
    """Cancel an order owned by user if status is PLACED or ACCEPTED (locked FOR UPDATE)."""
    stmt = (
        select(Order)
        .options(selectinload(Order.items))
        .where(Order.id == order_id, Order.user_id == user.id)
        .with_for_update()
    )
    order = (await session.execute(stmt)).scalar_one_or_none()
    if order is None:
        raise OrderNotFoundError(f"Order '{order_id}' not found.")

    progressed = _reconcile_order_lifecycle(order)

    if order.status not in CANCELLABLE_ORDER_STATUSES:
        if progressed:
            await session.commit()
        raise OrderCancellationNotAllowedError(
            f"Cannot cancel order in status '{order.status}'. "
            "Cancellation is only allowed in PLACED or ACCEPTED."
        )

    order.status = OrderStatus.CANCELLED.value
    order.cancelled_at = datetime.now(UTC)
    order.updated_at = order.cancelled_at
    order.cancel_reason = reason.strip() if reason and reason.strip() else None

    await session.commit()
    return _to_order_response(order)


async def advance_order_status(
    session: AsyncSession,
    *,
    order_id: uuid.UUID,
    target_status: OrderStatus,
) -> OrderResponse:
    """Internal service helper for valid lifecycle transitions (locked FOR UPDATE)."""
    stmt = (
        select(Order)
        .options(selectinload(Order.items))
        .where(Order.id == order_id)
        .with_for_update()
    )
    order = (await session.execute(stmt)).scalar_one_or_none()
    if order is None:
        raise OrderNotFoundError(f"Order '{order_id}' not found.")

    expected_next = VALID_ORDER_TRANSITIONS.get(order.status)
    if expected_next != target_status.value:
        raise InvalidOrderTransitionError(
            f"Invalid transition from '{order.status}' to '{target_status.value}'."
        )

    order.status = target_status.value
    await session.commit()
    return _to_order_response(order)
