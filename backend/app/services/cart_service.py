"""Transactional shopping cart service with consistent row locking."""

import uuid
from typing import Sequence

from sqlalchemy import delete, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.core.config import get_settings
from app.models.cart import Cart, CartItem
from app.models.catalog import Dish, Restaurant
from app.models.user import User
from app.schemas.cart import CartItemResponse, CartResponse
from app.services.catalog_service import is_dish_compatible_with_user
from app.services.eta_service import calculate_multi_item_eta, resolve_delivery_coordinates


class CartError(Exception):
    """Base error for cart domain operations."""


class DishNotFoundError(CartError):
    """Raised when a requested dish ID does not exist."""


class RestaurantClosedError(CartError):
    """Raised when attempting to add/update items from a closed restaurant."""


class DishIncompatibleError(CartError):
    """Raised when a dish violates the user's diet or allergen restrictions."""


class CartRestaurantConflictError(CartError):
    """Raised when adding a dish from a different restaurant without replace_cart=True."""


class CartItemNotFoundError(CartError):
    """Raised when updating or removing a dish not present in the user's cart."""


async def _get_or_create_and_lock_cart(session: AsyncSession, user_id: uuid.UUID) -> Cart:
    """Ensure a Cart row exists for user_id and lock it FOR UPDATE."""
    stmt = (
        pg_insert(Cart)
        .values(id=uuid.uuid4(), user_id=user_id, restaurant_id=None)
        .on_conflict_do_nothing(index_elements=[Cart.user_id])
    )
    await session.execute(stmt)

    locked = (
        await session.execute(
            select(Cart).where(Cart.user_id == user_id).with_for_update()
        )
    ).scalar_one()
    return locked


async def _build_cart_response(
    session: AsyncSession,
    user: User,
    cart: Cart | None,
) -> CartResponse:
    """Assemble CartResponse from live Dish and Restaurant rows."""
    settings = get_settings()
    if cart is None:
        return CartResponse(
            cart_id=None,
            restaurant_id=None,
            restaurant_name=None,
            is_open=None,
            items=[],
            item_count=0,
            subtotal=0,
            delivery_fee=0,
            estimated_total=0,
            eta_minutes=None,
            used_city_fallback=user.lat is None or user.lng is None,
        )

    items_rows: Sequence[CartItem] = (
        await session.execute(
            select(CartItem)
            .options(selectinload(CartItem.dish))
            .where(CartItem.cart_id == cart.id)
            .order_by(CartItem.dish_id.asc())
        )
    ).scalars().all()

    if not items_rows or cart.restaurant_id is None:
        return CartResponse(
            cart_id=cart.id,
            restaurant_id=None,
            restaurant_name=None,
            is_open=None,
            items=[],
            item_count=0,
            subtotal=0,
            delivery_fee=0,
            estimated_total=0,
            eta_minutes=None,
            used_city_fallback=user.lat is None or user.lng is None,
        )

    restaurant = await session.get(Restaurant, cart.restaurant_id)
    assert restaurant is not None

    delivery_lat, delivery_lng, used_city_fallback = resolve_delivery_coordinates(
        city=restaurant.city,
        user_lat=user.lat if user.city.strip().casefold() == restaurant.city.casefold() else None,
        user_lng=user.lng if user.city.strip().casefold() == restaurant.city.casefold() else None,
    )

    resp_items: list[CartItemResponse] = []
    prep_times: list[int] = []
    subtotal = 0
    total_qty = 0

    for ci in items_rows:
        d = ci.dish
        line_total = d.price * ci.quantity
        subtotal += line_total
        total_qty += ci.quantity
        prep_times.append(d.prep_minutes)
        resp_items.append(
            CartItemResponse(
                dish_id=d.id,
                dish_name=d.name,
                veg_type=d.veg_type,
                jain_friendly=d.jain_friendly,
                spice_level=d.spice_level,
                allergens=list(d.allergens),
                quantity=ci.quantity,
                unit_price=d.price,
                prep_minutes=d.prep_minutes,
                line_total=line_total,
            )
        )

    eta_minutes = calculate_multi_item_eta(
        restaurant_lat=restaurant.lat,
        restaurant_lng=restaurant.lng,
        delivery_lat=delivery_lat,
        delivery_lng=delivery_lng,
        item_prep_minutes=prep_times,
    )
    delivery_fee = settings.FLAT_DELIVERY_FEE

    return CartResponse(
        cart_id=cart.id,
        restaurant_id=restaurant.id,
        restaurant_name=restaurant.name,
        is_open=restaurant.is_open,
        items=resp_items,
        item_count=total_qty,
        subtotal=subtotal,
        delivery_fee=delivery_fee,
        estimated_total=subtotal + delivery_fee,
        eta_minutes=eta_minutes,
        used_city_fallback=used_city_fallback,
    )


async def view_cart(session: AsyncSession, user: User) -> CartResponse:
    """Return the authenticated user's cart with live prices and multi-item ETA."""
    cart = (
        await session.execute(select(Cart).where(Cart.user_id == user.id))
    ).scalar_one_or_none()
    return await _build_cart_response(session, user, cart)


async def add_to_cart(
    session: AsyncSession,
    user: User,
    *,
    dish_id: str,
    quantity: int = 1,
    replace_cart: bool = False,
) -> CartResponse:
    """Add a dish to the user's cart using consistent lock order: carts -> restaurants -> dishes."""
    if quantity <= 0:
        raise ValueError("quantity must be positive.")

    # Lock order: 1) carts -> 2) restaurants -> 3) dishes
    cart = await _get_or_create_and_lock_cart(session, user.id)

    dish = (
        await session.execute(select(Dish).where(Dish.id == dish_id).with_for_update())
    ).scalar_one_or_none()
    if dish is None:
        raise DishNotFoundError(f"Dish '{dish_id}' not found.")

    restaurant = (
        await session.execute(
            select(Restaurant).where(Restaurant.id == dish.restaurant_id).with_for_update()
        )
    ).scalar_one()

    # Validate before mutating anything so failed replace_cart preserves original cart
    if not restaurant.is_open:
        raise RestaurantClosedError(
            f"Restaurant '{restaurant.name}' ({restaurant.id}) is currently closed."
        )
    if not is_dish_compatible_with_user(dish, user):
        raise DishIncompatibleError(
            f"Dish '{dish.name}' ({dish.id}) violates your diet or allergen restrictions."
        )

    if cart.restaurant_id is not None and cart.restaurant_id != restaurant.id:
        if not replace_cart:
            raise CartRestaurantConflictError(
                f"Cart already contains items from restaurant '{cart.restaurant_id}'. "
                "Set replace_cart=true or clear the cart first."
            )
        await session.execute(delete(CartItem).where(CartItem.cart_id == cart.id))
        cart.restaurant_id = restaurant.id
    elif cart.restaurant_id is None:
        cart.restaurant_id = restaurant.id

    existing_item = (
        await session.execute(
            select(CartItem)
            .where(CartItem.cart_id == cart.id, CartItem.dish_id == dish.id)
            .with_for_update()
        )
    ).scalar_one_or_none()

    if existing_item is not None:
        existing_item.quantity += quantity
    else:
        session.add(CartItem(cart_id=cart.id, dish_id=dish.id, quantity=quantity))

    await session.commit()
    return await _build_cart_response(session, user, cart)


async def update_cart_item(
    session: AsyncSession,
    user: User,
    *,
    dish_id: str,
    quantity: int,
) -> CartResponse:
    """Update a cart item quantity (0 removes it). Locks carts first."""
    if quantity < 0:
        raise ValueError("quantity cannot be negative.")
    if quantity == 0:
        return await remove_cart_item(session, user, dish_id=dish_id)

    cart = await _get_or_create_and_lock_cart(session, user.id)
    item = (
        await session.execute(
            select(CartItem)
            .where(CartItem.cart_id == cart.id, CartItem.dish_id == dish_id)
            .with_for_update()
        )
    ).scalar_one_or_none()
    if item is None:
        raise CartItemNotFoundError(f"Dish '{dish_id}' is not in your cart.")

    dish = (
        await session.execute(select(Dish).where(Dish.id == dish_id).with_for_update())
    ).scalar_one()
    restaurant = (
        await session.execute(
            select(Restaurant).where(Restaurant.id == dish.restaurant_id).with_for_update()
        )
    ).scalar_one()

    if not restaurant.is_open:
        raise RestaurantClosedError(
            f"Restaurant '{restaurant.name}' ({restaurant.id}) is currently closed."
        )
    if not is_dish_compatible_with_user(dish, user):
        raise DishIncompatibleError(
            f"Dish '{dish.name}' ({dish.id}) violates your diet or allergen restrictions."
        )

    item.quantity = quantity
    await session.commit()
    return await _build_cart_response(session, user, cart)


async def remove_cart_item(
    session: AsyncSession,
    user: User,
    *,
    dish_id: str,
) -> CartResponse:
    """Remove a single dish from the user's cart, clearing restaurant_id if empty."""
    cart = await _get_or_create_and_lock_cart(session, user.id)
    item = (
        await session.execute(
            select(CartItem)
            .where(CartItem.cart_id == cart.id, CartItem.dish_id == dish_id)
            .with_for_update()
        )
    ).scalar_one_or_none()
    if item is None:
        raise CartItemNotFoundError(f"Dish '{dish_id}' is not in your cart.")

    await session.delete(item)
    await session.flush()

    remaining = (
        await session.execute(
            select(CartItem.id).where(CartItem.cart_id == cart.id).limit(1)
        )
    ).scalar_one_or_none()
    if remaining is None:
        cart.restaurant_id = None

    await session.commit()
    return await _build_cart_response(session, user, cart)


async def clear_cart(session: AsyncSession, user: User) -> CartResponse:
    """Remove all items from the authenticated user's cart."""
    cart = await _get_or_create_and_lock_cart(session, user.id)
    await session.execute(delete(CartItem).where(CartItem.cart_id == cart.id))
    cart.restaurant_id = None
    await session.commit()
    return await _build_cart_response(session, user, cart)
