"""Pydantic schemas for shopping cart operations."""

import uuid

from pydantic import BaseModel, Field


class AddToCartRequest(BaseModel):
    """Request payload for adding a dish to the authenticated user's cart."""

    dish_id: str = Field(..., min_length=1, max_length=10)
    quantity: int = Field(default=1, gt=0, le=50)
    replace_cart: bool = False


class UpdateCartItemRequest(BaseModel):
    """Request payload for updating a cart item's quantity (0 removes it)."""

    quantity: int = Field(..., ge=0, le=50)


class CartItemResponse(BaseModel):
    """Single item in the cart priced from live database values."""

    dish_id: str
    dish_name: str
    veg_type: str
    jain_friendly: bool
    spice_level: int
    allergens: list[str]
    quantity: int
    unit_price: int
    prep_minutes: int
    line_total: int


class CartResponse(BaseModel):
    """Authenticated user's shopping cart with live totals and multi-item ETA."""

    cart_id: uuid.UUID | None
    restaurant_id: str | None
    restaurant_name: str | None
    is_open: bool | None
    items: list[CartItemResponse]
    item_count: int
    subtotal: int
    delivery_fee: int
    estimated_total: int
    eta_minutes: int | None
    used_city_fallback: bool
