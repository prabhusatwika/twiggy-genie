"""Pydantic schemas for order preview, placement, and order history."""

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class PreviewOrderRequest(BaseModel):
    """Request payload for creating an expiring order preview."""

    delivery_address: str | None = Field(default=None, min_length=1, max_length=500)
    delivery_lat: float | None = Field(default=None, ge=-90.0, le=90.0)
    delivery_lng: float | None = Field(default=None, ge=-180.0, le=180.0)


class PreviewOrderItem(BaseModel):
    """Itemized line in an order preview."""

    dish_id: str
    dish_name: str
    quantity: int
    unit_price: int
    line_total: int


class OrderPreviewResponse(BaseModel):
    """Server-generated order preview with expiring confirmation ID."""

    confirmation_id: uuid.UUID
    restaurant_id: str
    restaurant_name: str
    delivery_address: str
    items: list[PreviewOrderItem]
    subtotal: int
    delivery_fee: int
    total: int
    eta_minutes: int
    requires_high_value_confirm: bool
    expires_at: datetime
    snapshot_hash: str


class PlaceOrderRequest(BaseModel):
    """Request payload for confirming and placing an order."""

    confirmation_id: uuid.UUID
    delivery_address: str | None = Field(default=None, min_length=1, max_length=500)
    high_value_confirmed: bool = False
    confirmed_total: int | None = Field(default=None, gt=0)


class CancelOrderRequest(BaseModel):
    """Optional request payload when cancelling an order."""

    reason: str | None = Field(default=None, max_length=500)


class OrderItemResponse(BaseModel):
    """Immutable historical order item snapshot."""

    model_config = ConfigDict(from_attributes=True)

    dish_id: str
    dish_name: str
    quantity: int
    unit_price: int
    line_total: int


class OrderResponse(BaseModel):
    """Confirmed order response."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    restaurant_id: str
    confirmation_id: uuid.UUID
    delivery_address: str
    subtotal: int
    delivery_fee: int
    total: int
    eta_minutes: int
    status: str
    high_value_confirmed_at: datetime | None
    cancel_reason: str | None
    cancelled_at: datetime | None
    created_at: datetime
    items: list[OrderItemResponse]
