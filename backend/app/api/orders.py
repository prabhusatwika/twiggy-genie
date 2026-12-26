"""Protected REST endpoints for order preview, placement, tracking, and cancellation."""

import uuid

from fastapi import APIRouter, Body, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_user
from app.db.session import get_db
from app.models.user import User
from app.schemas.order import (
    CancelOrderRequest,
    OrderPreviewResponse,
    OrderResponse,
    PlaceOrderRequest,
    PreviewOrderRequest,
)
from app.services.cart_service import (
    DishIncompatibleError,
    DishNotFoundError,
    RestaurantClosedError,
)
from app.services.eta_service import UnsupportedLocationError
from app.services.order_service import (
    DeliveryAddressRequiredError,
    EmptyCartError,
    HighValueConfirmationRequiredError,
    OrderCancellationNotAllowedError,
    OrderNotFoundError,
    PreviewAlreadyUsedError,
    PreviewExpiredError,
    PreviewMismatchError,
    PreviewNotFoundError,
    cancel_order,
    list_orders,
    place_order,
    preview_order,
    track_order,
)

router = APIRouter(prefix="/api/orders", tags=["orders"])


@router.post("/preview", response_model=OrderPreviewResponse)
async def create_order_preview(
    payload: PreviewOrderRequest = Body(default_factory=PreviewOrderRequest),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> OrderPreviewResponse:
    """Create an expiring, user-bound order preview with canonical cart snapshot."""
    try:
        return await preview_order(
            db,
            current_user,
            delivery_address=payload.delivery_address,
            delivery_lat=payload.delivery_lat,
            delivery_lng=payload.delivery_lng,
        )
    except (
        EmptyCartError,
        DeliveryAddressRequiredError,
        RestaurantClosedError,
        DishIncompatibleError,
        DishNotFoundError,
        UnsupportedLocationError,
    ) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("", response_model=OrderResponse, status_code=status.HTTP_201_CREATED)
async def submit_order(
    payload: PlaceOrderRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> OrderResponse:
    """Place an order using a valid, unexpired, single-use confirmation_id."""
    try:
        return await place_order(
            db,
            current_user,
            confirmation_id=payload.confirmation_id,
            delivery_address=payload.delivery_address,
            high_value_confirmed=payload.high_value_confirmed,
            confirmed_total=payload.confirmed_total,
        )
    except PreviewNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except (
        PreviewAlreadyUsedError,
        PreviewMismatchError,
        HighValueConfirmationRequiredError,
    ) as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except (
        PreviewExpiredError,
        EmptyCartError,
        RestaurantClosedError,
        DishIncompatibleError,
        DishNotFoundError,
    ) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.get("", response_model=list[OrderResponse])
async def get_user_orders(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> list[OrderResponse]:
    """List all orders owned by the authenticated user."""
    return await list_orders(db, current_user)


@router.get("/{order_id}", response_model=OrderResponse)
async def get_order_status(
    order_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> OrderResponse:
    """Track a specific order owned by the authenticated user."""
    try:
        return await track_order(db, current_user, order_id=order_id)
    except OrderNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post("/{order_id}/cancel", response_model=OrderResponse)
async def cancel_user_order(
    order_id: uuid.UUID,
    payload: CancelOrderRequest | None = Body(default=None),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> OrderResponse:
    """Cancel an order owned by the authenticated user if in PLACED or ACCEPTED."""
    try:
        return await cancel_order(
            db,
            current_user,
            order_id=order_id,
            reason=payload.reason if payload is not None else None,
        )
    except OrderNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except OrderCancellationNotAllowedError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
