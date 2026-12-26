"""Protected REST endpoints for shopping cart operations."""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_user
from app.db.session import get_db
from app.models.user import User
from app.schemas.cart import AddToCartRequest, CartResponse, UpdateCartItemRequest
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
from app.services.eta_service import UnsupportedLocationError

router = APIRouter(prefix="/api/cart", tags=["cart"])


@router.get("", response_model=CartResponse)
async def get_user_cart(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> CartResponse:
    """View the authenticated user's cart with live prices and ETA."""
    try:
        return await view_cart(db, current_user)
    except UnsupportedLocationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/items", response_model=CartResponse)
async def add_item_to_cart(
    payload: AddToCartRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> CartResponse:
    """Add a dish to the authenticated user's cart."""
    try:
        return await add_to_cart(
            db,
            current_user,
            dish_id=payload.dish_id,
            quantity=payload.quantity,
            replace_cart=payload.replace_cart,
        )
    except DishNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except CartRestaurantConflictError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except (RestaurantClosedError, DishIncompatibleError, UnsupportedLocationError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.patch("/items/{dish_id}", response_model=CartResponse)
async def patch_cart_item(
    dish_id: str,
    payload: UpdateCartItemRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> CartResponse:
    """Update quantity of a dish in the authenticated user's cart (0 removes it)."""
    try:
        return await update_cart_item(
            db, current_user, dish_id=dish_id, quantity=payload.quantity
        )
    except CartItemNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except (RestaurantClosedError, DishIncompatibleError, UnsupportedLocationError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.delete("/items/{dish_id}", response_model=CartResponse)
async def delete_cart_item(
    dish_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> CartResponse:
    """Remove a dish from the authenticated user's cart."""
    try:
        return await remove_cart_item(db, current_user, dish_id=dish_id)
    except CartItemNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.delete("", response_model=CartResponse)
async def delete_entire_cart(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> CartResponse:
    """Clear all items from the authenticated user's cart."""
    return await clear_cart(db, current_user)
