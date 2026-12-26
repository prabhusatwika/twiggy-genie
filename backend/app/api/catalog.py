"""Protected REST endpoints for restaurant discovery and menu retrieval."""

from decimal import Decimal

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_user
from app.core.constants import VegType
from app.db.session import get_db
from app.models.user import User
from app.schemas.catalog import MenuResponse, RestaurantSearchResponse
from app.services.catalog_service import (
    RestaurantNotFoundError,
    get_menu,
    search_restaurants,
)
from app.services.eta_service import UnsupportedLocationError

router = APIRouter(prefix="/api/restaurants", tags=["catalog"])


@router.get("", response_model=RestaurantSearchResponse)
async def list_restaurants(
    city: str | None = Query(default=None, min_length=1, max_length=100),
    cuisine: str | None = Query(default=None, min_length=1, max_length=100),
    query: str | None = Query(default=None, min_length=1, max_length=100),
    min_rating: Decimal | None = Query(default=None, ge=0, le=5),
    max_price_band: int | None = Query(default=None, ge=1, le=4),
    max_dish_price: int | None = Query(default=None, gt=0),
    max_spice: int | None = Query(default=None, ge=0, le=5),
    max_eta_minutes: int | None = Query(default=None, gt=0),
    open_only: bool = Query(default=True),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> RestaurantSearchResponse:
    """Search restaurants matching filters and the user's mandatory diet/allergens."""
    try:
        return await search_restaurants(
            db,
            current_user,
            city=city,
            cuisine=cuisine,
            query=query,
            min_rating=min_rating,
            max_price_band=max_price_band,
            max_dish_price=max_dish_price,
            max_spice=max_spice,
            max_eta_minutes=max_eta_minutes,
            open_only=open_only,
        )
    except UnsupportedLocationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


@router.get("/{restaurant_id}/menu", response_model=MenuResponse)
async def read_restaurant_menu(
    restaurant_id: str,
    max_price: int | None = Query(default=None, gt=0),
    max_spice: int | None = Query(default=None, ge=0, le=5),
    min_rating: Decimal | None = Query(default=None, ge=0, le=5),
    veg_type: VegType | None = Query(default=None),
    query: str | None = Query(default=None, min_length=1, max_length=100),
    max_eta_minutes: int | None = Query(default=None, gt=0),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> MenuResponse:
    """Retrieve a restaurant's menu filtered by the user's diet and allergens."""
    try:
        return await get_menu(
            db,
            current_user,
            restaurant_id,
            max_price=max_price,
            max_spice=max_spice,
            min_rating=min_rating,
            veg_type=veg_type,
            query=query,
            max_eta_minutes=max_eta_minutes,
        )
    except RestaurantNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Restaurant '{restaurant_id}' not found.",
        ) from exc
    except UnsupportedLocationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
