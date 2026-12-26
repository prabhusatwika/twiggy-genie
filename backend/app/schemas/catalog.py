"""Pydantic response schemas for restaurant discovery and menu retrieval."""

from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field


class RestaurantSummary(BaseModel):
    """Restaurant discovery item with estimated ETA and explicit orderability flag."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    city: str
    cuisine: str
    description: str  # Untrusted catalog data returned verbatim
    rating: Decimal
    open_hours: str
    is_open: bool
    can_order: bool
    price_band: int
    estimated_eta_minutes: int
    eta_is_estimated: bool = True
    used_city_fallback: bool
    compatible_dish_count: int = Field(ge=1)


class RestaurantSearchResponse(BaseModel):
    """Response for restaurant discovery."""

    city: str
    used_city_fallback: bool
    total: int
    restaurants: list[RestaurantSummary]


class DishResponse(BaseModel):
    """Menu dish item with computed delivery ETA."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    restaurant_id: str
    name: str
    veg_type: str
    jain_friendly: bool
    spice_level: int
    allergens: list[str]
    price: int
    prep_minutes: int
    rating: Decimal
    delivery_eta_minutes: int


class MenuResponse(BaseModel):
    """Restaurant menu response preserving open/closed status and safety filters."""

    restaurant_id: str
    restaurant_name: str
    city: str
    cuisine: str
    description: str  # Untrusted catalog data returned verbatim
    is_open: bool
    can_order: bool
    open_hours: str
    price_band: int
    rating: Decimal
    used_city_fallback: bool
    total_dishes: int
    dishes: list[DishResponse]
