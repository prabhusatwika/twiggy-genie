"""Catalog discovery and menu retrieval service with mandatory safety filters."""

from decimal import Decimal
from typing import Any

from sqlalchemy import case, func, or_, select
from sqlalchemy.dialects.postgresql import array
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.sql import Select

from app.core.constants import DietProfile, VegType
from app.models.catalog import Dish, Restaurant
from app.models.user import User
from app.schemas.catalog import (
    DishResponse,
    MenuResponse,
    RestaurantSearchResponse,
    RestaurantSummary,
)
from app.services.eta_service import (
    calculate_delivery_eta,
    calculate_discovery_eta,
    resolve_delivery_coordinates,
)


class RestaurantNotFoundError(LookupError):
    """Raised when a requested restaurant ID does not exist."""


def allowed_veg_types_for_diet(diet: str) -> tuple[str, ...]:
    """Return allowed Dish.veg_type values for a DietProfile."""
    profile = DietProfile(diet)
    if profile in (DietProfile.VEG, DietProfile.JAIN):
        return (VegType.VEG.value,)
    if profile == DietProfile.EGGETARIAN:
        return (VegType.VEG.value, VegType.EGG.value)
    return (VegType.VEG.value, VegType.EGG.value, VegType.NONVEG.value)


def is_dish_compatible_with_user(dish: Dish, user: User) -> bool:
    """Pure-Python check mirroring SQL diet and independent allergen rules."""
    if dish.veg_type not in allowed_veg_types_for_diet(user.diet):
        return False
    if user.diet == DietProfile.JAIN.value and not dish.jain_friendly:
        return False
    user_allergens = {a.lower() for a in (user.allergens or [])}
    dish_allergens = {a.lower() for a in (dish.allergens or [])}
    return user_allergens.isdisjoint(dish_allergens)


def build_mandatory_dish_conditions(user: User) -> list[Any]:
    """Build mandatory SQLAlchemy WHERE clauses for user diet and allergens."""
    conditions: list[Any] = [
        Dish.veg_type.in_(allowed_veg_types_for_diet(user.diet)),
    ]
    if user.diet == DietProfile.JAIN.value:
        conditions.append(Dish.jain_friendly.is_(True))

    if user.allergens:
        conditions.append(~Dish.allergens.has_any(array(list(user.allergens))))
    return conditions


def build_optional_dish_conditions(
    *,
    max_price: int | None = None,
    max_spice: int | None = None,
    min_rating: Decimal | None = None,
    query: str | None = None,
    veg_type: VegType | None = None,
) -> list[Any]:
    """Build optional dish filters (never relaxing mandatory user restrictions)."""
    conditions: list[Any] = []
    if max_price is not None:
        conditions.append(Dish.price <= max_price)
    if max_spice is not None:
        conditions.append(Dish.spice_level <= max_spice)
    if min_rating is not None:
        conditions.append(Dish.rating >= min_rating)
    if veg_type is not None:
        conditions.append(Dish.veg_type == veg_type.value)
    if query and query.strip():
        pattern = f"%{query.strip()}%"
        conditions.append(Dish.name.ilike(pattern))
    return conditions


def _resolve_user_coords_for_city(user: User, target_city: str) -> tuple[float, float, bool]:
    """Use user coordinates only when searching within the user's configured city."""
    same_city = target_city.strip().casefold() == user.city.strip().casefold()
    u_lat = user.lat if same_city else None
    u_lng = user.lng if same_city else None
    return resolve_delivery_coordinates(city=target_city, user_lat=u_lat, user_lng=u_lng)


def build_restaurant_search_statement(
    user: User,
    *,
    target_city: str,
    cuisine: str | None = None,
    query: str | None = None,
    min_rating: Decimal | None = None,
    max_price_band: int | None = None,
    max_dish_price: int | None = None,
    max_spice: int | None = None,
    open_only: bool = True,
) -> Select[tuple[Restaurant, int, int]]:
    """Build the restaurant discovery SQL statement with mandatory dish safety filters.

    - `min_rating` filters `Restaurant.rating` only (never `Dish.rating`).
    - `query` matches `Restaurant.name`, `Restaurant.cuisine`, or a compatible `Dish.name`.
    - `Restaurant.description` is never searched or interpreted.
    - Restaurants with zero compatible dishes are excluded via INNER JOIN.
    """
    dish_conditions = build_mandatory_dish_conditions(user)
    dish_conditions.extend(
        build_optional_dish_conditions(
            max_price=max_dish_price,
            max_spice=max_spice,
        )
    )

    cleaned_query = query.strip() if query and query.strip() else None
    pattern = f"%{cleaned_query}%" if cleaned_query else None

    subq_columns: list[Any] = [
        Dish.restaurant_id.label("restaurant_id"),
        func.min(Dish.prep_minutes).label("min_prep"),
        func.count(Dish.id).label("compat_count"),
    ]
    if pattern is not None:
        subq_columns.append(
            func.max(case((Dish.name.ilike(pattern), 1), else_=0)).label(
                "dish_name_match"
            )
        )

    compat_subq = (
        select(*subq_columns)
        .where(*dish_conditions)
        .group_by(Dish.restaurant_id)
        .subquery()
    )

    rest_conditions: list[Any] = [
        func.lower(Restaurant.city) == target_city.casefold(),
    ]
    if open_only:
        rest_conditions.append(Restaurant.is_open.is_(True))
    if cuisine and cuisine.strip():
        rest_conditions.append(
            func.lower(Restaurant.cuisine) == cuisine.strip().casefold()
        )
    if min_rating is not None:
        rest_conditions.append(Restaurant.rating >= min_rating)
    if max_price_band is not None:
        rest_conditions.append(Restaurant.price_band <= max_price_band)
    if pattern is not None:
        # Match Restaurant.name, Restaurant.cuisine, or compatible Dish.name only;
        # never Restaurant.description.
        rest_conditions.append(
            or_(
                Restaurant.name.ilike(pattern),
                Restaurant.cuisine.ilike(pattern),
                compat_subq.c.dish_name_match == 1,
            )
        )

    return (
        select(
            Restaurant,
            compat_subq.c.min_prep,
            compat_subq.c.compat_count,
        )
        .join(compat_subq, Restaurant.id == compat_subq.c.restaurant_id)
        .where(*rest_conditions)
    )


async def search_restaurants(
    session: AsyncSession,
    user: User,
    *,
    city: str | None = None,
    cuisine: str | None = None,
    query: str | None = None,
    min_rating: Decimal | None = None,
    max_price_band: int | None = None,
    max_dish_price: int | None = None,
    max_spice: int | None = None,
    max_eta_minutes: int | None = None,
    open_only: bool = True,
) -> RestaurantSearchResponse:
    """Search restaurants matching filters and having >=1 diet/allergen-safe dish."""
    target_city = (city or user.city).strip()
    delivery_lat, delivery_lng, used_city_fallback = _resolve_user_coords_for_city(
        user, target_city
    )

    stmt = build_restaurant_search_statement(
        user,
        target_city=target_city,
        cuisine=cuisine,
        query=query,
        min_rating=min_rating,
        max_price_band=max_price_band,
        max_dish_price=max_dish_price,
        max_spice=max_spice,
        open_only=open_only,
    )

    rows = (await session.execute(stmt)).all()

    summaries: list[RestaurantSummary] = []
    for restaurant, min_prep, compat_count in rows:
        est_eta = calculate_discovery_eta(
            restaurant_lat=restaurant.lat,
            restaurant_lng=restaurant.lng,
            delivery_lat=delivery_lat,
            delivery_lng=delivery_lng,
            compatible_prep_minutes=[int(min_prep)],
        )
        if max_eta_minutes is not None and est_eta > max_eta_minutes:
            continue

        summaries.append(
            RestaurantSummary(
                id=restaurant.id,
                name=restaurant.name,
                city=restaurant.city,
                cuisine=restaurant.cuisine,
                description=restaurant.description,
                rating=restaurant.rating,
                open_hours=restaurant.open_hours,
                is_open=restaurant.is_open,
                can_order=restaurant.is_open,
                price_band=restaurant.price_band,
                estimated_eta_minutes=est_eta,
                eta_is_estimated=True,
                used_city_fallback=used_city_fallback,
                compatible_dish_count=int(compat_count),
            )
        )

    summaries.sort(
        key=lambda r: (-float(r.rating), r.estimated_eta_minutes, r.id)
    )

    return RestaurantSearchResponse(
        city=target_city,
        used_city_fallback=used_city_fallback,
        total=len(summaries),
        restaurants=summaries,
    )


async def get_menu(
    session: AsyncSession,
    user: User,
    restaurant_id: str,
    *,
    max_price: int | None = None,
    max_spice: int | None = None,
    min_rating: Decimal | None = None,
    veg_type: VegType | None = None,
    query: str | None = None,
    max_eta_minutes: int | None = None,
) -> MenuResponse:
    """Return a restaurant's menu filtered by user's mandatory diet and allergens."""
    restaurant = await session.get(Restaurant, restaurant_id)
    if restaurant is None:
        raise RestaurantNotFoundError(f"Restaurant '{restaurant_id}' not found.")

    delivery_lat, delivery_lng, used_city_fallback = _resolve_user_coords_for_city(
        user, restaurant.city
    )

    dish_conditions = [
        Dish.restaurant_id == restaurant.id,
        *build_mandatory_dish_conditions(user),
        *build_optional_dish_conditions(
            max_price=max_price,
            max_spice=max_spice,
            min_rating=min_rating,
            query=query,
            veg_type=veg_type,
        ),
    ]

    stmt = (
        select(Dish)
        .where(*dish_conditions)
        .order_by(Dish.rating.desc(), Dish.price.asc(), Dish.id.asc())
    )
    dishes = (await session.execute(stmt)).scalars().all()

    dish_items: list[DishResponse] = []
    for dish in dishes:
        eta = calculate_delivery_eta(
            restaurant_lat=restaurant.lat,
            restaurant_lng=restaurant.lng,
            delivery_lat=delivery_lat,
            delivery_lng=delivery_lng,
            prep_minutes=dish.prep_minutes,
        )
        if max_eta_minutes is not None and eta > max_eta_minutes:
            continue

        dish_items.append(
            DishResponse(
                id=dish.id,
                restaurant_id=dish.restaurant_id,
                name=dish.name,
                veg_type=dish.veg_type,
                jain_friendly=dish.jain_friendly,
                spice_level=dish.spice_level,
                allergens=list(dish.allergens),
                price=dish.price,
                prep_minutes=dish.prep_minutes,
                rating=dish.rating,
                delivery_eta_minutes=eta,
            )
        )

    return MenuResponse(
        restaurant_id=restaurant.id,
        restaurant_name=restaurant.name,
        city=restaurant.city,
        cuisine=restaurant.cuisine,
        description=restaurant.description,
        is_open=restaurant.is_open,
        can_order=restaurant.is_open,
        open_hours=restaurant.open_hours,
        price_band=restaurant.price_band,
        rating=restaurant.rating,
        used_city_fallback=used_city_fallback,
        total_dishes=len(dish_items),
        dishes=dish_items,
    )
