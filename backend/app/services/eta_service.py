"""Deterministic distance-based delivery ETA calculations."""

import math
from collections.abc import Sequence

from app.core.constants import CITY_COORDINATES

EARTH_RADIUS_KM: float = 6371.0
COURIER_SPEED_KMH: float = 25.0
DISPATCH_BUFFER_MINUTES: int = 5

_CITY_COORD_LOOKUP: dict[str, tuple[float, float]] = {
    city.casefold(): coords for city, coords in CITY_COORDINATES.items()
}


class UnsupportedLocationError(ValueError):
    """Raised when neither valid coordinates nor a supported city fallback exist."""


def haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Compute great-circle distance in kilometers between two WGS84 points."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lng2 - lng1)

    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )
    a_clamped = min(1.0, max(0.0, a))
    return 2.0 * EARTH_RADIUS_KM * math.asin(math.sqrt(a_clamped))


def resolve_delivery_coordinates(
    *,
    city: str,
    user_lat: float | None = None,
    user_lng: float | None = None,
) -> tuple[float, float, bool]:
    """Return (lat, lng, used_city_fallback), rejecting unsupported locations."""
    if (user_lat is None) != (user_lng is None):
        raise UnsupportedLocationError(
            "Both user_lat and user_lng must be provided together."
        )

    if user_lat is not None and user_lng is not None:
        if not (-90.0 <= user_lat <= 90.0) or not (-180.0 <= user_lng <= 180.0):
            raise UnsupportedLocationError("User coordinates are out of valid range.")
        return user_lat, user_lng, False

    key = city.strip().casefold()
    coords = _CITY_COORD_LOOKUP.get(key)
    if coords is None:
        raise UnsupportedLocationError(
            f"Unsupported city '{city}' with no explicit delivery coordinates."
        )
    return coords[0], coords[1], True


def calculate_travel_minutes(distance_km: float) -> int:
    """Convert distance in km to integer courier travel minutes at 25 km/h."""
    if distance_km < 0:
        raise ValueError("distance_km cannot be negative.")
    if distance_km == 0:
        return 0
    return math.ceil((distance_km / COURIER_SPEED_KMH) * 60.0)


def calculate_delivery_eta(
    *,
    restaurant_lat: float,
    restaurant_lng: float,
    delivery_lat: float,
    delivery_lng: float,
    prep_minutes: int,
) -> int:
    """Compute delivery ETA for a single prep time: prep + travel + 5-min buffer."""
    if prep_minutes <= 0:
        raise ValueError("prep_minutes must be positive.")
    distance_km = haversine_km(
        restaurant_lat, restaurant_lng, delivery_lat, delivery_lng
    )
    travel_minutes = calculate_travel_minutes(distance_km)
    return prep_minutes + travel_minutes + DISPATCH_BUFFER_MINUTES


def calculate_discovery_eta(
    *,
    restaurant_lat: float,
    restaurant_lng: float,
    delivery_lat: float,
    delivery_lng: float,
    compatible_prep_minutes: Sequence[int],
) -> int:
    """Compute estimated discovery ETA using the minimum compatible dish prep time."""
    if not compatible_prep_minutes:
        raise ValueError("compatible_prep_minutes must not be empty.")
    min_prep = min(compatible_prep_minutes)
    return calculate_delivery_eta(
        restaurant_lat=restaurant_lat,
        restaurant_lng=restaurant_lng,
        delivery_lat=delivery_lat,
        delivery_lng=delivery_lng,
        prep_minutes=min_prep,
    )


def calculate_multi_item_eta(
    *,
    restaurant_lat: float,
    restaurant_lng: float,
    delivery_lat: float,
    delivery_lng: float,
    item_prep_minutes: Sequence[int],
) -> int:
    """Compute actual order/cart ETA using the maximum selected dish prep time."""
    if not item_prep_minutes:
        raise ValueError("item_prep_minutes must not be empty.")
    if any(p <= 0 for p in item_prep_minutes):
        raise ValueError("All item_prep_minutes values must be positive.")
    max_prep = max(item_prep_minutes)
    return calculate_delivery_eta(
        restaurant_lat=restaurant_lat,
        restaurant_lng=restaurant_lng,
        delivery_lat=delivery_lat,
        delivery_lng=delivery_lng,
        prep_minutes=max_prep,
    )
