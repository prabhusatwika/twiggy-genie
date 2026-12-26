"""Offline unit tests for deterministic Haversine and delivery ETA calculations."""

import math

import pytest

from app.core.constants import CITY_COORDINATES
from app.services.eta_service import (
    DISPATCH_BUFFER_MINUTES,
    UnsupportedLocationError,
    calculate_delivery_eta,
    calculate_discovery_eta,
    calculate_multi_item_eta,
    calculate_travel_minutes,
    haversine_km,
    resolve_delivery_coordinates,
)


def test_haversine_zero_and_known_distance() -> None:
    """Identical points give 0 km; Bengaluru->Hyderabad matches known ~500 km."""
    assert haversine_km(12.9716, 77.5946, 12.9716, 77.5946) == 0.0

    blr = CITY_COORDINATES["Bengaluru"]
    hyd = CITY_COORDINATES["Hyderabad"]
    dist = haversine_km(blr[0], blr[1], hyd[0], hyd[1])
    assert 490.0 <= dist <= 510.0


def test_resolve_delivery_coordinates_explicit_and_fallback() -> None:
    """Explicit user coords bypass fallback; missing coords use case-insensitive city fallback."""
    lat, lng, fallback = resolve_delivery_coordinates(
        city="Bengaluru", user_lat=13.0, user_lng=77.6
    )
    assert (lat, lng, fallback) == (13.0, 77.6, False)

    lat2, lng2, fallback2 = resolve_delivery_coordinates(city="  hyderabad ")
    assert (lat2, lng2) == CITY_COORDINATES["Hyderabad"]
    assert fallback2 is True


def test_resolve_delivery_coordinates_rejects_partial_or_unsupported() -> None:
    """Partial coordinates, out-of-range coordinates, and unknown cities must fail."""
    with pytest.raises(UnsupportedLocationError):
        resolve_delivery_coordinates(city="Bengaluru", user_lat=12.9, user_lng=None)

    with pytest.raises(UnsupportedLocationError):
        resolve_delivery_coordinates(city="Bengaluru", user_lat=95.0, user_lng=77.5)

    with pytest.raises(UnsupportedLocationError):
        resolve_delivery_coordinates(city="Atlantis")


def test_travel_minutes_and_single_item_eta() -> None:
    """Travel time rounds up at 25 km/h and adds 5-minute dispatch buffer."""
    assert calculate_travel_minutes(0.0) == 0
    # 5 km at 25 km/h = 12 minutes exactly
    assert calculate_travel_minutes(5.0) == 12
    # 5.1 km at 25 km/h = 12.24 -> ceil = 13 minutes
    assert calculate_travel_minutes(5.1) == 13

    # Identical coordinates -> 0 travel + 5 buffer + 15 prep = 20
    eta = calculate_delivery_eta(
        restaurant_lat=12.9716,
        restaurant_lng=77.5946,
        delivery_lat=12.9716,
        delivery_lng=77.5946,
        prep_minutes=15,
    )
    assert eta == 15 + DISPATCH_BUFFER_MINUTES


def test_discovery_eta_uses_min_prep_while_multi_item_uses_max_prep() -> None:
    """Discovery ETA uses min(prep); multi-item cart/order ETA uses max(prep)."""
    prep_times = [10, 18, 25]
    disc_eta = calculate_discovery_eta(
        restaurant_lat=12.9716,
        restaurant_lng=77.5946,
        delivery_lat=12.9716,
        delivery_lng=77.5946,
        compatible_prep_minutes=prep_times,
    )
    cart_eta = calculate_multi_item_eta(
        restaurant_lat=12.9716,
        restaurant_lng=77.5946,
        delivery_lat=12.9716,
        delivery_lng=77.5946,
        item_prep_minutes=prep_times,
    )
    assert disc_eta == 10 + DISPATCH_BUFFER_MINUTES
    assert cart_eta == 25 + DISPATCH_BUFFER_MINUTES


def test_eta_rejects_empty_or_non_positive_prep() -> None:
    """Empty prep sequences and non-positive prep_minutes must raise ValueError."""
    with pytest.raises(ValueError):
        calculate_delivery_eta(
            restaurant_lat=12.97,
            restaurant_lng=77.59,
            delivery_lat=12.97,
            delivery_lng=77.59,
            prep_minutes=0,
        )
    with pytest.raises(ValueError):
        calculate_discovery_eta(
            restaurant_lat=12.97,
            restaurant_lng=77.59,
            delivery_lat=12.97,
            delivery_lng=77.59,
            compatible_prep_minutes=[],
        )
    with pytest.raises(ValueError):
        calculate_multi_item_eta(
            restaurant_lat=12.97,
            restaurant_lng=77.59,
            delivery_lat=12.97,
            delivery_lng=77.59,
            item_prep_minutes=[10, 0],
        )
