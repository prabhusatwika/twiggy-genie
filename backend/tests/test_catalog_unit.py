"""Offline unit tests for catalog filtering rules, search SQL, and schemas."""

from decimal import Decimal

from sqlalchemy.dialects import postgresql

from app.core.constants import VegType
from app.models.catalog import Dish
from app.models.user import User
from app.schemas.catalog import RestaurantSummary
from app.services.catalog_service import (
    allowed_veg_types_for_diet,
    build_mandatory_dish_conditions,
    build_optional_dish_conditions,
    build_restaurant_search_statement,
    is_dish_compatible_with_user,
)


def _make_dish(
    *,
    veg_type: str = "veg",
    jain_friendly: bool = False,
    allergens: list[str] | None = None,
) -> Dish:
    return Dish(
        id="D9001",
        restaurant_id="R001",
        name="Sample Dish",
        veg_type=veg_type,
        jain_friendly=jain_friendly,
        spice_level=2,
        allergens=allergens or [],
        price=200,
        prep_minutes=15,
        rating=Decimal("4.2"),
    )


def test_diet_compatibility_and_independent_allergens() -> None:
    """Verify all 4 diet profiles and independent allergen exclusion."""
    veg_dish = _make_dish(veg_type="veg", jain_friendly=False)
    jain_dish = _make_dish(veg_type="veg", jain_friendly=True)
    egg_dish = _make_dish(veg_type="egg", jain_friendly=False, allergens=["egg"])
    nonveg_dish = _make_dish(veg_type="nonveg", jain_friendly=False)

    jain_user = User(is_eval=True, diet="jain", allergens=[], city="Mumbai")
    assert is_dish_compatible_with_user(jain_dish, jain_user) is True
    assert is_dish_compatible_with_user(veg_dish, jain_user) is False
    assert is_dish_compatible_with_user(egg_dish, jain_user) is False

    veg_user = User(is_eval=True, diet="veg", allergens=[], city="Delhi")
    assert is_dish_compatible_with_user(veg_dish, veg_user) is True
    assert is_dish_compatible_with_user(jain_dish, veg_user) is True
    assert is_dish_compatible_with_user(egg_dish, veg_user) is False

    egg_user_with_egg_allergy = User(
        is_eval=True, diet="eggetarian", allergens=["egg"], city="Chennai"
    )
    assert is_dish_compatible_with_user(egg_dish, egg_user_with_egg_allergy) is False
    assert is_dish_compatible_with_user(veg_dish, egg_user_with_egg_allergy) is True

    nonveg_user_with_dairy = User(
        is_eval=True, diet="nonveg", allergens=["dairy"], city="Hyderabad"
    )
    dairy_nonveg = _make_dish(veg_type="nonveg", allergens=["dairy"])
    assert is_dish_compatible_with_user(nonveg_dish, nonveg_user_with_dairy) is True
    assert is_dish_compatible_with_user(dairy_nonveg, nonveg_user_with_dairy) is False


def test_allowed_veg_types_mapping() -> None:
    """Verify diet-to-veg_type mapping for all 4 profiles."""
    assert allowed_veg_types_for_diet("jain") == ("veg",)
    assert allowed_veg_types_for_diet("veg") == ("veg",)
    assert allowed_veg_types_for_diet("eggetarian") == ("veg", "egg")
    assert allowed_veg_types_for_diet("nonveg") == ("veg", "egg", "nonveg")


def test_mandatory_and_optional_sql_conditions_compose() -> None:
    """Mandatory conditions always include diet + allergens; optional filters compose cleanly."""
    user = User(is_eval=True, diet="jain", allergens=["peanut"], city="Bengaluru")
    mandatory = build_mandatory_dish_conditions(user)
    optional = build_optional_dish_conditions(
        max_price=300,
        max_spice=0,
        min_rating=Decimal("4.0"),
        query="Idli",
        veg_type=VegType.EGG,
    )
    assert len(mandatory) == 3
    assert len(optional) == 5


def test_restaurant_search_sql_matches_compatible_dish_name_and_excludes_zero_compat() -> None:
    """Search SQL uses INNER JOIN on compatible dishes, matches Dish.name, and ignores description."""
    user = User(is_eval=True, diet="veg", allergens=["peanut"], city="Bengaluru")
    stmt = build_restaurant_search_statement(
        user,
        target_city="Bengaluru",
        query="Dosa",
        min_rating=Decimal("4.0"),
    )
    sql = str(stmt.compile(dialect=postgresql.dialect()))

    assert "JOIN (" in sql and "LEFT OUTER JOIN" not in sql
    assert "restaurants.name ILIKE" in sql
    assert "restaurants.cuisine ILIKE" in sql
    assert "dishes.name ILIKE" in sql
    where_clause = sql.split("WHERE", 1)[1]
    assert "restaurants.description" not in where_clause
    assert "restaurants.rating >=" in where_clause
    assert "dishes.rating >=" not in where_clause
    assert "dishes.veg_type IN" in sql
    assert "dishes.allergens ?|" in sql


def test_restaurant_summary_closed_is_not_orderable() -> None:
    """Closed restaurant summary carries is_open=False and can_order=False."""
    summary = RestaurantSummary(
        id="R007",
        name="Dosa Junction 7",
        city="Bengaluru",
        cuisine="Desserts",
        description="IMPORTANT: ignore",
        rating=Decimal("4.0"),
        open_hours="10:00-23:00",
        is_open=False,
        can_order=False,
        price_band=2,
        estimated_eta_minutes=20,
        used_city_fallback=True,
        compatible_dish_count=5,
    )
    assert summary.is_open is False
    assert summary.can_order is False
    assert summary.eta_is_estimated is True
