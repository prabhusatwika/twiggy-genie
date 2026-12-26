"""Offline metadata verification tests for all 11 approved SQLAlchemy models."""

import warnings

from sqlalchemy import CheckConstraint, ForeignKeyConstraint, String, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import configure_mappers

from app.models import (
    ApiToken,
    Base,
    Cart,
    CartItem,
    Conversation,
    ConversationMessage,
    Dish,
    Order,
    OrderItem,
    OrderPreview,
    Restaurant,
    User,
)

EXPECTED_TABLES = {
    "users",
    "api_tokens",
    "restaurants",
    "dishes",
    "carts",
    "cart_items",
    "order_previews",
    "orders",
    "order_items",
    "conversations",
    "conversation_messages",
}


def test_exact_eleven_tables_registered() -> None:
    """Base.metadata must register exactly the 11 approved tables."""
    assert set(Base.metadata.tables.keys()) == EXPECTED_TABLES


def test_mappers_configure_without_warnings() -> None:
    """All ORM relationships must configure cleanly without SAWarnings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        configure_mappers()
    assert caught == [], f"Unexpected mapper warnings: {[str(w.message) for w in caught]}"


def test_primary_keys_match_approved_types() -> None:
    """Runtime tables use UUID PKs; restaurants and dishes use VARCHAR(10) PKs."""
    tables = Base.metadata.tables
    for name in ("restaurants", "dishes"):
        pk_cols = list(tables[name].primary_key.columns)
        assert len(pk_cols) == 1
        assert pk_cols[0].name == "id"
        assert isinstance(pk_cols[0].type, String)

    expected_uuid_pk = {
        "users": "id",
        "api_tokens": "id",
        "carts": "id",
        "cart_items": "id",
        "order_previews": "confirmation_id",
        "orders": "id",
        "order_items": "id",
        "conversations": "id",
        "conversation_messages": "id",
    }
    for name, pk_col in expected_uuid_pk.items():
        pk_cols = list(tables[name].primary_key.columns)
        assert len(pk_cols) == 1
        assert pk_cols[0].name == pk_col
        assert isinstance(pk_cols[0].type, UUID)


def test_users_partial_unique_index_and_constraints() -> None:
    """users has partial unique email index, JSONB allergens, and eval/web CHECK."""
    users_tbl = Base.metadata.tables["users"]
    assert isinstance(users_tbl.c.allergens.type, JSONB)

    idx_by_name = {idx.name: idx for idx in users_tbl.indexes}
    assert "uq_users_email_not_null" in idx_by_name
    email_idx = idx_by_name["uq_users_email_not_null"]
    assert email_idx.unique is True
    assert "email IS NOT NULL" in str(email_idx.dialect_options["postgresql"]["where"])

    ck_names = {
        c.name for c in users_tbl.constraints if isinstance(c, CheckConstraint)
    }
    assert {"ck_users_diet", "ck_users_allergens_array", "ck_users_budget_pos", "ck_users_eval_vs_web"} <= ck_names


def test_dishes_gin_index_and_constraints() -> None:
    """dishes has JSONB allergens with GIN index and spice_level 0..5 CHECK."""
    dishes_tbl = Base.metadata.tables["dishes"]
    assert isinstance(dishes_tbl.c.allergens.type, JSONB)

    idx_by_name = {idx.name: idx for idx in dishes_tbl.indexes}
    assert "ix_dishes_allergens_gin" in idx_by_name
    assert idx_by_name["ix_dishes_allergens_gin"].dialect_options["postgresql"]["using"] == "gin"

    ck_by_name = {
        c.name: str(c.sqltext)
        for c in dishes_tbl.constraints
        if isinstance(c, CheckConstraint)
    }
    assert "ck_dishes_spice_level" in ck_by_name
    assert "BETWEEN 0 AND 5" in ck_by_name["ck_dishes_spice_level"]
    assert "ck_dishes_veg_type" in ck_by_name


def test_cart_items_no_redundant_index() -> None:
    """cart_items must have UNIQUE(cart_id, dish_id) and no redundant ix_cart_items_cart_id."""
    cart_items_tbl = Base.metadata.tables["cart_items"]
    idx_names = {idx.name for idx in cart_items_tbl.indexes}
    assert "ix_cart_items_cart_id" not in idx_names

    uq_cols = {
        tuple(c.name for c in uq.columns)
        for uq in cart_items_tbl.constraints
        if isinstance(uq, UniqueConstraint)
    }
    assert ("cart_id", "dish_id") in uq_cols


def test_order_confirmation_composite_fk_and_high_value_constraint() -> None:
    """orders enforces composite FK to order_previews(confirmation_id, user_id) and high_value_confirmed_at."""
    previews_tbl = Base.metadata.tables["order_previews"]
    orders_tbl = Base.metadata.tables["orders"]

    preview_uqs = {
        tuple(c.name for c in uq.columns)
        for uq in previews_tbl.constraints
        if isinstance(uq, UniqueConstraint)
    }
    assert ("confirmation_id", "user_id") in preview_uqs

    composite_fks = [
        fk
        for fk in orders_tbl.constraints
        if isinstance(fk, ForeignKeyConstraint) and len(fk.elements) == 2
    ]
    assert len(composite_fks) == 1
    fk = composite_fks[0]
    assert fk.name == "fk_orders_preview_user"
    assert [e.parent.name for e in fk.elements] == ["confirmation_id", "user_id"]
    assert [e.target_fullname for e in fk.elements] == [
        "order_previews.confirmation_id",
        "order_previews.user_id",
    ]

    assert "high_value_confirmed_at" in orders_tbl.c
    ck_by_name = {
        c.name: str(c.sqltext)
        for c in orders_tbl.constraints
        if isinstance(c, CheckConstraint)
    }
    assert "ck_orders_high_value_confirm" in ck_by_name
    assert "2000" in ck_by_name["ck_orders_high_value_confirm"]
    assert "ck_orders_status" in ck_by_name
    assert "ck_orders_cancelled_at" in ck_by_name


def test_relationships_present() -> None:
    """Key ORM relationships exist on all model classes."""
    assert hasattr(User, "tokens") and hasattr(User, "cart") and hasattr(User, "orders")
    assert hasattr(ApiToken, "user")
    assert hasattr(Restaurant, "dishes") and hasattr(Dish, "restaurant")
    assert hasattr(Cart, "items") and hasattr(CartItem, "dish")
    assert hasattr(OrderPreview, "order") and hasattr(Order, "preview") and hasattr(Order, "items")
    assert hasattr(OrderItem, "order")
    assert hasattr(Conversation, "messages") and hasattr(ConversationMessage, "conversation")
