"""Restaurant and dish catalog ORM models."""

from decimal import Decimal
from typing import TYPE_CHECKING

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Double,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    SmallInteger,
    String,
    Text,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.constants import VegType
from app.db.base import Base

if TYPE_CHECKING:
    from app.models.cart import Cart, CartItem

_VEG_TYPE_VALUES = ", ".join(f"'{v.value}'" for v in VegType)


class Restaurant(Base):
    """Restaurant catalog seeded from dataset (IDs R001-R120 preserved)."""

    __tablename__ = "restaurants"
    __table_args__ = (
        CheckConstraint("rating >= 0 AND rating <= 5", name="rating"),
        CheckConstraint("price_band BETWEEN 1 AND 4", name="price_band"),
        Index("ix_restaurants_city_open", "city", "is_open"),
        Index("ix_restaurants_cuisine", "cuisine"),
    )

    id: Mapped[str] = mapped_column(String(10), primary_key=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    city: Mapped[str] = mapped_column(String(100), nullable=False)
    cuisine: Mapped[str] = mapped_column(String(100), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    lat: Mapped[float] = mapped_column(Double, nullable=False)
    lng: Mapped[float] = mapped_column(Double, nullable=False)
    rating: Mapped[Decimal] = mapped_column(Numeric(2, 1), nullable=False)
    open_hours: Mapped[str] = mapped_column(String(50), nullable=False)
    is_open: Mapped[bool] = mapped_column(Boolean, nullable=False)
    price_band: Mapped[int] = mapped_column(SmallInteger, nullable=False)

    dishes: Mapped[list["Dish"]] = relationship(
        back_populates="restaurant", cascade="all, delete-orphan"
    )
    carts: Mapped[list["Cart"]] = relationship(back_populates="restaurant")


class Dish(Base):
    """Dish catalog seeded from dataset (IDs D0001-D3000 preserved)."""

    __tablename__ = "dishes"
    __table_args__ = (
        CheckConstraint(f"veg_type IN ({_VEG_TYPE_VALUES})", name="veg_type"),
        CheckConstraint("spice_level BETWEEN 0 AND 5", name="spice_level"),
        CheckConstraint("jsonb_typeof(allergens) = 'array'", name="allergens_array"),
        CheckConstraint("price > 0", name="price_pos"),
        CheckConstraint("prep_minutes > 0", name="prep_pos"),
        CheckConstraint("rating >= 0 AND rating <= 5", name="rating"),
        Index("ix_dishes_restaurant_id", "restaurant_id"),
        Index("ix_dishes_diet", "veg_type", "jain_friendly"),
        Index("ix_dishes_allergens_gin", "allergens", postgresql_using="gin"),
    )

    id: Mapped[str] = mapped_column(String(10), primary_key=True)
    restaurant_id: Mapped[str] = mapped_column(
        String(10), ForeignKey("restaurants.id", ondelete="CASCADE"), nullable=False
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    veg_type: Mapped[str] = mapped_column(String(20), nullable=False)
    jain_friendly: Mapped[bool] = mapped_column(Boolean, nullable=False)
    spice_level: Mapped[int] = mapped_column(Integer, nullable=False)
    allergens: Mapped[list[str]] = mapped_column(
        JSONB, nullable=False, server_default=text("'[]'::jsonb")
    )
    price: Mapped[int] = mapped_column(Integer, nullable=False)
    prep_minutes: Mapped[int] = mapped_column(Integer, nullable=False)
    rating: Mapped[Decimal] = mapped_column(Numeric(2, 1), nullable=False)

    restaurant: Mapped["Restaurant"] = relationship(back_populates="dishes")
    cart_items: Mapped[list["CartItem"]] = relationship(back_populates="dish")
