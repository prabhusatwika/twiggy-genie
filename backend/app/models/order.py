"""Order preview, order, and immutable order item ORM models."""

import uuid
from datetime import datetime
from typing import TYPE_CHECKING, Any

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Double,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    desc,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.constants import HIGH_VALUE_ORDER_THRESHOLD_INR, OrderStatus
from app.db.base import Base

if TYPE_CHECKING:
    from app.models.catalog import Dish, Restaurant
    from app.models.user import User

_ORDER_STATUS_VALUES = ", ".join(f"'{s.value}'" for s in OrderStatus)


class OrderPreview(Base):
    """Expiring, single-use, user-bound order preview and cart snapshot."""

    __tablename__ = "order_previews"
    __table_args__ = (
        UniqueConstraint("confirmation_id", "user_id", name="uq_order_previews_conf_user"),
        CheckConstraint("jsonb_typeof(cart_snapshot) = 'object'", name="snapshot_obj"),
        CheckConstraint(
            "subtotal > 0 AND delivery_fee >= 0 AND total = subtotal + delivery_fee",
            name="amounts",
        ),
        CheckConstraint("eta_minutes > 0", name="eta_pos"),
        Index("ix_order_previews_user_expires", "user_id", "expires_at"),
    )

    confirmation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    restaurant_id: Mapped[str] = mapped_column(
        String(10), ForeignKey("restaurants.id", ondelete="RESTRICT"), nullable=False
    )
    delivery_address: Mapped[str] = mapped_column(Text, nullable=False)
    delivery_lat: Mapped[float] = mapped_column(Double, nullable=False)
    delivery_lng: Mapped[float] = mapped_column(Double, nullable=False)
    cart_snapshot: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    snapshot_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    subtotal: Mapped[int] = mapped_column(Integer, nullable=False)
    delivery_fee: Mapped[int] = mapped_column(Integer, nullable=False)
    total: Mapped[int] = mapped_column(Integer, nullable=False)
    eta_minutes: Mapped[int] = mapped_column(Integer, nullable=False)
    requires_high_value_confirm: Mapped[bool] = mapped_column(Boolean, nullable=False)
    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    used_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    user: Mapped["User"] = relationship(back_populates="order_previews")
    restaurant: Mapped["Restaurant"] = relationship()
    order: Mapped["Order | None"] = relationship(
        back_populates="preview", uselist=False, overlaps="orders,user"
    )


class Order(Base):
    """Confirmed customer order bound to an OrderPreview owned by the same user."""

    __tablename__ = "orders"
    __table_args__ = (
        ForeignKeyConstraint(
            ["confirmation_id", "user_id"],
            ["order_previews.confirmation_id", "order_previews.user_id"],
            ondelete="RESTRICT",
            name="fk_orders_preview_user",
        ),
        CheckConstraint(f"status IN ({_ORDER_STATUS_VALUES})", name="status"),
        CheckConstraint(
            "subtotal > 0 AND delivery_fee >= 0 AND total = subtotal + delivery_fee",
            name="amounts",
        ),
        CheckConstraint("eta_minutes > 0", name="eta_pos"),
        CheckConstraint(
            f"(total <= {HIGH_VALUE_ORDER_THRESHOLD_INR} AND high_value_confirmed_at IS NULL) "
            f"OR (total > {HIGH_VALUE_ORDER_THRESHOLD_INR} AND high_value_confirmed_at IS NOT NULL)",
            name="high_value_confirm",
        ),
        CheckConstraint(
            "(status = 'CANCELLED' AND cancelled_at IS NOT NULL) "
            "OR (status <> 'CANCELLED' AND cancelled_at IS NULL)",
            name="cancelled_at",
        ),
        Index("ix_orders_user_created", "user_id", desc("created_at")),
        Index("ix_orders_user_status", "user_id", "status"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    restaurant_id: Mapped[str] = mapped_column(
        String(10), ForeignKey("restaurants.id", ondelete="RESTRICT"), nullable=False
    )
    confirmation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), nullable=False, unique=True
    )
    delivery_address: Mapped[str] = mapped_column(Text, nullable=False)
    delivery_lat: Mapped[float] = mapped_column(Double, nullable=False)
    delivery_lng: Mapped[float] = mapped_column(Double, nullable=False)
    subtotal: Mapped[int] = mapped_column(Integer, nullable=False)
    delivery_fee: Mapped[int] = mapped_column(Integer, nullable=False)
    total: Mapped[int] = mapped_column(Integer, nullable=False)
    eta_minutes: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(
        String(30), nullable=False, server_default=text("'PLACED'")
    )
    high_value_confirmed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    cancel_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    cancelled_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )

    user: Mapped["User"] = relationship(
        back_populates="orders", overlaps="order,preview"
    )
    restaurant: Mapped["Restaurant"] = relationship()
    preview: Mapped["OrderPreview"] = relationship(
        back_populates="order", overlaps="orders,user"
    )
    items: Mapped[list["OrderItem"]] = relationship(
        back_populates="order", cascade="all, delete-orphan"
    )


class OrderItem(Base):
    """Historical order line-item snapshot (name & price captured at order time)."""

    __tablename__ = "order_items"
    __table_args__ = (
        CheckConstraint(
            "quantity > 0 AND unit_price > 0 AND line_total = quantity * unit_price",
            name="values",
        ),
        Index("ix_order_items_order_id", "order_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    order_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("orders.id", ondelete="CASCADE"), nullable=False
    )
    dish_id: Mapped[str] = mapped_column(
        String(10), ForeignKey("dishes.id", ondelete="RESTRICT"), nullable=False
    )
    dish_name: Mapped[str] = mapped_column(String(255), nullable=False)
    quantity: Mapped[int] = mapped_column(Integer, nullable=False)
    unit_price: Mapped[int] = mapped_column(Integer, nullable=False)
    line_total: Mapped[int] = mapped_column(Integer, nullable=False)

    order: Mapped["Order"] = relationship(back_populates="items")
    dish: Mapped["Dish"] = relationship()
