"""Pydantic schemas for Genie conversational agent state and responses."""

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """Input payload for a single conversational turn with Genie."""

    conversation_id: uuid.UUID | None = None
    message: str = Field(..., min_length=1, max_length=2000)
    delivery_address: str | None = Field(default=None, max_length=500)
    response_language: Literal["en-IN", "hi-IN"] | None = None
    confirm_order: bool = False
    confirmed_confirmation_id: uuid.UUID | None = None
    confirmed_total: int | None = Field(default=None, gt=0)


class PendingPreviewInfo(BaseModel):
    """Server-tracked order preview awaiting explicit user confirmation."""

    confirmation_id: uuid.UUID
    restaurant_id: str
    restaurant_name: str
    subtotal: int
    delivery_fee: int
    total: int
    eta_minutes: int
    requires_high_value_confirm: bool
    expires_at: datetime
    delivery_address: str


class ToolTraceItem(BaseModel):
    """Summary of an MCP tool invocation executed during a turn."""

    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    is_error: bool = False
    error_code: str | None = None


class ChatResponse(BaseModel):
    """Output payload returned by the Genie agent orchestrator."""

    conversation_id: uuid.UUID
    reply: str
    pending_preview: PendingPreviewInfo | None = None
    order_id: uuid.UUID | None = None
    order_status: str | None = None
    tool_calls_executed: list[ToolTraceItem] = Field(default_factory=list)
