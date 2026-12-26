"""Protected REST and SSE streaming endpoints for the Twiggy Genie AI agent."""

import asyncio
import json
import logging
import re
from collections.abc import AsyncGenerator
from typing import Any

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from httpx import ASGITransport
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_user_with_token
from app.core.config import get_settings
from app.db.session import get_db
from app.models.user import User
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.agent_service import (
    AgentServiceError,
    ConversationNotFoundError,
    GenieAgentService,
)
from app.services.llm_client import LLMClient, OpenAICompatibleLLMClient

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/chat", tags=["chat"])


def get_llm_client() -> LLMClient:
    """Provide configured OpenAI-compatible LLM client (overridable in tests)."""
    settings = get_settings()
    return OpenAICompatibleLLMClient(
        base_url=settings.LLM_BASE_URL,
        model=settings.LLM_MODEL,
        api_key=settings.LLM_API_KEY,
        timeout_seconds=settings.LLM_TIMEOUT_SECONDS,
    )


def _build_inprocess_mcp_client(request: Request, bearer_token: str) -> httpx.AsyncClient:
    """Create a request-scoped ASGI client targeting the mounted /mcp endpoint."""
    settings = get_settings()
    return httpx.AsyncClient(
        transport=ASGITransport(app=request.app),
        base_url=f"http://localhost:{settings.APP_PORT}",
        headers={"Authorization": f"Bearer {bearer_token}"},
        timeout=30.0,
    )


_REDACTED = "[REDACTED]"
_SENSITIVE_SSE_KEYS: frozenset[str] = frozenset(
    {
        "delivery_address",
        "delivery_lat",
        "delivery_lng",
        "lat",
        "lng",
        "authorization",
        "bearer",
        "token",
        "access_token",
        "bearer_token",
        "api_key",
        "secret",
        "jwt_secret",
        "password",
        "password_hash",
        "email",
        "phone",
    }
)
_BEARER_VALUE_RE = re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]+", re.IGNORECASE)


def _sanitize_sse_value(value: Any) -> Any:
    """Recursively redact sensitive keys and Bearer tokens for SSE display only."""
    if isinstance(value, list):
        return [_sanitize_sse_value(item) for item in value]
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for key, val in value.items():
            key_lower = str(key).strip().lower()
            if key_lower in _SENSITIVE_SSE_KEYS or any(
                marker in key_lower for marker in ("secret", "api_key", "password", "authorization")
            ):
                sanitized[key] = _REDACTED if val is not None else None
            else:
                sanitized[key] = _sanitize_sse_value(val)
        return sanitized
    if isinstance(value, str):
        return _BEARER_VALUE_RE.sub("Bearer [REDACTED]", value)
    return value


def _format_sse(event_name: str, data: dict[str, Any]) -> str:
    """Format a single Server-Sent Events frame with sensitive data redacted."""
    safe_data = _sanitize_sse_value(data)
    return f"event: {event_name}\ndata: {json.dumps(safe_data)}\n\n"


@router.post("", response_model=ChatResponse)
async def chat_turn(
    payload: ChatRequest,
    request: Request,
    auth: tuple[User, str] = Depends(get_current_user_with_token),
    db: AsyncSession = Depends(get_db),
    llm_client: LLMClient = Depends(get_llm_client),
) -> ChatResponse:
    """Execute one stateful Genie agent turn and return a structured ChatResponse."""
    user, bearer_token = auth
    settings = get_settings()
    mcp_url = f"http://localhost:{settings.APP_PORT}{settings.MCP_MOUNT_PATH}"

    try:
        async with _build_inprocess_mcp_client(request, bearer_token) as mcp_http:
            agent = GenieAgentService(
                llm_client=llm_client,
                mcp_url=mcp_url,
                mcp_http_client=mcp_http,
            )
            return await agent.handle_message(db, user, bearer_token, payload)
    except ConversationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
        ) from exc
    except AgentServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc


@router.post("/stream")
async def chat_stream(
    payload: ChatRequest,
    request: Request,
    auth: tuple[User, str] = Depends(get_current_user_with_token),
    db: AsyncSession = Depends(get_db),
    llm_client: LLMClient = Depends(get_llm_client),
) -> StreamingResponse:
    """Stream Genie agent tool-call progress, previews, and final reply via SSE."""
    user, bearer_token = auth
    settings = get_settings()
    mcp_url = f"http://localhost:{settings.APP_PORT}{settings.MCP_MOUNT_PATH}"

    async def event_generator() -> AsyncGenerator[str, None]:
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

        async def _run_agent() -> None:
            try:
                async with _build_inprocess_mcp_client(request, bearer_token) as mcp_http:
                    agent = GenieAgentService(
                        llm_client=llm_client,
                        mcp_url=mcp_url,
                        mcp_http_client=mcp_http,
                    )
                    response = await agent.handle_message(
                        db,
                        user,
                        bearer_token,
                        payload,
                        on_event=queue.put,
                    )
                await queue.put(
                    {
                        "event": "message",
                        "data": {
                            "conversation_id": str(response.conversation_id),
                            "reply": response.reply,
                        },
                    }
                )
                await queue.put(
                    {
                        "event": "done",
                        "data": response.model_dump(mode="json"),
                    }
                )
            except ConversationNotFoundError as exc:
                await db.rollback()
                await queue.put(
                    {
                        "event": "error",
                        "data": {
                            "code": "CONVERSATION_NOT_FOUND",
                            "message": str(exc),
                        },
                    }
                )
            except AgentServiceError as exc:
                await db.rollback()
                await queue.put(
                    {
                        "event": "error",
                        "data": {
                            "code": "AGENT_UNAVAILABLE",
                            "message": str(exc),
                        },
                    }
                )
            except asyncio.CancelledError:
                await db.rollback()
                raise
            except Exception:
                logger.exception("Unexpected error during streaming chat turn (user_id=%s)", user.id)
                await db.rollback()
                await queue.put(
                    {
                        "event": "error",
                        "data": {
                            "code": "INTERNAL_ERROR",
                            "message": "Internal service error.",
                        },
                    }
                )
            finally:
                await queue.put(None)

        task = asyncio.create_task(_run_agent())
        try:
            while True:
                if await request.is_disconnected():
                    break
                item = await queue.get()
                if item is None:
                    break
                yield _format_sse(item["event"], item["data"])
        finally:
            if not task.done():
                task.cancel()
                try:
                    await task
                except BaseException:
                    pass

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
