"""Request-scoped Bearer authentication middleware and context for MCP."""

import json
import uuid
from collections.abc import Callable
from contextvars import ContextVar

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from starlette.types import ASGIApp, Receive, Scope, Send

from app.db.session import get_sessionmaker
from app.services.auth_service import authenticate_bearer_token

_current_user_id: ContextVar[uuid.UUID | None] = ContextVar(
    "mcp_current_user_id", default=None
)
_current_session_factory: ContextVar[async_sessionmaker[AsyncSession] | None] = ContextVar(
    "mcp_current_session_factory", default=None
)

_UNAUTHORIZED_BODY = json.dumps(
    {"detail": "Invalid or expired authentication token"}
).encode("utf-8")


def get_mcp_user_id() -> uuid.UUID:
    """Return the authenticated user's UUID for the current MCP request."""
    user_id = _current_user_id.get()
    if user_id is None:
        raise RuntimeError("MCP request is missing authenticated user context.")
    return user_id


def get_mcp_session_factory() -> async_sessionmaker[AsyncSession]:
    """Return the AsyncSession factory for the current MCP request."""
    factory = _current_session_factory.get()
    if factory is None:
        raise RuntimeError("MCP request is missing session factory context.")
    return factory


async def _send_unauthorized(send: Send) -> None:
    await send(
        {
            "type": "http.response.start",
            "status": 401,
            "headers": [
                (b"content-type", b"application/json"),
                (b"www-authenticate", b"Bearer"),
            ],
        }
    )
    await send({"type": "http.response.body", "body": _UNAUTHORIZED_BODY})


class BearerAuthMCPMiddleware:
    """ASGI middleware enforcing per-request Bearer authentication on MCP traffic."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        mcp_path: str = "/mcp",
        session_factory_provider: Callable[[], async_sessionmaker[AsyncSession]] = get_sessionmaker,
    ) -> None:
        self.app = app
        self.mcp_path = mcp_path.rstrip("/") or "/mcp"
        self.session_factory_provider = session_factory_provider

    def _is_mcp_request(self, scope: Scope) -> bool:
        """Match both root-mounted (/mcp) and prefix-mounted (root_path=/mcp) scopes."""
        path = scope.get("path", "")
        root_path = scope.get("root_path", "").rstrip("/")
        return path == self.mcp_path or root_path.endswith(self.mcp_path)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not self._is_mcp_request(scope):
            await self.app(scope, receive, send)
            return

        auth_header: str | None = None
        for key, val in scope.get("headers", ()):
            if key.lower() == b"authorization":
                auth_header = val.decode("latin-1")
                break

        if not auth_header:
            await _send_unauthorized(send)
            return

        parts = auth_header.split(None, 1)
        if len(parts) != 2 or parts[0].lower() != "bearer":
            await _send_unauthorized(send)
            return

        raw_token = parts[1].strip()
        if not raw_token:
            await _send_unauthorized(send)
            return

        session_factory = self.session_factory_provider()
        async with session_factory() as db:
            auth_result = await authenticate_bearer_token(db, raw_token)

        if auth_result is None:
            await _send_unauthorized(send)
            return

        user, _ = auth_result
        uid_tok = _current_user_id.set(user.id)
        sf_tok = _current_session_factory.set(session_factory)
        try:
            await self.app(scope, receive, send)
        finally:
            _current_session_factory.reset(sf_tok)
            _current_user_id.reset(uid_tok)
