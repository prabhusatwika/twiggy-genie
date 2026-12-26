"""FastAPI application entrypoint for Twiggy Genie."""

import sys
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.api.auth import router as auth_router
from app.api.cart import router as cart_router
from app.api.catalog import router as catalog_router
from app.api.chat import router as chat_router
from app.api.orders import router as orders_router
from app.core.config import get_settings
from app.db.session import dispose_engine, get_sessionmaker
from mcp_server.auth import BearerAuthMCPMiddleware
from mcp_server.server import create_mcp_server


def create_app(
    *,
    mcp_session_factory_provider: Callable[
        [], async_sessionmaker[AsyncSession]
    ] = get_sessionmaker,
) -> FastAPI:
    """Build and configure the FastAPI application with mounted /mcp."""
    settings = get_settings()
    mcp_server = create_mcp_server()
    mcp_http_app = mcp_server.streamable_http_app()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncGenerator[None, None]:
        """Run MCP session manager and dispose DB engine cleanly on shutdown."""
        try:
            async with mcp_server.session_manager.run():
                yield
        finally:
            await dispose_engine()

    application = FastAPI(
        title="Twiggy Genie API",
        version="0.1.0",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.CORS_ORIGINS),
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-Eval-Secret"],
    )

    @application.get("/health", tags=["health"])
    async def health_check() -> dict[str, str]:
        return {"status": "ok"}

    application.include_router(auth_router)
    application.include_router(catalog_router)
    application.include_router(cart_router)
    application.include_router(orders_router)
    application.include_router(chat_router)

    wrapped_mcp = BearerAuthMCPMiddleware(
        mcp_http_app,
        mcp_path=settings.MCP_MOUNT_PATH,
        session_factory_provider=mcp_session_factory_provider,
    )
    application.mount("/", wrapped_mcp)
    return application


app = create_app()
