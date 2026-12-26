"""Lazy async SQLAlchemy engine and session lifecycle management."""

import asyncio
import sys
from collections.abc import AsyncGenerator
from functools import lru_cache

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.config import get_settings


def configure_windows_event_loop() -> None:
    """Use SelectorEventLoop on Windows so psycopg async can run."""
    if sys.platform == "win32":
        policy = asyncio.get_event_loop_policy()
        if not isinstance(policy, asyncio.WindowsSelectorEventLoopPolicy):
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


def build_async_engine(database_url: str, *, echo: bool = False) -> AsyncEngine:
    """Create an async SQLAlchemy engine for PostgreSQL via psycopg v3."""
    return create_async_engine(
        database_url,
        echo=echo,
        pool_pre_ping=True,
    )


@lru_cache(maxsize=1)
def get_engine() -> AsyncEngine:
    """Lazily create and cache the development AsyncEngine."""
    settings = get_settings()
    return build_async_engine(settings.async_database_url)


@lru_cache(maxsize=1)
def get_sessionmaker() -> async_sessionmaker[AsyncSession]:
    """Lazily create and cache the AsyncSession factory."""
    return async_sessionmaker(
        bind=get_engine(),
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )


async def dispose_engine() -> None:
    """Dispose the cached AsyncEngine on shutdown or test teardown."""
    if get_engine.cache_info().currsize > 0:
        engine = get_engine()
        await engine.dispose()
    get_sessionmaker.cache_clear()
    get_engine.cache_clear()


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """Yield an async database session for FastAPI request scope."""
    session_factory = get_sessionmaker()
    async with session_factory() as session:
        yield session
