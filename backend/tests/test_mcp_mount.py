"""Integration tests for FastAPI /mcp mounting, lifespan, and auth routing."""

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import create_app
from mcp_server.server import mcp


@pytest.mark.asyncio
async def test_mounted_mcp_lifespan_health_and_unauthenticated_401() -> None:
    """Lifespan starts/stops cleanly across independent apps; /health works; /mcp returns 401."""
    for _ in range(2):
        application = create_app()
        async with application.router.lifespan_context(application):
            async with AsyncClient(
                transport=ASGITransport(app=application), base_url="http://test"
            ) as ac:
                health = await ac.get("/health")
                assert health.status_code == 200
                assert health.json() == {"status": "ok"}

                rest_unauth = await ac.get("/api/auth/me")
                assert rest_unauth.status_code == 401

                unknown = await ac.get("/not-a-route")
                assert unknown.status_code == 404

                mcp_unauth = await ac.post(
                    "/mcp",
                    json={"jsonrpc": "2.0", "id": 1, "method": "initialize"},
                )
                assert mcp_unauth.status_code == 401
                assert mcp_unauth.json()["detail"] == "Invalid or expired authentication token"


def test_dns_rebinding_protection_remains_enabled() -> None:
    """Mounting /mcp preserves FastMCP DNS rebinding protection."""
    assert mcp.settings.transport_security is not None
    assert mcp.settings.transport_security.enable_dns_rebinding_protection is True
