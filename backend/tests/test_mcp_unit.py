"""Offline unit tests for Phase 8 Step 1 (MCP server, auth middleware, and error handling)."""

import json
import uuid
from decimal import Decimal
from unittest.mock import AsyncMock

import pytest
from httpx import ASGITransport, AsyncClient
from mcp.server.fastmcp.exceptions import ToolError

from app.core.constants import VegType
from app.schemas.catalog import MenuResponse
from app.services import catalog_service
from mcp_server import auth as mcp_auth
from mcp_server.server import _execute_for_user, get_menu, mcp

EXPECTED_TOOLS = {
    "search_restaurants",
    "get_menu",
    "add_to_cart",
    "view_cart",
    "preview_order",
    "place_order",
    "track_order",
    "cancel_order",
}


@pytest.mark.asyncio
async def test_mcp_registers_exact_eight_mandatory_tools() -> None:
    """MCP server exposes exactly the 8 mandatory tools and never advance_order_status."""
    tools = await mcp.list_tools()
    tool_names = {t.name for t in tools}
    assert tool_names == EXPECTED_TOOLS
    assert "advance_order_status" not in tool_names


def test_mcp_transport_security_and_stateless_settings() -> None:
    """MCP server enables DNS rebinding protection, stateless_http, and json_response."""
    assert mcp.settings.streamable_http_path == "/mcp"
    assert mcp.settings.stateless_http is True
    assert mcp.settings.json_response is True
    assert mcp.settings.transport_security is not None
    assert mcp.settings.transport_security.enable_dns_rebinding_protection is True
    assert "localhost:*" in mcp.settings.transport_security.allowed_hosts


@pytest.mark.asyncio
async def test_get_menu_invalid_veg_type_returns_structured_invalid_input() -> None:
    """Invalid veg_type must raise ToolError with INVALID_INPUT, not raw ValueError."""
    with pytest.raises(ToolError) as exc_info:
        await get_menu(restaurant_id="R001", veg_type="vegan")
    payload = json.loads(str(exc_info.value))
    assert payload["error"]["code"] == "INVALID_INPUT"
    assert "vegan" in payload["error"]["message"]


@pytest.mark.asyncio
async def test_get_menu_valid_veg_type_passes_enum_to_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valid veg_type converts to VegType enum and delegates to catalog_service.get_menu."""
    fake_uid = uuid.uuid4()
    captured: dict[str, object] = {}

    class _FakeSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def get(self, model, key):
            return object()

    async def _fake_get_menu(db, user, restaurant_id, **kwargs):
        captured["veg_type"] = kwargs["veg_type"]
        return MenuResponse(
            restaurant_id="R001",
            restaurant_name="Chaat Hub 1",
            city="Bengaluru",
            cuisine="South Indian",
            description="Test",
            is_open=True,
            can_order=True,
            open_hours="10:00-23:00",
            price_band=2,
            rating=Decimal("4.7"),
            used_city_fallback=True,
            total_dishes=0,
            dishes=[],
        )

    monkeypatch.setattr(catalog_service, "get_menu", _fake_get_menu)
    t1 = mcp_auth._current_user_id.set(fake_uid)
    t2 = mcp_auth._current_session_factory.set(lambda: _FakeSession())
    try:
        res = await get_menu(restaurant_id="R001", veg_type="veg")
        assert res["restaurant_id"] == "R001"
        assert captured["veg_type"] == VegType.VEG
    finally:
        mcp_auth._current_session_factory.reset(t2)
        mcp_auth._current_user_id.reset(t1)


@pytest.mark.asyncio
async def test_bearer_middleware_ignores_unrelated_paths_and_rejects_mcp_unauth() -> None:
    """Middleware must pass unrelated paths through while enforcing 401 on /mcp."""
    async def inner_app(scope, receive, send) -> None:
        await send({"type": "http.response.start", "status": 404, "headers": []})
        await send({"type": "http.response.body", "body": b"not found"})

    wrapped = mcp_auth.BearerAuthMCPMiddleware(inner_app)
    async with AsyncClient(transport=ASGITransport(app=wrapped), base_url="http://test") as ac:
        unrelated = await ac.get("/unrelated")
        assert unrelated.status_code == 404

        for hdrs in (
            {},
            {"Authorization": "Basic abc"},
            {"Authorization": "Bearer   "},
        ):
            resp = await ac.post("/mcp", headers=hdrs, json={})
            assert resp.status_code == 401
            assert resp.json()["detail"] == "Invalid or expired authentication token"


@pytest.mark.asyncio
async def test_bearer_middleware_resets_contextvars_on_success_and_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ContextVars are always reset in finally after both successful and failed requests."""
    fake_user_id = uuid.uuid4()

    class _FakeUser:
        id = fake_user_id

    class _FakeSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

    monkeypatch.setattr(
        mcp_auth,
        "authenticate_bearer_token",
        AsyncMock(return_value=(_FakeUser(), object())),
    )

    async def ok_app(scope, receive, send) -> None:
        assert mcp_auth.get_mcp_user_id() == fake_user_id
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    wrapped_ok = mcp_auth.BearerAuthMCPMiddleware(
        ok_app, session_factory_provider=lambda: _FakeSession
    )
    async with AsyncClient(transport=ASGITransport(app=wrapped_ok), base_url="http://test") as ac:
        r = await ac.post("/mcp", headers={"Authorization": "Bearer valid-tok"}, json={})
        assert r.status_code == 200

    with pytest.raises(RuntimeError, match="missing authenticated user context"):
        mcp_auth.get_mcp_user_id()

    async def exploding_app(scope, receive, send) -> None:
        assert mcp_auth.get_mcp_user_id() == fake_user_id
        raise RuntimeError("boom")

    wrapped_err = mcp_auth.BearerAuthMCPMiddleware(
        exploding_app, session_factory_provider=lambda: _FakeSession
    )
    async with AsyncClient(transport=ASGITransport(app=wrapped_err), base_url="http://test") as ac:
        with pytest.raises(RuntimeError, match="boom"):
            await ac.post("/mcp", headers={"Authorization": "Bearer valid-tok"}, json={})

    with pytest.raises(RuntimeError, match="missing authenticated user context"):
        mcp_auth.get_mcp_user_id()


@pytest.mark.asyncio
async def test_execute_for_user_masks_unexpected_exceptions() -> None:
    """Unexpected exceptions must return generic INTERNAL_ERROR without stack/SQL leaks."""
    fake_uid = uuid.uuid4()

    class _FakeSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def get(self, model, key):
            return object()

    t1 = mcp_auth._current_user_id.set(fake_uid)
    t2 = mcp_auth._current_session_factory.set(lambda: _FakeSession())
    try:
        async def _boom(db, user):
            raise RuntimeError("SELECT * FROM secret_password_table")

        with pytest.raises(ToolError) as exc_info:
            await _execute_for_user(_boom)
        payload = json.loads(str(exc_info.value))
        assert payload == {"error": {"code": "INTERNAL_ERROR", "message": "Internal service error"}}
        assert "secret_password_table" not in str(exc_info.value)
    finally:
        mcp_auth._current_session_factory.reset(t2)
        mcp_auth._current_user_id.reset(t1)
