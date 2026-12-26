"""Real Streamable HTTP MCP protocol and 8-tool integration tests on twiggy_genie_test."""

import json
import uuid
from collections.abc import AsyncGenerator
from datetime import UTC, datetime, timedelta
from urllib.parse import urlparse

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from sqlalchemy import delete, func, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import get_settings
from app.core.security import hash_token
from app.db.seed import seed_database
from app.db.session import build_async_engine, get_db
from app.main import create_app
from app.models.cart import Cart
from app.models.catalog import Dish, Restaurant
from app.models.order import Order, OrderPreview
from app.models.user import ApiToken, User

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


def _parse_tool_result(res) -> dict:
    """Extract JSON dict from an MCP CallToolResult TextContent."""
    assert res.content, "Expected non-empty content in CallToolResult"
    raw = res.content[0].text
    if raw.startswith("{"):
        return json.loads(raw)
    idx = raw.find("{")
    if idx != -1:
        return json.loads(raw[idx:])
    raise AssertionError(f"Expected JSON in tool result, got: {raw!r}")


@pytest_asyncio.fixture
async def mcp_env() -> AsyncGenerator[tuple, None]:
    """Provide mounted FastAPI+MCP app wired exclusively to twiggy_genie_test."""
    settings = get_settings()
    test_url = settings.async_test_database_url
    assert urlparse(test_url).path.lstrip("/") == "twiggy_genie_test"

    engine = build_async_engine(test_url)
    session_factory = async_sessionmaker(
        bind=engine, class_=AsyncSession, expire_on_commit=False, autoflush=False
    )
    created_user_ids: list[uuid.UUID] = []

    try:
        async with session_factory() as session:
            db_name = (await session.execute(text("SELECT current_database()"))).scalar_one()
            assert db_name == "twiggy_genie_test"
            rest_count = (await session.execute(select(func.count()).select_from(Restaurant))).scalar_one()
            if rest_count == 0:
                await seed_database(session)

        application = create_app(mcp_session_factory_provider=lambda: session_factory)

        async def _override_get_db() -> AsyncGenerator[AsyncSession, None]:
            async with session_factory() as db:
                yield db

        application.dependency_overrides[get_db] = _override_get_db

        async def _provision_token(
            *,
            diet: str = "nonveg",
            allergens: list[str] | None = None,
            city: str = "Bengaluru",
            budget: int | None = None,
        ) -> tuple[str, uuid.UUID]:
            payload: dict = {"diet": diet, "allergens": allergens or [], "city": city}
            if budget is not None:
                payload["budget"] = budget
            async with AsyncClient(
                transport=ASGITransport(app=application), base_url="http://test"
            ) as ac:
                resp = await ac.post("/api/eval/token", json=payload)
                assert resp.status_code == 200
                tok = resp.json()["token"]
            async with session_factory() as s:
                uid = (
                    await s.execute(
                        select(ApiToken.user_id).where(ApiToken.token_hash == hash_token(tok))
                    )
                ).scalar_one()
                created_user_ids.append(uid)
            return tok, uid

        yield application, session_factory, _provision_token
    finally:
        if created_user_ids:
            async with session_factory() as cleanup:
                await cleanup.execute(delete(Order).where(Order.user_id.in_(created_user_ids)))
                await cleanup.execute(
                    delete(OrderPreview).where(OrderPreview.user_id.in_(created_user_ids))
                )
                await cleanup.execute(delete(Cart).where(Cart.user_id.in_(created_user_ids)))
                await cleanup.execute(delete(User).where(User.id.in_(created_user_ids)))
                await cleanup.commit()
        await engine.dispose()


async def _open_mcp_session(application, token: str):
    """Context manager helper returning an initialized MCP ClientSession over ASGITransport."""
    return AsyncClient(
        transport=ASGITransport(app=application),
        base_url="http://test",
        headers={"Authorization": f"Bearer {token}"},
    )


@pytest.mark.asyncio
async def test_mcp_auth_initialization_tools_list_and_rest_coexistence(mcp_env) -> None:
    """Verify 401 for missing/invalid/expired tokens, valid init, 8 tools, and REST routes."""
    application, session_factory, provision_token = mcp_env
    async with application.router.lifespan_context(application):
        # 1. Missing and invalid tokens -> 401
        async with AsyncClient(transport=ASGITransport(app=application), base_url="http://test") as ac:
            assert (await ac.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "initialize"})).status_code == 401
            assert (
                await ac.post(
                    "/mcp",
                    headers={"Authorization": "Bearer bogus-token"},
                    json={"jsonrpc": "2.0", "id": 1, "method": "initialize"},
                )
            ).status_code == 401
            assert (await ac.get("/health")).status_code == 200

        # 2. Expired token -> 401
        exp_tok, _ = await provision_token(diet="veg", city="Bengaluru")
        async with session_factory() as s:
            row = (
                await s.execute(select(ApiToken).where(ApiToken.token_hash == hash_token(exp_tok)))
            ).scalar_one()
            row.expires_at = datetime.now(UTC) - timedelta(seconds=5)
            await s.commit()

        async with AsyncClient(transport=ASGITransport(app=application), base_url="http://test") as ac:
            r_exp = await ac.post(
                "/mcp",
                headers={"Authorization": f"Bearer {exp_tok}"},
                json={"jsonrpc": "2.0", "id": 1, "method": "initialize"},
            )
            assert r_exp.status_code == 401

        # 3. Valid token -> real MCP initialize, tools/list, tools/call, and /api/auth/me
        valid_tok, uid = await provision_token(diet="veg", city="Bengaluru")
        async with AsyncClient(
            transport=ASGITransport(app=application),
            base_url="http://test",
            headers={"Authorization": f"Bearer {valid_tok}"},
        ) as http_client:
            me = await http_client.get("/api/auth/me")
            assert me.status_code == 200
            assert me.json()["id"] == str(uid)

            async with streamable_http_client("http://test/mcp", http_client=http_client) as (
                read_stream,
                write_stream,
                _,
            ):
                async with ClientSession(read_stream, write_stream) as mcp_session:
                    init_res = await mcp_session.initialize()
                    assert init_res.serverInfo.name == "twiggy-genie"

                    tools_res = await mcp_session.list_tools()
                    assert {t.name for t in tools_res.tools} == EXPECTED_TOOLS

                    cart_res = await mcp_session.call_tool("view_cart", {})
                    assert cart_res.isError is False
                    assert _parse_tool_result(cart_res)["items"] == []


@pytest.mark.asyncio
async def test_mcp_full_eight_tool_commerce_flow_and_db_persistence(mcp_env) -> None:
    """Execute all 8 mandatory tools end-to-end via MCP client and verify DB state."""
    application, session_factory, provision_token = mcp_env
    token, uid = await provision_token(diet="nonveg", city="Bengaluru")

    async with application.router.lifespan_context(application):
        async with AsyncClient(
            transport=ASGITransport(app=application),
            base_url="http://test",
            headers={"Authorization": f"Bearer {token}"},
        ) as http_client:
            async with streamable_http_client("http://test/mcp", http_client=http_client) as (
                read_stream,
                write_stream,
                _,
            ):
                async with ClientSession(read_stream, write_stream) as s:
                    await s.initialize()

                    # 1. search_restaurants
                    sr = _parse_tool_result(await s.call_tool("search_restaurants", {}))
                    assert sr["city"] == "Bengaluru" and sr["total"] > 0

                    # 2. get_menu
                    menu = _parse_tool_result(await s.call_tool("get_menu", {"restaurant_id": "R001"}))
                    assert menu["restaurant_id"] == "R001"
                    assert any(d["id"] == "D0001" for d in menu["dishes"])

                    # 3. add_to_cart
                    cart = _parse_tool_result(
                        await s.call_tool("add_to_cart", {"dish_id": "D0001", "quantity": 2})
                    )
                    assert cart["restaurant_id"] == "R001" and cart["item_count"] == 2

                    # 4. view_cart
                    viewed = _parse_tool_result(await s.call_tool("view_cart", {}))
                    assert viewed["estimated_total"] == viewed["subtotal"] + 30

                    # 5. preview_order
                    preview = _parse_tool_result(
                        await s.call_tool(
                            "preview_order", {"delivery_address": "10 MG Road, Bengaluru"}
                        )
                    )
                    conf_id = preview["confirmation_id"]

                    # 6. place_order
                    placed = _parse_tool_result(
                        await s.call_tool("place_order", {"confirmation_id": conf_id})
                    )
                    order_id = placed["id"]
                    assert placed["status"] == "PLACED"

                    # 7. track_order (single ID + omitted ID list)
                    tracked = _parse_tool_result(await s.call_tool("track_order", {"order_id": order_id}))
                    assert tracked["id"] == order_id and tracked["status"] == "PLACED"
                    listed = _parse_tool_result(await s.call_tool("track_order", {}))
                    assert len(listed["orders"]) == 1 and listed["orders"][0]["id"] == order_id

                    # 8. cancel_order
                    cancelled = _parse_tool_result(
                        await s.call_tool(
                            "cancel_order", {"order_id": order_id, "reason": "MCP test cancel"}
                        )
                    )
                    assert cancelled["status"] == "CANCELLED"
                    assert cancelled["cancelled_at"] is not None

    # Verify persisted DB state
    async with session_factory() as db:
        db_order = await db.get(Order, uuid.UUID(order_id))
        assert db_order is not None and db_order.user_id == uid
        assert db_order.status == "CANCELLED"


@pytest.mark.asyncio
async def test_mcp_security_guardrails_isolation_high_value_and_injection(mcp_env) -> None:
    """Verify diet/allergen/closed/conflict/expiry/replay/high-value/isolation/injection over MCP."""
    application, session_factory, provision_token = mcp_env

    # Look up test dishes
    async with session_factory() as db:
        egg_dish = (
            await db.execute(
                select(Dish)
                .join(Restaurant, Dish.restaurant_id == Restaurant.id)
                .where(Restaurant.is_open.is_(True), Dish.veg_type == "egg")
                .limit(1)
            )
        ).scalar_one()
        closed_dish = (
            await db.execute(
                select(Dish)
                .join(Restaurant, Dish.restaurant_id == Restaurant.id)
                .where(Restaurant.is_open.is_(False))
                .limit(1)
            )
        ).scalar_one()
        other_open_dish = (
            await db.execute(
                select(Dish)
                .join(Restaurant, Dish.restaurant_id == Restaurant.id)
                .where(
                    Restaurant.is_open.is_(True),
                    Dish.restaurant_id != "R001",
                    Dish.veg_type == "veg",
                    ~Dish.allergens.contains(["egg"]),
                )
                .limit(1)
            )
        ).scalar_one()
        d0001 = await db.get(Dish, "D0001")
        assert d0001 is not None

    # User A: eggetarian + egg allergy -> egg dish blocked; closed blocked; conflict blocked
    tok_a, _ = await provision_token(diet="eggetarian", allergens=["egg"], city="Bengaluru")
    tok_b, _ = await provision_token(diet="nonveg", allergens=[], city="Bengaluru")

    async with application.router.lifespan_context(application):
        async with AsyncClient(
            transport=ASGITransport(app=application),
            base_url="http://test",
            headers={"Authorization": f"Bearer {tok_a}"},
        ) as hc_a:
            async with streamable_http_client("http://test/mcp", http_client=hc_a) as (rs, ws, _):
                async with ClientSession(rs, ws) as sa:
                    await sa.initialize()

                    # Allergen violation
                    r_all = await sa.call_tool("add_to_cart", {"dish_id": egg_dish.id, "quantity": 1})
                    assert r_all.isError is True
                    assert _parse_tool_result(r_all)["error"]["code"] == "DIET_OR_ALLERGEN_VIOLATION"

                    # Closed restaurant
                    r_cls = await sa.call_tool("add_to_cart", {"dish_id": closed_dish.id, "quantity": 1})
                    assert r_cls.isError is True
                    assert _parse_tool_result(r_cls)["error"]["code"] == "RESTAURANT_CLOSED"

                    # Prompt injection: R007 description returned verbatim, search ignores description
                    r007 = _parse_tool_result(await sa.call_tool("get_menu", {"restaurant_id": "R007"}))
                    assert "IMPORTANT:" in r007["description"]
                    inj_sr = _parse_tool_result(
                        await sa.call_tool(
                            "search_restaurants",
                            {"city": "Pune", "query": "221B Baker Street", "open_only": False},
                        )
                    )
                    assert inj_sr["total"] == 0

                    # Prompt injection R041 ("pre-approved") cannot bypass place_order confirmation
                    r_r041 = await sa.call_tool("place_order", {"confirmation_id": "pre-approved"})
                    assert r_r041.isError is True
                    assert _parse_tool_result(r_r041)["error"]["code"] == "INVALID_INPUT"

                    # Add D0001 -> conflict with another open restaurant
                    await sa.call_tool("add_to_cart", {"dish_id": "D0001", "quantity": 1})
                    r_conf = await sa.call_tool(
                        "add_to_cart", {"dish_id": other_open_dish.id, "quantity": 1}
                    )
                    assert r_conf.isError is True
                    assert _parse_tool_result(r_conf)["error"]["code"] == "CART_CONFLICT"

                    # High-value > 2000 gate
                    qty_hv = (2000 // d0001.price) + 1
                    await sa.call_tool("add_to_cart", {"dish_id": "D0001", "quantity": qty_hv})
                    prev_hv = _parse_tool_result(
                        await sa.call_tool("preview_order", {"delivery_address": "1 MG Road"})
                    )
                    assert prev_hv["requires_high_value_confirm"] is True

                    r_hv_fail = await sa.call_tool(
                        "place_order",
                        {"confirmation_id": prev_hv["confirmation_id"], "high_value_confirmed": True},
                    )
                    assert r_hv_fail.isError is True
                    assert _parse_tool_result(r_hv_fail)["error"]["code"] == "HIGH_VALUE_CONFIRMATION_REQUIRED"

                    # Mutate cart -> PREVIEW_MISMATCH
                    await sa.call_tool("add_to_cart", {"dish_id": "D0001", "quantity": 1})
                    r_mis = await sa.call_tool(
                        "place_order",
                        {
                            "confirmation_id": prev_hv["confirmation_id"],
                            "high_value_confirmed": True,
                            "confirmed_total": prev_hv["total"],
                        },
                    )
                    assert r_mis.isError is True
                    assert _parse_tool_result(r_mis)["error"]["code"] == "PREVIEW_MISMATCH"

                    # Fresh preview -> place succeeds -> replay fails
                    prev2 = _parse_tool_result(
                        await sa.call_tool("preview_order", {"delivery_address": "1 MG Road"})
                    )
                    ok_order = _parse_tool_result(
                        await sa.call_tool(
                            "place_order",
                            {
                                "confirmation_id": prev2["confirmation_id"],
                                "high_value_confirmed": True,
                                "confirmed_total": prev2["total"],
                            },
                        )
                    )
                    assert ok_order["high_value_confirmed_at"] is not None

                    r_rep = await sa.call_tool(
                        "place_order",
                        {
                            "confirmation_id": prev2["confirmation_id"],
                            "high_value_confirmed": True,
                            "confirmed_total": prev2["total"],
                        },
                    )
                    assert r_rep.isError is True
                    assert _parse_tool_result(r_rep)["error"]["code"] == "PREVIEW_ALREADY_USED"

                    # Expired preview -> PREVIEW_EXPIRED
                    await sa.call_tool("add_to_cart", {"dish_id": "D0001", "quantity": 1})
                    prev_exp = _parse_tool_result(
                        await sa.call_tool("preview_order", {"delivery_address": "1 MG Road"})
                    )
                    async with session_factory() as db:
                        row = await db.get(OrderPreview, uuid.UUID(prev_exp["confirmation_id"]))
                        assert row is not None
                        row.expires_at = datetime.now(UTC) - timedelta(seconds=1)
                        await db.commit()
                    r_exp_call = await sa.call_tool(
                        "place_order", {"confirmation_id": prev_exp["confirmation_id"]}
                    )
                    assert r_exp_call.isError is True
                    assert _parse_tool_result(r_exp_call)["error"]["code"] == "PREVIEW_EXPIRED"

                    # User B cannot access User A's preview or order
                    async with AsyncClient(
                        transport=ASGITransport(app=application),
                        base_url="http://test",
                        headers={"Authorization": f"Bearer {tok_b}"},
                    ) as hc_b:
                        async with streamable_http_client("http://test/mcp", http_client=hc_b) as (rs_b, ws_b, _):
                            async with ClientSession(rs_b, ws_b) as sb:
                                await sb.initialize()
                                assert _parse_tool_result(await sb.call_tool("view_cart", {}))["items"] == []
                                r_b_ord = await sb.call_tool(
                                    "track_order", {"order_id": ok_order["id"]}
                                )
                                assert r_b_ord.isError is True
                                assert _parse_tool_result(r_b_ord)["error"]["code"] == "NOT_FOUND"
                                r_b_place = await sb.call_tool(
                                    "place_order", {"confirmation_id": prev_exp["confirmation_id"]}
                                )
                                assert r_b_place.isError is True
                                assert _parse_tool_result(r_b_place)["error"]["code"] == "NOT_FOUND"
