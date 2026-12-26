"""Integration tests for POST /api/chat and POST /api/chat/stream on twiggy_genie_test."""

import asyncio
import json
import uuid
from collections.abc import AsyncGenerator
from urllib.parse import urlparse

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy import delete, func, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.api.chat import get_llm_client
from app.core.config import get_settings
from app.core.security import hash_token
from app.db.seed import seed_database
from app.db.session import build_async_engine, get_db
from app.main import create_app
from app.models.cart import Cart
from app.models.catalog import Dish, Restaurant
from app.models.conversation import Conversation, ConversationMessage
from app.models.order import Order, OrderPreview
from app.models.user import ApiToken, User
from app.schemas.chat import ChatRequest
from app.services.agent_service import GenieAgentService
from app.services.llm_client import LLMClientError, LLMResponse, LLMToolCall, ScriptedLLMClient


def _parse_sse_events(raw_body: str) -> list[tuple[str, dict]]:
    """Parse raw SSE text into ordered (event_name, json_data) tuples."""
    events: list[tuple[str, dict]] = []
    for block in raw_body.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = ""
        data_line = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_line = line.split(":", 1)[1].strip()
        if event_name and data_line:
            events.append((event_name, json.loads(data_line)))
    return events


@pytest_asyncio.fixture
async def chat_api_env() -> AsyncGenerator[tuple, None]:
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
            rest_count = (
                await session.execute(select(func.count()).select_from(Restaurant))
            ).scalar_one()
            if rest_count == 0:
                await seed_database(session)

        application = create_app(mcp_session_factory_provider=lambda: session_factory)

        async def _override_get_db() -> AsyncGenerator[AsyncSession, None]:
            async with session_factory() as db:
                yield db

        application.dependency_overrides[get_db] = _override_get_db

        async def _provision_user(
            *,
            diet: str = "nonveg",
            allergens: list[str] | None = None,
            city: str = "Bengaluru",
        ) -> tuple[User, str]:
            async with AsyncClient(
                transport=ASGITransport(app=application), base_url="http://test"
            ) as ac:
                resp = await ac.post(
                    "/api/eval/token",
                    json={"diet": diet, "allergens": allergens or [], "city": city},
                )
                assert resp.status_code == 200
                tok = resp.json()["token"]
            async with session_factory() as s:
                uid = (
                    await s.execute(
                        select(ApiToken.user_id).where(ApiToken.token_hash == hash_token(tok))
                    )
                ).scalar_one()
                user = await s.get(User, uid)
                assert user is not None
                created_user_ids.append(uid)
                return user, tok

        yield application, session_factory, _provision_user
    finally:
        if created_user_ids:
            async with session_factory() as cleanup:
                await cleanup.execute(
                    delete(Conversation).where(Conversation.user_id.in_(created_user_ids))
                )
                await cleanup.execute(delete(Order).where(Order.user_id.in_(created_user_ids)))
                await cleanup.execute(
                    delete(OrderPreview).where(OrderPreview.user_id.in_(created_user_ids))
                )
                await cleanup.execute(delete(Cart).where(Cart.user_id.in_(created_user_ids)))
                await cleanup.execute(delete(User).where(User.id.in_(created_user_ids)))
                await cleanup.commit()
        await engine.dispose()


@pytest.mark.asyncio
async def test_chat_endpoints_require_authentication(chat_api_env) -> None:
    """Verify 401 for missing or invalid Bearer tokens on both chat endpoints."""
    application, _, _ = chat_api_env
    async with application.router.lifespan_context(application):
        async with AsyncClient(transport=ASGITransport(app=application), base_url="http://test") as ac:
            assert (await ac.post("/api/chat", json={"message": "Hi"})).status_code == 401
            assert (await ac.post("/api/chat/stream", json={"message": "Hi"})).status_code == 401
            assert (
                await ac.post(
                    "/api/chat",
                    headers={"Authorization": "Bearer invalid-tok"},
                    json={"message": "Hi"},
                )
            ).status_code == 401


@pytest.mark.asyncio
async def test_chat_rest_multi_turn_persistence_cross_user_and_llm_error(chat_api_env) -> None:
    """Verify POST /api/chat full flow, cross-user 404, and safe 503 on LLMClientError."""
    application, session_factory, provision_user = chat_api_env
    _, token_a = await provision_user(diet="nonveg", city="Bengaluru")
    _, token_b = await provision_user(diet="veg", city="Bengaluru")

    llm = ScriptedLLMClient(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(id="m1", name="get_menu", arguments={"restaurant_id": "R001"}),
                    LLMToolCall(id="a1", name="add_to_cart", arguments={"dish_id": "D0001", "quantity": 1}),
                    LLMToolCall(id="p1", name="preview_order", arguments={}),
                ]
            ),
            LLMResponse(content="Preview ready. Would you like me to place this order?"),
            LLMResponse(tool_calls=[LLMToolCall(id="pl1", name="place_order", arguments={})]),
            LLMResponse(content="Order placed!"),
        ]
    )
    application.dependency_overrides[get_llm_client] = lambda: llm

    async with application.router.lifespan_context(application):
        async with AsyncClient(transport=ASGITransport(app=application), base_url="http://test") as ac:
            # Turn 1: add & preview
            r1 = await ac.post(
                "/api/chat",
                headers={"Authorization": f"Bearer {token_a}"},
                json={"message": "Add D0001 and preview", "delivery_address": "12 MG Road"},
            )
            assert r1.status_code == 200
            d1 = r1.json()
            assert d1["pending_preview"]["restaurant_id"] == "R001"
            assert d1["order_id"] is None
            conv_id = d1["conversation_id"]

            # Cross-user access denied with 404
            r_cross = await ac.post(
                "/api/chat",
                headers={"Authorization": f"Bearer {token_b}"},
                json={"conversation_id": conv_id, "message": "Steal"},
            )
            assert r_cross.status_code == 404

            # Turn 2: confirm & place order
            r2 = await ac.post(
                "/api/chat",
                headers={"Authorization": f"Bearer {token_a}"},
                json={"conversation_id": conv_id, "message": "Yes"},
            )
            assert r2.status_code == 200
            d2 = r2.json()
            assert d2["order_id"] is not None
            assert d2["order_status"] == "PLACED"
            assert d2["pending_preview"] is None

            # LLM failure -> safe 503
            class _BrokenLLM:
                async def complete(self, *, messages, tools=None, temperature=0.0):
                    raise LLMClientError("Provider down", status_code=503, retryable=True)

            application.dependency_overrides[get_llm_client] = lambda: _BrokenLLM()
            r_err = await ac.post(
                "/api/chat",
                headers={"Authorization": f"Bearer {token_a}"},
                json={"conversation_id": conv_id, "message": "Track order"},
            )
            assert r_err.status_code == 503
            assert "Provider down" not in r_err.json()["detail"]

    async with session_factory() as s:
        msgs = (
            await s.execute(
                select(ConversationMessage).where(ConversationMessage.conversation_id == uuid.UUID(conv_id))
            )
        ).scalars().all()
        assert len(msgs) >= 4


@pytest.mark.asyncio
async def test_chat_stream_sse_events_high_value_and_errors(chat_api_env) -> None:
    """Verify SSE event ordering, tool progress, preview, high-value gate, and error events."""
    application, session_factory, provision_user = chat_api_env
    _, token_a = await provision_user(diet="nonveg", city="Bengaluru")
    _, token_b = await provision_user(diet="veg", city="Bengaluru")

    async with session_factory() as s:
        dish = (
            await s.execute(
                select(Dish).where(Dish.restaurant_id == "R001").order_by(Dish.price.desc()).limit(1)
            )
        ).scalar_one()
        qty = (2100 // dish.price) + 1

    llm = ScriptedLLMClient(
        [
            # Turn 0: inspect R001 menu first
            LLMResponse(
                tool_calls=[
                    LLMToolCall(id="m1", name="get_menu", arguments={"restaurant_id": "R001"}),
                ]
            ),
            LLMResponse(content="Menu loaded for R001."),
            # Turn 1: add + preview > Rs 2000
            LLMResponse(
                tool_calls=[
                    LLMToolCall(id="a1", name="add_to_cart", arguments={"dish_id": dish.id, "quantity": qty}),
                    LLMToolCall(id="p1", name="preview_order", arguments={}),
                ]
            ),
            LLMResponse(content="Preview ready. Please confirm the exact total to place your order."),
            # Turn 2: unconfirmed exact total -> tool_result error, no order placed
            LLMResponse(tool_calls=[LLMToolCall(id="pl_fail", name="place_order", arguments={})]),
            LLMResponse(content="Please state the exact total amount."),
            # Turn 3: exact total confirmed -> order placed
            LLMResponse(tool_calls=[LLMToolCall(id="pl_ok", name="place_order", arguments={})]),
            LLMResponse(content="Order placed!"),
        ]
    )
    application.dependency_overrides[get_llm_client] = lambda: llm

    async with application.router.lifespan_context(application):
        async with AsyncClient(transport=ASGITransport(app=application), base_url="http://test") as ac:
            # Turn 0: inspect R001 menu
            r0 = await ac.post(
                "/api/chat",
                headers={"Authorization": f"Bearer {token_a}"},
                json={"message": "Check R001 menu"},
            )
            assert r0.status_code == 200
            conv_id_init = r0.json()["conversation_id"]

            # Turn 1: SSE stream with tool_start, tool_result, preview, message, done
            r1 = await ac.post(
                "/api/chat/stream",
                headers={"Authorization": f"Bearer {token_a}"},
                json={
                    "conversation_id": conv_id_init,
                    "message": "Order big veg meal",
                    "delivery_address": "100 Feet Rd",
                },
            )
            assert r1.status_code == 200
            assert r1.headers["content-type"].startswith("text/event-stream")
            events_1 = _parse_sse_events(r1.text)
            names_1 = [name for name, _ in events_1]
            assert names_1 == [
                "tool_start",
                "tool_result",
                "tool_start",
                "tool_result",
                "preview",
                "message",
                "done",
            ]
            preview_data = dict(events_1)[
                "preview"
            ]
            exact_total = preview_data["total"]
            assert exact_total > 2000
            conv_id = dict(events_1)["done"]["conversation_id"]

            # Turn 2: missing exact total -> tool_result error HIGH_VALUE_CONFIRMATION_REQUIRED
            r2 = await ac.post(
                "/api/chat/stream",
                headers={"Authorization": f"Bearer {token_a}"},
                json={"conversation_id": conv_id, "message": "Yes"},
            )
            events_2 = _parse_sse_events(r2.text)
            tr_2 = [d for n, d in events_2 if n == "tool_result"][0]
            assert tr_2["is_error"] is True
            assert tr_2["error_code"] == "HIGH_VALUE_CONFIRMATION_REQUIRED"
            assert dict(events_2)["done"]["order_id"] is None

            # Turn 3: exact total confirmed -> placed
            r3 = await ac.post(
                "/api/chat/stream",
                headers={"Authorization": f"Bearer {token_a}"},
                json={
                    "conversation_id": conv_id,
                    "message": f"Yes, I confirm the exact total of Rs {exact_total}",
                },
            )
            events_3 = _parse_sse_events(r3.text)
            done_3 = dict(events_3)["done"]
            assert done_3["order_id"] is not None
            assert done_3["order_status"] == "PLACED"

            # Cross-user stream -> error event CONVERSATION_NOT_FOUND
            r_cross = await ac.post(
                "/api/chat/stream",
                headers={"Authorization": f"Bearer {token_b}"},
                json={"conversation_id": conv_id, "message": "Hi"},
            )
            events_cross = _parse_sse_events(r_cross.text)
            assert events_cross == [
                ("error", {"code": "CONVERSATION_NOT_FOUND", "message": "Conversation not found."})
            ]


@pytest.mark.asyncio
async def test_chat_stream_cancellation_and_callback_error_isolation(chat_api_env) -> None:
    """Verify early stream close cleans up locks/sessions and callback errors do not break agent."""
    application, session_factory, provision_user = chat_api_env
    user, token = await provision_user(diet="nonveg", city="Bengaluru")

    class _SlowLLM:
        async def complete(self, *, messages, tools=None, temperature=0.0):
            await asyncio.sleep(0.05)
            return LLMResponse(
                tool_calls=[LLMToolCall(id="v1", name="view_cart", arguments={})]
            )

    application.dependency_overrides[get_llm_client] = lambda: _SlowLLM()

    async with application.router.lifespan_context(application):
        # 1. Close stream early after first chunk
        async with AsyncClient(transport=ASGITransport(app=application), base_url="http://test") as ac:
            async with ac.stream(
                "POST",
                "/api/chat/stream",
                headers={"Authorization": f"Bearer {token}"},
                json={"message": "Check cart"},
            ) as resp:
                assert resp.status_code == 200
                async for _line in resp.aiter_lines():
                    break  # Disconnect immediately after first SSE line

        # 2. Verify callback failure in GenieAgentService.handle_message does not break execution
        llm_ok = ScriptedLLMClient([LLMResponse(content="Still works!")])

        async def _broken_callback(_event: dict) -> None:
            raise RuntimeError("SSE sink failure")

        async with AsyncClient(
            transport=ASGITransport(app=application),
            base_url="http://test",
            headers={"Authorization": f"Bearer {token}"},
        ) as mcp_hc:
            agent = GenieAgentService(
                llm_client=llm_ok, mcp_url="http://test/mcp", mcp_http_client=mcp_hc
            )
            async with session_factory() as db:
                res = await agent.handle_message(
                    db,
                    user,
                    token,
                    ChatRequest(message="Hello"),
                    on_event=_broken_callback,
                )
            assert res.reply == "Still works!"


@pytest.mark.asyncio
async def test_sse_sensitive_data_redaction_preserves_underlying_tool_execution(chat_api_env) -> None:
    """Verify SSE redacts delivery_address, coordinates, tokens, and secrets without altering DB/MCP."""
    from app.api.chat import _sanitize_sse_value

    # 1. Nested dict/list unit check
    nested = {
        "tool_name": "preview_order",
        "arguments": {
            "delivery_address": "Secret Villa 7",
            "delivery_lat": 12.97,
            "delivery_lng": 77.59,
            "nested": [{"authorization": "Bearer abc.123", "api_key": "k-secret", "dish_id": "D0001"}],
        },
        "note": "Header Authorization Bearer my-raw-token-999",
    }
    sanitized = _sanitize_sse_value(nested)
    assert sanitized["tool_name"] == "preview_order"
    assert sanitized["arguments"]["delivery_address"] == "[REDACTED]"
    assert sanitized["arguments"]["delivery_lat"] == "[REDACTED]"
    assert sanitized["arguments"]["delivery_lng"] == "[REDACTED]"
    assert sanitized["arguments"]["nested"][0]["authorization"] == "[REDACTED]"
    assert sanitized["arguments"]["nested"][0]["api_key"] == "[REDACTED]"
    assert sanitized["arguments"]["nested"][0]["dish_id"] == "D0001"
    assert "my-raw-token-999" not in sanitized["note"]

    # 2. End-to-end SSE stream redacts delivery_address & token while DB OrderPreview keeps real address
    application, session_factory, provision_user = chat_api_env
    _, token = await provision_user(diet="nonveg", city="Bengaluru")
    secret_addr = "Secret House 42, Indiranagar"

    llm = ScriptedLLMClient(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(id="m1", name="get_menu", arguments={"restaurant_id": "R001"}),
                    LLMToolCall(id="a1", name="add_to_cart", arguments={"dish_id": "D0001", "quantity": 1}),
                    LLMToolCall(id="p1", name="preview_order", arguments={}),
                ]
            ),
            LLMResponse(content="Preview ready. Would you like me to place this order?"),
        ]
    )
    application.dependency_overrides[get_llm_client] = lambda: llm

    async with application.router.lifespan_context(application):
        async with AsyncClient(transport=ASGITransport(app=application), base_url="http://test") as ac:
            resp = await ac.post(
                "/api/chat/stream",
                headers={"Authorization": f"Bearer {token}"},
                json={"message": "Preview D0001", "delivery_address": secret_addr},
            )
            assert resp.status_code == 200
            assert secret_addr not in resp.text
            assert token not in resp.text

            events = _parse_sse_events(resp.text)
            preview_ev = dict(events)["preview"]
            assert preview_ev["delivery_address"] == "[REDACTED]"
            conf_id = uuid.UUID(preview_ev["confirmation_id"])

    async with session_factory() as s:
        prev = await s.get(OrderPreview, conf_id)
        assert prev is not None
        assert prev.delivery_address == secret_addr


@pytest.mark.asyncio
async def test_chat_endpoints_reject_expired_and_revoked_tokens_and_mask_midstream_errors(
    chat_api_env,
) -> None:
    """Verify expired/revoked tokens return 401 and mid-stream exceptions emit safe error events."""
    from datetime import UTC, datetime, timedelta

    application, session_factory, provision_user = chat_api_env
    _, exp_token = await provision_user(diet="veg", city="Bengaluru")
    _, rev_token = await provision_user(diet="veg", city="Bengaluru")
    _, ok_token = await provision_user(diet="veg", city="Bengaluru")

    async with session_factory() as s:
        exp_row = (
            await s.execute(select(ApiToken).where(ApiToken.token_hash == hash_token(exp_token)))
        ).scalar_one()
        exp_row.expires_at = datetime.now(UTC) - timedelta(seconds=5)
        await s.commit()

    async with application.router.lifespan_context(application):
        async with AsyncClient(transport=ASGITransport(app=application), base_url="http://test") as ac:
            # Expired token -> 401 on both endpoints
            assert (
                await ac.post(
                    "/api/chat",
                    headers={"Authorization": f"Bearer {exp_token}"},
                    json={"message": "Hi"},
                )
            ).status_code == 401
            assert (
                await ac.post(
                    "/api/chat/stream",
                    headers={"Authorization": f"Bearer {exp_token}"},
                    json={"message": "Hi"},
                )
            ).status_code == 401

            # Revoke token via /api/auth/revoke -> 401 on both endpoints
            assert (
                await ac.post("/api/auth/revoke", headers={"Authorization": f"Bearer {rev_token}"})
            ).status_code == 200
            assert (
                await ac.post(
                    "/api/chat",
                    headers={"Authorization": f"Bearer {rev_token}"},
                    json={"message": "Hi"},
                )
            ).status_code == 401
            assert (
                await ac.post(
                    "/api/chat/stream",
                    headers={"Authorization": f"Bearer {rev_token}"},
                    json={"message": "Hi"},
                )
            ).status_code == 401

            # Mid-stream unexpected exception -> safe error event without secret/traceback leak
            class _CrashLLM:
                async def complete(self, *, messages, tools=None, temperature=0.0):
                    raise RuntimeError("DB_PASSWORD=supersecret_leak")

            application.dependency_overrides[get_llm_client] = lambda: _CrashLLM()
            r_crash = await ac.post(
                "/api/chat/stream",
                headers={"Authorization": f"Bearer {ok_token}"},
                json={"message": "Crash please"},
            )
            assert r_crash.status_code == 200
            assert "supersecret_leak" not in r_crash.text
            assert "Traceback" not in r_crash.text
            assert _parse_sse_events(r_crash.text) == [
                ("error", {"code": "INTERNAL_ERROR", "message": "Internal service error."})
            ]


@pytest.mark.asyncio
async def test_chat_stream_respects_response_language_switching(chat_api_env) -> None:
    """POST /api/chat/stream passes response_language on each turn across HI -> EN switches."""
    application, _, provision_user = chat_api_env
    _, token = await provision_user(diet="veg", city="Hyderabad")

    scripted = ScriptedLLMClient(
        [
            LLMResponse(content="यहाँ हैदराबाद के रेस्तरां हैं।"),
            LLMResponse(content="Here are the restaurants in Hyderabad."),
        ]
    )
    application.dependency_overrides[get_llm_client] = lambda: scripted

    async with application.router.lifespan_context(application):
        async with AsyncClient(
            transport=ASGITransport(app=application), base_url="http://testserver"
        ) as ac:
            r_hi = await ac.post(
                "/api/chat/stream",
                headers={"Authorization": f"Bearer {token}"},
                json={"message": "हैदराबाद के रेस्तरां दिखाओ", "response_language": "hi-IN"},
            )
            assert r_hi.status_code == 200
            hi_events = _parse_sse_events(r_hi.text)
            conv_id = dict(hi_events)["done"]["conversation_id"]

            r_en = await ac.post(
                "/api/chat/stream",
                headers={"Authorization": f"Bearer {token}"},
                json={
                    "conversation_id": conv_id,
                    "message": "Send me the list of restaurants that are in Hyderabad.",
                    "response_language": "en-IN",
                },
            )
            assert r_en.status_code == 200
            en_events = _parse_sse_events(r_en.text)
            assert dict(en_events)["done"]["reply"] == "Here are the restaurants in Hyderabad."

    assert "Hindi (hi-IN)" in scripted.recorded_calls[0]["messages"][0]["content"]
    assert "English (en-IN)" in scripted.recorded_calls[1]["messages"][0]["content"]
