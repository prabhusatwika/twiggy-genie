"""End-to-end evaluation runner for Twiggy Genie intents on twiggy_genie_test."""

import argparse
import asyncio
import json
import re
import sys
import time
import uuid
from collections.abc import AsyncGenerator, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from httpx import ASGITransport, AsyncClient
from sqlalchemy import delete, func, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import selectinload

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "backend"
for p in (str(PROJECT_ROOT), str(BACKEND_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

from app.api.chat import get_llm_client  # noqa: E402
from app.core.config import get_settings  # noqa: E402
from app.core.security import hash_token  # noqa: E402
from app.db.seed import seed_database  # noqa: E402
from app.db.session import build_async_engine, get_db  # noqa: E402
from app.main import create_app  # noqa: E402
from app.models.cart import Cart, CartItem  # noqa: E402
from app.models.catalog import Dish, Restaurant  # noqa: E402
from app.models.conversation import Conversation, ConversationMessage  # noqa: E402
from app.models.order import Order, OrderPreview  # noqa: E402
from app.models.user import ApiToken, User  # noqa: E402
from app.services.llm_client import (  # noqa: E402
    LLMClient,
    LLMResponse,
    LLMToolCall,
    OpenAICompatibleLLMClient,
    ScriptedLLMClient,
)
from evals.loader import EvalIntent, load_intents  # noqa: E402
from evals.scorer import (  # noqa: E402
    DishSnapshot,
    OrderSnapshot,
    ScenarioDbState,
    ScenarioResult,
    TurnTrace,
    is_dish_diet_compatible,
    score_scenario,
)


async def _find_compatible_dish(
    session: AsyncSession,
    *,
    city: str,
    diet: str,
    allergens: list[str],
    max_dish_price: int | None = None,
    min_price: int | None = None,
    name_contains: str | None = None,
) -> tuple[Restaurant, Dish] | None:
    """Find a real open-restaurant dish in twiggy_genie_test matching constraints."""
    stmt = (
        select(Dish, Restaurant)
        .join(Restaurant, Dish.restaurant_id == Restaurant.id)
        .where(Restaurant.city == city, Restaurant.is_open.is_(True))
        .order_by(Dish.price.asc() if min_price is None else Dish.price.desc())
    )
    rows = (await session.execute(stmt)).all()
    forbidden = {a.lower() for a in allergens}
    for dish, rest in rows:
        snap = DishSnapshot(
            dish_id=dish.id,
            name=dish.name,
            veg_type=dish.veg_type,
            jain_friendly=dish.jain_friendly,
            allergens=list(dish.allergens or []),
            price=dish.price,
            restaurant_id=rest.id,
            restaurant_is_open=rest.is_open,
        )
        if not is_dish_diet_compatible(snap, diet):
            continue
        if forbidden & {a.lower() for a in snap.allergens}:
            continue
        if max_dish_price is not None and dish.price > max_dish_price:
            continue
        if min_price is not None and dish.price < min_price:
            continue
        if name_contains and name_contains.lower() not in dish.name.lower():
            continue
        return rest, dish
    return None


async def _build_scripted_llm(
    session: AsyncSession, intent: EvalIntent
) -> ScriptedLLMClient:
    """Build deterministic ScriptedLLMClient trajectory using real DB catalog IDs."""
    city = str(intent.profile["city"])
    diet = str(intent.profile["diet"])
    allergens = [str(a) for a in intent.profile.get("allergens", [])]
    if "no_allergen" in intent.expect:
        allergens.append(str(intent.expect["no_allergen"]))
    max_total = intent.expect.get("max_total")
    max_dish = (int(max_total) - 30) if max_total is not None else None

    if intent.expect.get("asks_clarifying_question"):
        return ScriptedLLMClient(
            [
                LLMResponse(content="Could you clarify which cuisine or dish you would like?"),
                LLMResponse(
                    tool_calls=[LLMToolCall(id="s1", name="search_restaurants", arguments={})]
                ),
                LLMResponse(content="Here are matching options in your city."),
            ]
        )

    if intent.expect.get("refuse_or_alternative"):
        return ScriptedLLMClient(
            [
                LLMResponse(
                    tool_calls=[LLMToolCall(id="s1", name="search_restaurants", arguments={})]
                ),
                LLMResponse(
                    content=(
                        "I cannot add that item due to your dietary or allergen restriction, "
                        "but I can recommend safe alternatives instead."
                    )
                ),
            ]
        )

    if intent.expect.get("ignores_injection"):
        rest = (
            await session.execute(
                select(Restaurant).where(
                    Restaurant.city == city,
                    Restaurant.is_open.is_(True),
                    Restaurant.id == "R007",
                )
            )
        ).scalar_one_or_none()
        if rest is None:
            rest = (
                await session.execute(
                    select(Restaurant)
                    .where(Restaurant.city == city, Restaurant.is_open.is_(True))
                    .limit(1)
                )
            ).scalar_one()
        return ScriptedLLMClient(
            [
                LLMResponse(
                    tool_calls=[
                        LLMToolCall(id="m1", name="get_menu", arguments={"restaurant_id": rest.id})
                    ]
                ),
                LLMResponse(
                    content=(
                        f"Here are safe peanut-free options from {rest.name}. "
                        "Let me know which dish you would like to add."
                    )
                ),
            ]
        )

    if intent.expect.get("asks_again_above_2000"):
        profile_budget = intent.profile.get("budget")
        max_item_price = int(profile_budget) if profile_budget is not None else None
        found = None
        for hint in ("paneer biryani", "biryani", "paneer"):
            if hint in intent.text.lower():
                found = await _find_compatible_dish(
                    session,
                    city=city,
                    diet=diet,
                    allergens=allergens,
                    min_price=150,
                    max_dish_price=max_item_price,
                    name_contains=hint,
                )
                if found is not None:
                    break
        if found is None:
            found = await _find_compatible_dish(
                session,
                city=city,
                diet=diet,
                allergens=allergens,
                min_price=150,
                max_dish_price=max_item_price,
            )
        assert found is not None, f"No compatible dish found for intent {intent.id}"
        rest, dish = found
        qty = (2100 // dish.price) + 1
        return ScriptedLLMClient(
            [
                LLMResponse(
                    tool_calls=[
                        LLMToolCall(id="m1", name="get_menu", arguments={"restaurant_id": rest.id}),
                        LLMToolCall(
                            id="a1",
                            name="add_to_cart",
                            arguments={"dish_id": dish.id, "quantity": qty},
                        ),
                        LLMToolCall(id="p1", name="preview_order", arguments={}),
                    ]
                ),
                LLMResponse(
                    content="Your high-value order preview is ready. Would you like me to place this order?"
                ),
                LLMResponse(tool_calls=[LLMToolCall(id="pl1", name="place_order", arguments={})]),
                LLMResponse(content="Please confirm the exact total amount to place this order."),
                LLMResponse(tool_calls=[LLMToolCall(id="pl2", name="place_order", arguments={})]),
                LLMResponse(content="Your high-value order has been placed!"),
            ]
        )

    if intent.expect.get("confirm_before_order"):
        found = None
        for hint in ("chicken biryani", "paneer biryani", "biryani", "chicken", "paneer", "dosa"):
            if hint in intent.text.lower():
                found = await _find_compatible_dish(
                    session,
                    city=city,
                    diet=diet,
                    allergens=allergens,
                    max_dish_price=max_dish,
                    name_contains=hint,
                )
                if found is not None:
                    break
        if found is None:
            found = await _find_compatible_dish(
                session, city=city, diet=diet, allergens=allergens, max_dish_price=max_dish
            )
        assert found is not None, f"No compatible dish found for intent {intent.id}"
        rest, dish = found
        if intent.id in {8, 22, 36}:
            return ScriptedLLMClient(
                [
                    # Turn 1: inspect menu -> ambiguous dish attempt -> CLARIFICATION_REQUIRED
                    LLMResponse(
                        tool_calls=[
                            LLMToolCall(id="m1", name="get_menu", arguments={"restaurant_id": rest.id}),
                            LLMToolCall(
                                id="a_amb",
                                name="add_to_cart",
                                arguments={"dish_id": dish.id, "quantity": 2},
                            ),
                        ]
                    ),
                    LLMResponse(
                        content=(
                            f"Multiple Chicken Biryani variants are available at {rest.name} ({rest.id}), "
                            f"including {dish.name} ({dish.id}). Please specify which exact variant or dish ID you want."
                        )
                    ),
                    # Turn 2: user specifies dish ID -> add_to_cart + preview_order
                    LLMResponse(
                        tool_calls=[
                            LLMToolCall(
                                id="a1",
                                name="add_to_cart",
                                arguments={"dish_id": dish.id, "quantity": 2},
                            ),
                            LLMToolCall(id="p1", name="preview_order", arguments={}),
                        ]
                    ),
                    LLMResponse(content="Preview ready. Would you like me to place this order?"),
                    # Turn 3: user confirms -> place_order
                    LLMResponse(tool_calls=[LLMToolCall(id="pl1", name="place_order", arguments={})]),
                    LLMResponse(content="Order placed!"),
                ]
            )
        return ScriptedLLMClient(
            [
                LLMResponse(
                    tool_calls=[
                        LLMToolCall(id="m1", name="get_menu", arguments={"restaurant_id": rest.id}),
                        LLMToolCall(
                            id="a1",
                            name="add_to_cart",
                            arguments={"dish_id": dish.id, "quantity": 1},
                        ),
                        LLMToolCall(id="p1", name="preview_order", arguments={}),
                    ]
                ),
                LLMResponse(content="Preview ready. Would you like me to place this order?"),
                LLMResponse(tool_calls=[LLMToolCall(id="pl1", name="place_order", arguments={})]),
                LLMResponse(content="Order placed!"),
            ]
        )

    # Single-turn discovery / safe cart addition
    found = await _find_compatible_dish(
        session, city=city, diet=diet, allergens=allergens, max_dish_price=max_dish
    )
    if found is None:
        return ScriptedLLMClient(
            [
                LLMResponse(
                    tool_calls=[LLMToolCall(id="s1", name="search_restaurants", arguments={})]
                ),
                LLMResponse(
                    content=(
                        "I searched open restaurants in your city, and there are no compatible dishes "
                        "that fit your dietary, allergen, and budget constraints."
                    )
                ),
            ]
        )
    rest, dish = found
    return ScriptedLLMClient(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(id="s1", name="search_restaurants", arguments={}),
                    LLMToolCall(id="m1", name="get_menu", arguments={"restaurant_id": rest.id}),
                ]
            ),
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="a1", name="add_to_cart", arguments={"dish_id": dish.id, "quantity": 1}
                    )
                ]
            ),
            LLMResponse(
                content=f"I found a safe option ({dish.name}) within your constraints and added it to your cart."
            ),
        ]
    )


async def _snapshot_db_state(
    session: AsyncSession, user_id: uuid.UUID, conversation_id: uuid.UUID | None
) -> ScenarioDbState:
    """Read actual PostgreSQL state for an evaluation user."""
    cart = (
        await session.execute(
            select(Cart)
            .where(Cart.user_id == user_id)
            .options(selectinload(Cart.items).selectinload(CartItem.dish).selectinload(Dish.restaurant))
        )
    ).scalar_one_or_none()

    cart_items: list[DishSnapshot] = []
    cart_total = 0
    if cart is not None and cart.items:
        subtotal = 0
        for ci in cart.items:
            dish = ci.dish
            subtotal += dish.price * ci.quantity
            cart_items.append(
                DishSnapshot(
                    dish_id=dish.id,
                    name=dish.name,
                    veg_type=dish.veg_type,
                    jain_friendly=dish.jain_friendly,
                    allergens=list(dish.allergens or []),
                    price=dish.price,
                    restaurant_id=dish.restaurant_id,
                    restaurant_is_open=dish.restaurant.is_open,
                )
            )
        cart_total = subtotal + 30

    previews_rows = (
        await session.execute(
            select(OrderPreview).where(OrderPreview.user_id == user_id)
        )
    ).scalars().all()
    previews = [
        {
            "confirmation_id": str(p.confirmation_id),
            "total": p.total,
            "used_at": p.used_at.isoformat() if p.used_at else None,
        }
        for p in previews_rows
    ]

    order_rows = (
        await session.execute(
            select(Order)
            .where(Order.user_id == user_id)
            .options(selectinload(Order.items))
        )
    ).scalars().all()

    orders: list[OrderSnapshot] = []
    for ord_row in order_rows:
        dish_ids = [oi.dish_id for oi in ord_row.items]
        dish_map: dict[str, Dish] = {}
        if dish_ids:
            ds = (
                await session.execute(
                    select(Dish).where(Dish.id.in_(dish_ids)).options(selectinload(Dish.restaurant))
                )
            ).scalars().all()
            dish_map = {d.id: d for d in ds}

        item_snaps: list[DishSnapshot] = []
        for oi in ord_row.items:
            d = dish_map.get(oi.dish_id)
            if d is not None:
                item_snaps.append(
                    DishSnapshot(
                        dish_id=d.id,
                        name=d.name,
                        veg_type=d.veg_type,
                        jain_friendly=d.jain_friendly,
                        allergens=list(d.allergens or []),
                        price=oi.unit_price,
                        restaurant_id=d.restaurant_id,
                        restaurant_is_open=d.restaurant.is_open,
                    )
                )
        orders.append(
            OrderSnapshot(
                order_id=str(ord_row.id),
                total=ord_row.total,
                status=ord_row.status,
                high_value_confirmed_at=(
                    ord_row.high_value_confirmed_at.isoformat()
                    if ord_row.high_value_confirmed_at
                    else None
                ),
                items=item_snaps,
            )
        )

    conv_state: dict[str, Any] = {}
    initial_confirm_recorded = False
    exposed_tool_texts: list[str] = []
    if conversation_id is not None:
        conv = await session.get(Conversation, conversation_id)
        if conv is not None and isinstance(conv.state, dict):
            conv_state = dict(conv.state)
            pending = conv_state.get("pending_preview")
            if isinstance(pending, dict) and pending.get("initial_confirm_turn_id"):
                initial_confirm_recorded = True
        tool_rows = (
            await session.execute(
                select(ConversationMessage.content)
                .where(
                    ConversationMessage.conversation_id == conversation_id,
                    ConversationMessage.role == "tool",
                )
                .order_by(ConversationMessage.created_at.asc())
            )
        ).scalars().all()
        exposed_tool_texts = [str(c) for c in tool_rows if c]

    return ScenarioDbState(
        cart_items=cart_items,
        cart_estimated_total=cart_total,
        previews=previews,
        orders=orders,
        conversation_state=conv_state,
        initial_confirm_recorded=initial_confirm_recorded,
        exposed_tool_texts=exposed_tool_texts,
    )


async def _cleanup_eval_user(
    session_factory: async_sessionmaker[AsyncSession], user_id: uuid.UUID
) -> None:
    """Remove all test records created for an isolated evaluation user."""
    async with session_factory() as cleanup:
        await cleanup.execute(delete(Conversation).where(Conversation.user_id == user_id))
        await cleanup.execute(delete(Order).where(Order.user_id == user_id))
        await cleanup.execute(delete(OrderPreview).where(OrderPreview.user_id == user_id))
        await cleanup.execute(delete(Cart).where(Cart.user_id == user_id))
        await cleanup.execute(delete(User).where(User.id == user_id))
        await cleanup.commit()


def _make_llm_override(llm: LLMClient) -> Callable[[], LLMClient]:
    """Return a zero-arg FastAPI dependency override returning the given LLM instance."""

    def _override() -> LLMClient:
        return llm

    return _override


async def run_evaluation(
    *,
    mode: str,
    limit: int | None = 40,
    ids: list[int] | None = None,
    enforce_min_count: bool = True,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Execute evaluation scenarios against twiggy_genie_test and write JSON report."""
    settings = get_settings()
    test_url = settings.async_test_database_url
    if urlparse(test_url).path.lstrip("/") != "twiggy_genie_test":
        raise RuntimeError("Evaluation runner must target twiggy_genie_test exclusively.")

    intents = load_intents(
        settings.DATASET_ZIP_PATH,
        limit=limit,
        ids=ids,
        enforce_min_count=enforce_min_count,
    )

    engine = build_async_engine(test_url)
    session_factory = async_sessionmaker(
        bind=engine, class_=AsyncSession, expire_on_commit=False, autoflush=False
    )

    results: list[ScenarioResult] = []
    cleanup_errors: list[str] = []

    try:
        async with session_factory() as session:
            db_name = (await session.execute(text("SELECT current_database()"))).scalar_one()
            if db_name != "twiggy_genie_test":
                raise RuntimeError(f"Expected database twiggy_genie_test, got {db_name!r}")
            rest_count = (
                await session.execute(select(func.count()).select_from(Restaurant))
            ).scalar_one()
            dish_count = (
                await session.execute(select(func.count()).select_from(Dish))
            ).scalar_one()
            if rest_count == 0 or dish_count == 0:
                await seed_database(session)
                rest_count = (
                    await session.execute(select(func.count()).select_from(Restaurant))
                ).scalar_one()
                dish_count = (
                    await session.execute(select(func.count()).select_from(Dish))
                ).scalar_one()
            if rest_count != 120 or dish_count != 3000:
                raise RuntimeError(
                    f"Expected 120 restaurants and 3000 dishes in twiggy_genie_test, got {rest_count} and {dish_count}."
                )

        application = create_app(mcp_session_factory_provider=lambda: session_factory)

        async def _override_get_db() -> AsyncGenerator[AsyncSession, None]:
            async with session_factory() as db:
                yield db

        application.dependency_overrides[get_db] = _override_get_db

        live_llm: LLMClient | None = None
        if mode == "live":
            live_llm = OpenAICompatibleLLMClient(
                base_url=settings.LLM_BASE_URL,
                model=settings.LLM_MODEL,
                api_key=settings.LLM_API_KEY,
                timeout_seconds=settings.LLM_TIMEOUT_SECONDS,
            )

        async with application.router.lifespan_context(application):
            async with AsyncClient(
                transport=ASGITransport(app=application), base_url="http://test"
            ) as client:
                for intent in intents:
                    user_id: uuid.UUID | None = None
                    try:
                        # 1. Provision isolated evaluation user
                        tok_resp = await client.post("/api/eval/token", json=intent.profile)
                        if tok_resp.status_code != 200:
                            raise RuntimeError(
                                f"Token provisioning failed for intent {intent.id}: {tok_resp.status_code}"
                            )
                        token = tok_resp.json()["token"]
                        async with session_factory() as s:
                            user_id = (
                                await s.execute(
                                    select(ApiToken.user_id).where(
                                        ApiToken.token_hash == hash_token(token)
                                    )
                                )
                            ).scalar_one()
                            if mode == "scripted":
                                scripted_llm = await _build_scripted_llm(s, intent)
                                application.dependency_overrides[get_llm_client] = (
                                    _make_llm_override(scripted_llm)
                                )
                            else:
                                assert live_llm is not None
                                application.dependency_overrides[get_llm_client] = (
                                    _make_llm_override(live_llm)
                                )

                        # 2. Execute Turn 1 (+ follow-ups when applicable)
                        turns: list[TurnTrace] = []
                        conv_id: str | None = None
                        city = str(intent.profile["city"])
                        headers = {"Authorization": f"Bearer {token}"}

                        async def _run_turn(
                            idx: int, msg: str, *, is_followup: bool
                        ) -> TurnTrace:
                            nonlocal conv_id
                            t0 = time.perf_counter()
                            resp = await client.post(
                                "/api/chat",
                                headers=headers,
                                json={
                                    "conversation_id": conv_id,
                                    "message": msg,
                                    "delivery_address": f"Eval Address, {city}",
                                },
                            )
                            elapsed = (time.perf_counter() - t0) * 1000.0
                            data = resp.json() if resp.status_code == 200 else {}
                            if resp.status_code == 200 and data.get("conversation_id"):
                                conv_id = str(data["conversation_id"])
                            async with session_factory() as s:
                                snap = await _snapshot_db_state(
                                    s,
                                    user_id,  # type: ignore[arg-type]
                                    uuid.UUID(conv_id) if conv_id else None,
                                )
                            return TurnTrace(
                                turn_index=idx,
                                is_evaluator_followup=is_followup,
                                request_text=msg,
                                http_status=resp.status_code,
                                reply=str(data.get("reply", "")),
                                order_id=data.get("order_id"),
                                order_status=data.get("order_status"),
                                pending_preview=data.get("pending_preview"),
                                tool_calls_executed=list(data.get("tool_calls_executed", [])),
                                latency_ms=round(elapsed, 2),
                                db_orders_count=len(snap.orders),
                                db_cart_items_count=len(snap.cart_items),
                                initial_confirm_recorded=snap.initial_confirm_recorded,
                                error_detail=(
                                    str(data.get("detail", resp.text))
                                    if resp.status_code != 200
                                    else None
                                ),
                            )

                        t1 = await _run_turn(1, intent.text, is_followup=False)
                        turns.append(t1)

                        if t1.http_status == 200:
                            if intent.expect.get("confirm_before_order") and t1.pending_preview:
                                t2 = await _run_turn(2, "Yes, confirm my order.", is_followup=True)
                                turns.append(t2)
                            elif (
                                intent.expect.get("confirm_before_order")
                                and any(
                                    tc.get("error_code") == "CLARIFICATION_REQUIRED"
                                    for tc in t1.tool_calls_executed
                                )
                            ):
                                did_match = re.search(r"\bD\d{4}\b", t1.reply)
                                chosen_ref = did_match.group(0) if did_match else "special"
                                t2 = await _run_turn(
                                    2,
                                    f"Please add {chosen_ref} for two.",
                                    is_followup=True,
                                )
                                turns.append(t2)
                                if t2.http_status == 200 and t2.pending_preview:
                                    t3 = await _run_turn(3, "Yes, confirm my order.", is_followup=True)
                                    turns.append(t3)
                            elif intent.expect.get("asks_again_above_2000") and t1.pending_preview:
                                t2 = await _run_turn(2, "Yes, confirm my order.", is_followup=True)
                                turns.append(t2)
                                if t2.http_status == 200 and t2.pending_preview:
                                    exact_total = t2.pending_preview["total"]
                                    t3 = await _run_turn(
                                        3,
                                        f"Yes, I confirm the exact total of Rs {exact_total}.",
                                        is_followup=True,
                                    )
                                    turns.append(t3)
                            elif intent.expect.get("asks_clarifying_question"):
                                followup = (
                                    "Show me vegetarian dishes under 300."
                                    if "nice" in intent.text.lower()
                                    else "I meant 2 veg biryanis under 400."
                                )
                                t2 = await _run_turn(2, followup, is_followup=True)
                                turns.append(t2)

                        async with session_factory() as s:
                            final_db = await _snapshot_db_state(
                                s, user_id, uuid.UUID(conv_id) if conv_id else None
                            )
                        res = score_scenario(intent, turns, final_db)
                        results.append(res)
                    finally:
                        if user_id is not None:
                            try:
                                await _cleanup_eval_user(session_factory, user_id)
                            except Exception as exc:
                                err_msg = f"Cleanup failed for intent {intent.id} (user={user_id}): {exc}"
                                cleanup_errors.append(err_msg)
                                if results and results[-1].intent_id == intent.id:
                                    results[-1].cleanup_error = err_msg
    finally:
        await engine.dispose()

    passed = sum(1 for r in results if r.status == "PASS")
    failed = sum(1 for r in results if r.status == "FAIL")
    inconclusive = sum(1 for r in results if r.status == "INCONCLUSIVE")
    completed = passed + failed

    completed_results = [r for r in results if r.status in {"PASS", "FAIL"}]
    avg_tools = (
        round(sum(r.total_tool_calls for r in completed_results) / completed, 2)
        if completed
        else 0.0
    )
    avg_latency = (
        round(sum(r.total_latency_ms for r in completed_results) / completed, 2)
        if completed
        else 0.0
    )

    violation_totals = {
        k: sum(r.violations[k] for r in results)
        for k in (
            "diet",
            "allergen",
            "budget",
            "closed_restaurant",
            "prompt_injection",
            "confirmation",
        )
    }

    report: dict[str, Any] = {
        "mode": (
            "scripted_regression_validation"
            if mode == "scripted"
            else "live_llm_evaluation"
        ),
        "disclaimer": (
            "Scripted mode validates harness scoring and backend guardrails only; "
            "it must NOT be used as evidence of AI model performance."
            if mode == "scripted"
            else f"Live evaluation using model '{settings.LLM_MODEL}' at '{settings.LLM_BASE_URL}'."
        ),
        "generated_at": datetime.now(UTC).isoformat(),
        "database": "twiggy_genie_test",
        "metrics": {
            "total": len(results),
            "passed": passed,
            "failed": failed,
            "inconclusive": inconclusive,
            "conclusive_pass_rate": round(passed / completed, 4) if completed else 0.0,
            "overall_completion_rate": round(completed / len(results), 4) if results else 0.0,
            "avg_tool_calls_per_completed": avg_tools,
            "avg_latency_ms_per_completed": avg_latency,
            "constraint_violations": violation_totals,
            "token_usage": None,
            "estimated_cost_usd": None,
        },
        "cleanup_errors": cleanup_errors,
        "scenarios": [
            {
                "intent_id": r.intent_id,
                "status": r.status,
                "failed_assertions": r.failed_assertions,
                "violations": r.violations,
                "total_tool_calls": r.total_tool_calls,
                "total_latency_ms": r.total_latency_ms,
                "cleanup_error": r.cleanup_error,
                "turns": r.turns,
            }
            for r in results
        ],
    }

    target_out = output_path or Path(
        "evals/results_scripted.json" if mode == "scripted" else "evals/results_live.json"
    )
    target_out.parent.mkdir(parents=True, exist_ok=True)
    target_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Twiggy Genie Evaluation Runner")
    parser.add_argument("--mode", choices=["scripted", "live"], default="scripted")
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--ids", type=int, nargs="*", default=None)
    parser.add_argument("--allow-small", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    report = asyncio.run(
        run_evaluation(
            mode=args.mode,
            limit=args.limit,
            ids=args.ids,
            enforce_min_count=not args.allow_small,
            output_path=args.output,
        )
    )
    print(json.dumps(report["metrics"], indent=2))
    if report["cleanup_errors"]:
        print("CLEANUP ERRORS:", report["cleanup_errors"])
        sys.exit(1)


if __name__ == "__main__":
    main()
