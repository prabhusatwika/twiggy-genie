"""Phase 5A authentication and user-isolation tests against twiggy_genie_test."""

from collections.abc import AsyncGenerator
from datetime import UTC, datetime, timedelta
from urllib.parse import urlparse

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.security import hash_token
from app.db.session import build_async_engine, get_db
from app.main import create_app
from app.models.user import ApiToken, User


@pytest_asyncio.fixture
async def test_session() -> AsyncGenerator[AsyncSession, None]:
    """Provide an isolated AsyncSession on twiggy_genie_test rolled back after each test."""
    settings = get_settings()
    test_url = settings.async_test_database_url
    assert urlparse(test_url).path.lstrip("/") == "twiggy_genie_test"

    engine = build_async_engine(test_url)
    try:
        async with engine.connect() as conn:
            outer_tx = await conn.begin()
            session = AsyncSession(
                bind=conn,
                expire_on_commit=False,
                join_transaction_mode="create_savepoint",
            )
            try:
                db_name = (await session.execute(text("SELECT current_database()"))).scalar_one()
                assert db_name == "twiggy_genie_test"
                yield session
            finally:
                await session.close()
                await outer_tx.rollback()
    finally:
        await engine.dispose()


@pytest_asyncio.fixture
async def client(test_session: AsyncSession) -> AsyncGenerator[AsyncClient, None]:
    """Return an AsyncClient bound to the FastAPI app with get_db overridden to test_session."""
    app = create_app()

    async def _override_get_db() -> AsyncGenerator[AsyncSession, None]:
        yield test_session

    app.dependency_overrides[get_db] = _override_get_db
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        yield ac
    app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_eval_token_contract_and_hashed_storage(
    client: AsyncClient, test_session: AsyncSession
) -> None:
    """POST /api/eval/token returns exact {'token': '...'} and stores only SHA-256 hash."""
    resp = await client.post(
        "/api/eval/token",
        json={
            "diet": "eggetarian",
            "allergens": [" Peanut ", "dairy", "peanut"],
            "city": "Hyderabad",
            "budget": 500,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert list(body.keys()) == ["token"]
    raw_token = body["token"]
    assert isinstance(raw_token, str) and len(raw_token) >= 32

    expected_hash = hash_token(raw_token)
    assert expected_hash != raw_token
    assert len(expected_hash) == 64

    token_row = (
        await test_session.execute(
            select(ApiToken).where(ApiToken.token_hash == expected_hash)
        )
    ).scalar_one()
    assert token_row.revoked_at is None
    assert token_row.expires_at > datetime.now(UTC) + timedelta(hours=23)

    user_row = await test_session.get(User, token_row.user_id)
    assert user_row is not None
    assert user_row.is_eval is True
    assert user_row.email is None
    assert user_row.password_hash is None
    assert user_row.diet == "eggetarian"
    assert user_row.allergens == ["peanut", "dairy"]
    assert user_row.city == "Hyderabad"
    assert user_row.budget == 500


@pytest.mark.asyncio
async def test_valid_bearer_resolves_user_and_ignores_client_user_id(
    client: AsyncClient,
) -> None:
    """GET /api/auth/me resolves user from Bearer token and exposes only safe fields."""
    tok_resp = await client.post(
        "/api/eval/token",
        json={"diet": "jain", "allergens": ["gluten"], "city": "Mumbai"},
    )
    token = tok_resp.json()["token"]

    me_resp = await client.get(
        "/api/auth/me?user_id=00000000-0000-0000-0000-000000000000",
        headers={
            "Authorization": f"Bearer {token}",
            "X-User-Id": "00000000-0000-0000-0000-000000000000",
        },
    )
    assert me_resp.status_code == 200
    profile = me_resp.json()
    assert profile["diet"] == "jain"
    assert profile["allergens"] == ["gluten"]
    assert profile["city"] == "Mumbai"
    assert profile["budget"] is None
    assert profile["is_eval"] is True
    assert profile["id"] != "00000000-0000-0000-0000-000000000000"
    assert "password_hash" not in profile
    assert "token_hash" not in profile


@pytest.mark.asyncio
async def test_invalid_missing_and_malformed_tokens_return_generic_401(
    client: AsyncClient,
) -> None:
    """Missing, malformed, and unknown tokens all return identical generic 401."""
    expected_detail = "Invalid or expired authentication token"

    r_missing = await client.get("/api/auth/me")
    r_basic = await client.get("/api/auth/me", headers={"Authorization": "Basic abc123"})
    r_empty = await client.get("/api/auth/me", headers={"Authorization": "Bearer   "})
    r_unknown = await client.get("/api/auth/me", headers={"Authorization": "Bearer nonexistent-token"})

    for resp in (r_missing, r_basic, r_empty, r_unknown):
        assert resp.status_code == 401
        assert resp.json()["detail"] == expected_detail


@pytest.mark.asyncio
async def test_expired_token_rejected_with_generic_401(
    client: AsyncClient, test_session: AsyncSession
) -> None:
    """Expired bearer tokens must be rejected with generic 401."""
    tok_resp = await client.post(
        "/api/eval/token",
        json={"diet": "veg", "allergens": [], "city": "Delhi"},
    )
    raw_token = tok_resp.json()["token"]

    token_row = (
        await test_session.execute(
            select(ApiToken).where(ApiToken.token_hash == hash_token(raw_token))
        )
    ).scalar_one()
    token_row.expires_at = datetime.now(UTC) - timedelta(seconds=1)
    await test_session.flush()

    resp = await client.get("/api/auth/me", headers={"Authorization": f"Bearer {raw_token}"})
    assert resp.status_code == 401
    assert resp.json()["detail"] == "Invalid or expired authentication token"


@pytest.mark.asyncio
async def test_revoked_token_rejected_and_independent_users_isolated(
    client: AsyncClient,
) -> None:
    """Revoking user A's token rejects A without affecting independent eval user B."""
    t_a = (
        await client.post(
            "/api/eval/token",
            json={"diet": "veg", "allergens": ["peanut"], "city": "Bengaluru", "budget": 300},
        )
    ).json()["token"]
    t_b = (
        await client.post(
            "/api/eval/token",
            json={"diet": "nonveg", "allergens": [], "city": "Chennai", "budget": 900},
        )
    ).json()["token"]
    assert t_a != t_b

    me_a = (await client.get("/api/auth/me", headers={"Authorization": f"Bearer {t_a}"})).json()
    me_b = (await client.get("/api/auth/me", headers={"Authorization": f"Bearer {t_b}"})).json()
    assert me_a["id"] != me_b["id"]
    assert me_a["diet"] == "veg" and me_b["diet"] == "nonveg"

    # Revoke A
    rev_resp = await client.post("/api/auth/revoke", headers={"Authorization": f"Bearer {t_a}"})
    assert rev_resp.status_code == 200
    assert rev_resp.json() == {"revoked": True}

    # A is now rejected with generic 401; B still works
    after_a = await client.get("/api/auth/me", headers={"Authorization": f"Bearer {t_a}"})
    assert after_a.status_code == 401
    assert after_a.json()["detail"] == "Invalid or expired authentication token"

    after_b = await client.get("/api/auth/me", headers={"Authorization": f"Bearer {t_b}"})
    assert after_b.status_code == 200
    assert after_b.json()["id"] == me_b["id"]


@pytest.mark.asyncio
async def test_eval_token_validation_errors(client: AsyncClient) -> None:
    """Invalid diet, unknown allergen, empty city, or non-positive budget return 422."""
    bad_payloads = [
        {"diet": "vegan", "allergens": [], "city": "Pune"},
        {"diet": "veg", "allergens": ["sesame"], "city": "Pune"},
        {"diet": "veg", "allergens": [], "city": "   "},
        {"diet": "veg", "allergens": [], "city": "Pune", "budget": 0},
    ]
    for payload in bad_payloads:
        resp = await client.post("/api/eval/token", json=payload)
        assert resp.status_code == 422


@pytest.mark.asyncio
async def test_web_register_argon2_duplicate_and_malformed_hash_safety(
    client: AsyncClient, test_session: AsyncSession
) -> None:
    """Register creates web user with Argon2id hash, rejects duplicate/case-variant email, and handles malformed hashes."""
    from app.core.security import verify_password

    assert verify_password("secret123", "not-a-valid-argon2-hash") is False
    assert verify_password("", "") is False

    reg = await client.post(
        "/api/auth/register",
        json={
            "email": "  Student@Example.COM ",
            "password": "StrongPassword123!",
            "diet": "veg",
            "allergens": ["Peanut", "dairy"],
            "city": "Hyderabad",
            "budget": 600,
            "default_address": "10 Jubilee Hills, Hyderabad",
        },
    )
    assert reg.status_code == 201
    body = reg.json()
    assert isinstance(body["token"], str) and len(body["token"]) >= 32
    assert body["user"]["is_eval"] is False
    assert body["user"]["diet"] == "veg"
    assert body["user"]["allergens"] == ["peanut", "dairy"]
    assert body["user"]["city"] == "Hyderabad"
    assert body["user"]["budget"] == 600
    assert body["user"]["default_address"] == "10 Jubilee Hills, Hyderabad"
    assert "password_hash" not in body["user"]

    user_row = (
        await test_session.execute(select(User).where(User.email == "student@example.com"))
    ).scalar_one()
    assert user_row.is_eval is False
    assert user_row.password_hash is not None
    assert user_row.password_hash.startswith("$argon2id$")
    assert user_row.password_hash != "StrongPassword123!"
    assert verify_password("StrongPassword123!", user_row.password_hash) is True

    # Duplicate / case-insensitive email -> 409
    dup = await client.post(
        "/api/auth/register",
        json={
            "email": "student@example.com",
            "password": "AnotherPassword123!",
            "diet": "veg",
            "city": "Pune",
        },
    )
    assert dup.status_code == 409


@pytest.mark.asyncio
async def test_web_login_errors_eval_rejection_and_revocation(
    client: AsyncClient, test_session: AsyncSession
) -> None:
    """Verify web login, generic 401 on bad credentials, eval-user rejection, and token revocation."""
    reg = await client.post(
        "/api/auth/register",
        json={
            "email": "loginuser@example.com",
            "password": "CorrectPassword1!",
            "diet": "jain",
            "city": "Pune",
        },
    )
    assert reg.status_code == 201

    ok_login = await client.post(
        "/api/auth/login",
        json={"email": "  LoginUser@Example.com ", "password": "CorrectPassword1!"},
    )
    assert ok_login.status_code == 200
    login_token = ok_login.json()["token"]
    assert ok_login.json()["user"]["diet"] == "jain"

    me = await client.get("/api/auth/me", headers={"Authorization": f"Bearer {login_token}"})
    assert me.status_code == 200

    # Wrong password and unknown email must return identical generic 401
    wrong_pw = await client.post(
        "/api/auth/login",
        json={"email": "loginuser@example.com", "password": "WrongPassword!"},
    )
    unknown_em = await client.post(
        "/api/auth/login",
        json={"email": "nobody@example.com", "password": "WrongPassword!"},
    )
    assert wrong_pw.status_code == 401
    assert unknown_em.status_code == 401
    assert wrong_pw.json()["detail"] == unknown_em.json()["detail"] == "Invalid email or password."

    # Eval users cannot log in via email/password
    eval_resp = await client.post(
        "/api/eval/token",
        json={"diet": "veg", "allergens": [], "city": "Bengaluru", "budget": 400},
    )
    assert eval_resp.status_code == 200
    eval_user = (
        await test_session.execute(
            select(User).where(User.is_eval.is_(True)).order_by(User.created_at.desc()).limit(1)
        )
    ).scalar_one()
    assert eval_user.email is None

    # Revoke web login token
    rev = await client.post("/api/auth/revoke", headers={"Authorization": f"Bearer {login_token}"})
    assert rev.status_code == 200
    after_rev = await client.get("/api/auth/me", headers={"Authorization": f"Bearer {login_token}"})
    assert after_rev.status_code == 401


@pytest.mark.asyncio
async def test_web_profile_patch_and_cart_isolation(
    client: AsyncClient, test_session: AsyncSession
) -> None:
    """Verify PATCH /api/auth/me updates, budget clearing, invalid values, and per-user cart isolation."""
    from app.models.catalog import Dish, Restaurant

    reg_a = await client.post(
        "/api/auth/register",
        json={
            "email": "usera@example.com",
            "password": "PasswordA123!",
            "diet": "veg",
            "allergens": [],
            "city": "Bengaluru",
            "budget": 500,
        },
    )
    reg_b = await client.post(
        "/api/auth/register",
        json={
            "email": "userb@example.com",
            "password": "PasswordB123!",
            "diet": "nonveg",
            "allergens": [],
            "city": "Bengaluru",
        },
    )
    assert reg_a.status_code == 201 and reg_b.status_code == 201
    tok_a = reg_a.json()["token"]
    tok_b = reg_b.json()["token"]

    # Update all supported fields on A
    patch_ok = await client.patch(
        "/api/auth/me",
        headers={"Authorization": f"Bearer {tok_a}"},
        json={
            "default_address": "42 Indiranagar, Bengaluru",
            "city": "Mumbai",
            "diet": "jain",
            "allergens": ["Dairy", "soy"],
            "budget": 750,
        },
    )
    assert patch_ok.status_code == 200
    pa = patch_ok.json()
    assert pa["default_address"] == "42 Indiranagar, Bengaluru"
    assert pa["city"] == "Mumbai"
    assert pa["diet"] == "jain"
    assert pa["allergens"] == ["dairy", "soy"]
    assert pa["budget"] == 750

    # Omitting budget preserves 750; explicit budget: null clears it
    patch_omit = await client.patch(
        "/api/auth/me",
        headers={"Authorization": f"Bearer {tok_a}"},
        json={"city": "Bengaluru"},
    )
    assert patch_omit.status_code == 200
    assert patch_omit.json()["budget"] == 750

    patch_clear = await client.patch(
        "/api/auth/me",
        headers={"Authorization": f"Bearer {tok_a}"},
        json={"budget": None},
    )
    assert patch_clear.status_code == 200
    assert patch_clear.json()["budget"] is None

    # Invalid profile values rejected with 422
    for bad in (
        {"diet": "vegan"},
        {"diet": None},
        {"allergens": ["sesame"]},
        {"allergens": None},
        {"city": "   "},
        {"city": None},
        {"budget": 0},
    ):
        bad_resp = await client.patch(
            "/api/auth/me",
            headers={"Authorization": f"Bearer {tok_a}"},
            json=bad,
        )
        assert bad_resp.status_code == 422

    # Web-user cart isolation: A adds a veg dish, B's cart stays empty
    dish = (
        await test_session.execute(
            select(Dish)
            .join(Restaurant, Dish.restaurant_id == Restaurant.id)
            .where(
                Restaurant.city == "Bengaluru",
                Restaurant.is_open.is_(True),
                Dish.veg_type == "veg",
                Dish.jain_friendly.is_(True),
                ~Dish.allergens.contains(["dairy"]),
                ~Dish.allergens.contains(["soy"]),
            )
            .limit(1)
        )
    ).scalar_one()
    add_a = await client.post(
        "/api/cart/items",
        headers={"Authorization": f"Bearer {tok_a}"},
        json={"dish_id": dish.id, "quantity": 1},
    )
    assert add_a.status_code == 200
    assert len(add_a.json()["items"]) == 1

    cart_b = await client.get("/api/cart", headers={"Authorization": f"Bearer {tok_b}"})
    assert cart_b.status_code == 200
    assert cart_b.json()["items"] == []


@pytest.mark.asyncio
async def test_eval_token_allows_missing_header_when_secret_enforcement_disabled(
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When EVAL_REQUIRE_SECRET=false, POST /api/eval/token accepts requests without X-Eval-Secret."""
    monkeypatch.setenv("EVAL_REQUIRE_SECRET", "false")
    get_settings.cache_clear()
    try:
        resp = await client.post(
            "/api/eval/token",
            json={"diet": "veg", "allergens": [], "city": "Hyderabad", "budget": 500},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert list(body.keys()) == ["token"]
        assert isinstance(body["token"], str) and len(body["token"]) >= 32
    finally:
        get_settings.cache_clear()


@pytest.mark.asyncio
async def test_eval_token_enforces_x_eval_secret_when_enabled(
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When EVAL_REQUIRE_SECRET=true, missing/invalid X-Eval-Secret returns 401 and valid returns 200."""
    synthetic_secret = "synthetic-eval-secret-value"
    monkeypatch.setenv("EVAL_REQUIRE_SECRET", "true")
    monkeypatch.setenv("EVAL_API_SECRET", synthetic_secret)
    get_settings.cache_clear()
    payload = {"diet": "veg", "allergens": [], "city": "Hyderabad", "budget": 500}
    try:
        r_missing = await client.post("/api/eval/token", json=payload)
        assert r_missing.status_code == 401
        assert r_missing.json()["detail"] == "Invalid or missing evaluation secret"
        assert synthetic_secret not in r_missing.text

        r_wrong = await client.post(
            "/api/eval/token",
            json=payload,
            headers={"X-Eval-Secret": "wrong-secret"},
        )
        assert r_wrong.status_code == 401
        assert r_wrong.json()["detail"] == "Invalid or missing evaluation secret"
        assert synthetic_secret not in r_wrong.text

        r_valid = await client.post(
            "/api/eval/token",
            json=payload,
            headers={"X-Eval-Secret": synthetic_secret},
        )
        assert r_valid.status_code == 200
        body = r_valid.json()
        assert list(body.keys()) == ["token"]
        assert isinstance(body["token"], str) and len(body["token"]) >= 32
        assert synthetic_secret not in r_valid.text
    finally:
        get_settings.cache_clear()


