"""Authentication service for evaluation users, web users, and bearer tokens."""

import uuid
from datetime import UTC, datetime, timedelta

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import joinedload

from app.core.security import (
    generate_opaque_token,
    hash_password,
    hash_token,
    verify_password,
)
from app.models.user import ApiToken, User
from app.schemas.auth import (
    EvalTokenRequest,
    LoginRequest,
    RegisterRequest,
    UpdateProfileRequest,
)


class DuplicateEmailError(Exception):
    """Raised when registering with an email that already exists."""


class AccountNotFoundError(Exception):
    """Raised when no web account exists for the provided email."""


class InvalidCredentialsError(Exception):
    """Raised when login password is invalid or credentials cannot authenticate."""


def _create_bearer_token_row(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    expire_hours: int,
) -> str:
    """Create and stage a hashed ApiToken row, returning the raw token once."""
    now = datetime.now(UTC)
    raw_token = generate_opaque_token()
    api_token = ApiToken(
        user_id=user_id,
        token_hash=hash_token(raw_token),
        expires_at=now + timedelta(hours=expire_hours),
    )
    session.add(api_token)
    return raw_token


async def create_eval_user_and_token(
    session: AsyncSession,
    payload: EvalTokenRequest,
    *,
    expire_hours: int,
) -> str:
    """Create an isolated evaluation user and a hashed bearer token, returning raw token once."""
    user = User(
        is_eval=True,
        email=None,
        password_hash=None,
        diet=payload.diet.value,
        allergens=payload.allergens,
        city=payload.city,
        budget=payload.budget,
    )
    session.add(user)
    await session.flush()

    raw_token = _create_bearer_token_row(session, user_id=user.id, expire_hours=expire_hours)
    await session.commit()
    return raw_token


async def register_web_user(
    session: AsyncSession,
    payload: RegisterRequest,
    *,
    expire_hours: int,
) -> tuple[User, str]:
    """Register a normal web user (is_eval=False) and issue a fresh bearer token."""
    normalized_email = payload.email.strip().lower()
    existing = (
        await session.execute(select(User.id).where(User.email == normalized_email))
    ).scalar_one_or_none()
    if existing is not None:
        raise DuplicateEmailError("An account with this email already exists.")

    user = User(
        is_eval=False,
        email=normalized_email,
        full_name=payload.full_name,
        password_hash=hash_password(payload.password),
        diet=payload.diet.value,
        allergens=payload.allergens,
        city=payload.city,
        budget=payload.budget,
        default_address=payload.default_address,
    )
    session.add(user)
    try:
        await session.flush()
    except IntegrityError as exc:
        await session.rollback()
        raise DuplicateEmailError("An account with this email already exists.") from exc

    raw_token = _create_bearer_token_row(session, user_id=user.id, expire_hours=expire_hours)
    await session.commit()
    await session.refresh(user)
    return user, raw_token


async def login_web_user(
    session: AsyncSession,
    payload: LoginRequest,
    *,
    expire_hours: int,
) -> tuple[User, str]:
    """Authenticate a web user by email and password and issue a fresh bearer token."""
    normalized_email = payload.email.strip().lower()
    user = (
        await session.execute(
            select(User).where(User.email == normalized_email, User.is_eval.is_(False))
        )
    ).scalar_one_or_none()

    if user is None:
        raise AccountNotFoundError(
            "No account found with this email. Please create an account first."
        )

    if not user.password_hash or not verify_password(payload.password, user.password_hash):
        raise InvalidCredentialsError("Incorrect password. Please try again.")

    raw_token = _create_bearer_token_row(session, user_id=user.id, expire_hours=expire_hours)
    await session.commit()
    return user, raw_token


async def update_user_profile(
    session: AsyncSession,
    user: User,
    payload: UpdateProfileRequest,
) -> User:
    """Update allowed profile fields on the authenticated user using model_fields_set."""
    fields_set = payload.model_fields_set
    if "full_name" in fields_set:
        if payload.full_name is None:
            raise ValueError("full_name cannot be null.")
        user.full_name = payload.full_name
    if "diet" in fields_set:
        if payload.diet is None:
            raise ValueError("diet cannot be null.")
        user.diet = payload.diet.value
    if "allergens" in fields_set:
        if payload.allergens is None:
            raise ValueError("allergens cannot be null.")
        user.allergens = payload.allergens
    if "city" in fields_set:
        if payload.city is None:
            raise ValueError("city cannot be null.")
        user.city = payload.city
    if "budget" in fields_set:
        user.budget = payload.budget
    if "default_address" in fields_set:
        user.default_address = payload.default_address

    await session.commit()
    await session.refresh(user)
    return user


async def authenticate_bearer_token(
    session: AsyncSession,
    raw_token: str,
) -> tuple[User, ApiToken] | None:
    """Resolve (User, ApiToken) from an active, non-expired, non-revoked bearer token."""
    if not raw_token:
        return None

    now = datetime.now(UTC)
    token_hash = hash_token(raw_token)
    stmt = (
        select(ApiToken)
        .options(joinedload(ApiToken.user))
        .where(
            ApiToken.token_hash == token_hash,
            ApiToken.revoked_at.is_(None),
            ApiToken.expires_at > now,
        )
    )
    api_token = (await session.execute(stmt)).scalar_one_or_none()
    if api_token is None or api_token.user is None:
        return None
    return api_token.user, api_token


async def revoke_api_token(session: AsyncSession, api_token: ApiToken) -> None:
    """Mark an API token as revoked at the current UTC timestamp."""
    api_token.revoked_at = datetime.now(UTC)
    await session.commit()
