"""Authentication routes for evaluation tokens and Bearer session inspection."""

import hmac

from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_auth_context, get_current_user
from app.core.config import get_settings
from app.core.rate_limit import LoginRateLimiter, get_login_rate_limiter
from app.db.session import get_db
from app.models.user import ApiToken, User
from app.schemas.auth import (
    AuthSessionResponse,
    EvalTokenRequest,
    EvalTokenResponse,
    LoginRequest,
    RegisterRequest,
    TokenRevokeResponse,
    UpdateProfileRequest,
    UserProfileResponse,
)
from app.services.auth_service import (
    AccountNotFoundError,
    DuplicateEmailError,
    InvalidCredentialsError,
    create_eval_user_and_token,
    login_web_user,
    register_web_user,
    revoke_api_token,
    update_user_profile,
)

router = APIRouter(prefix="/api", tags=["auth"])


@router.post("/eval/token", response_model=EvalTokenResponse, status_code=status.HTTP_200_OK)
async def issue_eval_token(
    payload: EvalTokenRequest,
    db: AsyncSession = Depends(get_db),
    x_eval_secret: str | None = Header(default=None, alias="X-Eval-Secret"),
) -> EvalTokenResponse:
    """Provision an isolated evaluation user and return a single-display Bearer token."""
    settings = get_settings()
    if settings.EVAL_REQUIRE_SECRET:
        if not x_eval_secret or not hmac.compare_digest(
            x_eval_secret, settings.EVAL_API_SECRET
        ):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing evaluation secret",
            )

    raw_token = await create_eval_user_and_token(
        db,
        payload,
        expire_hours=settings.EVAL_TOKEN_EXPIRE_HOURS,
    )
    return EvalTokenResponse(token=raw_token)


@router.post(
    "/auth/register",
    response_model=AuthSessionResponse,
    status_code=status.HTTP_201_CREATED,
)
async def register_user(
    payload: RegisterRequest,
    db: AsyncSession = Depends(get_db),
) -> AuthSessionResponse:
    """Register a normal web user and return a single-display Bearer token."""
    settings = get_settings()
    try:
        user, raw_token = await register_web_user(
            db,
            payload,
            expire_hours=settings.EVAL_TOKEN_EXPIRE_HOURS,
        )
    except DuplicateEmailError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    return AuthSessionResponse(
        token=raw_token,
        user=UserProfileResponse.model_validate(user),
    )


def _extract_client_ip(request: Request) -> str:
    """Resolve client IP behind reverse proxies (e.g. Render) or direct connections."""
    forwarded_for = request.headers.get("x-forwarded-for", "").strip()
    if forwarded_for:
        first_ip = forwarded_for.split(",")[0].strip()
        if first_ip:
            return first_ip
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


@router.post(
    "/auth/login",
    response_model=AuthSessionResponse,
    status_code=status.HTTP_200_OK,
)
async def login_user(
    payload: LoginRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
    limiter: LoginRateLimiter = Depends(get_login_rate_limiter),
) -> AuthSessionResponse:
    """Authenticate a normal web user and issue a fresh Bearer token."""
    settings = get_settings()
    client_ip = _extract_client_ip(request)
    retry_after = await limiter.check_allowed(ip=client_ip, email=payload.email)
    if retry_after > 0:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many login attempts. Please try again later.",
            headers={"Retry-After": str(retry_after)},
        )

    try:
        user, raw_token = await login_web_user(
            db,
            payload,
            expire_hours=settings.EVAL_TOKEN_EXPIRE_HOURS,
        )
    except AccountNotFoundError as exc:
        await limiter.record_failure(ip=client_ip, email=payload.email)
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except InvalidCredentialsError as exc:
        await limiter.record_failure(ip=client_ip, email=payload.email)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    await limiter.clear_account(email=payload.email)
    return AuthSessionResponse(
        token=raw_token,
        user=UserProfileResponse.model_validate(user),
    )


@router.get("/auth/me", response_model=UserProfileResponse)
async def read_current_user(
    current_user: User = Depends(get_current_user),
) -> UserProfileResponse:
    """Return the authenticated user's safe profile information."""
    return UserProfileResponse.model_validate(current_user)


@router.patch("/auth/me", response_model=UserProfileResponse)
async def patch_current_user(
    payload: UpdateProfileRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> UserProfileResponse:
    """Update allowed profile preferences on the authenticated user."""
    try:
        updated = await update_user_profile(db, current_user, payload)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    return UserProfileResponse.model_validate(updated)


@router.post("/auth/revoke", response_model=TokenRevokeResponse)
async def revoke_current_token(
    auth_ctx: tuple[User, ApiToken] = Depends(get_current_auth_context),
    db: AsyncSession = Depends(get_db),
) -> TokenRevokeResponse:
    """Revoke the currently presented Bearer token."""
    _, api_token = auth_ctx
    await revoke_api_token(db, api_token)
    return TokenRevokeResponse(revoked=True)
