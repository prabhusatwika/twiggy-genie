"""FastAPI authentication dependencies resolving user identity from Bearer tokens."""

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db
from app.models.user import ApiToken, User
from app.services.auth_service import authenticate_bearer_token

_bearer_scheme = HTTPBearer(auto_error=False)
_UNAUTHORIZED_DETAIL = "Invalid or expired authentication token"


def _unauthorized() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=_UNAUTHORIZED_DETAIL,
        headers={"WWW-Authenticate": "Bearer"},
    )


async def get_current_auth_context(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    db: AsyncSession = Depends(get_db),
) -> tuple[User, ApiToken]:
    """Authenticate Bearer token and return (User, ApiToken) or raise generic 401."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise _unauthorized()

    raw_token = credentials.credentials.strip()
    auth_result = await authenticate_bearer_token(db, raw_token)
    if auth_result is None:
        raise _unauthorized()
    return auth_result


async def get_current_user(
    auth_ctx: tuple[User, ApiToken] = Depends(get_current_auth_context),
) -> User:
    """Return the authenticated User resolved from the Bearer token."""
    return auth_ctx[0]


async def get_current_user_with_token(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    db: AsyncSession = Depends(get_db),
) -> tuple[User, str]:
    """Authenticate Bearer token and return (User, raw_bearer_token) or raise 401."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise _unauthorized()

    raw_token = credentials.credentials.strip()
    auth_result = await authenticate_bearer_token(db, raw_token)
    if auth_result is None:
        raise _unauthorized()
    return auth_result[0], raw_token
