"""Authentication and user profile schemas."""

import re
import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.core.constants import ALLOWED_ALLERGENS, DietProfile

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _normalize_allergens_list(value: list[str]) -> list[str]:
    """Validate, lowercase, and deduplicate allergen names."""
    normalized: list[str] = []
    seen: set[str] = set()
    for item in value:
        cleaned = item.strip().lower()
        if cleaned not in ALLOWED_ALLERGENS:
            raise ValueError(
                f"Unsupported allergen '{item}'. Allowed: {sorted(ALLOWED_ALLERGENS)}"
            )
        if cleaned not in seen:
            seen.add(cleaned)
            normalized.append(cleaned)
    return normalized


def _normalize_email(value: str) -> str:
    """Normalize and validate an email address."""
    cleaned = value.strip().lower()
    if not cleaned or len(cleaned) > 255 or not _EMAIL_RE.match(cleaned):
        raise ValueError("Invalid email address.")
    return cleaned


def _normalize_full_name(value: str) -> str:
    """Trim and normalize whitespace in a user's full name."""
    cleaned = " ".join(value.strip().split())
    if not cleaned:
        raise ValueError("full_name must not be empty.")
    if len(cleaned) > 120:
        raise ValueError("full_name must be at most 120 characters.")
    return cleaned


class EvalTokenRequest(BaseModel):
    """Request payload for POST /api/eval/token."""

    diet: DietProfile
    allergens: list[str] = Field(default_factory=list)
    city: str = Field(..., min_length=1, max_length=100)
    budget: int | None = Field(default=None, gt=0)

    @field_validator("city")
    @classmethod
    def _clean_city(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("city must not be empty.")
        return cleaned

    @field_validator("allergens")
    @classmethod
    def _validate_allergens(cls, value: list[str]) -> list[str]:
        return _normalize_allergens_list(value)


class EvalTokenResponse(BaseModel):
    """Exact response contract for POST /api/eval/token."""

    token: str


class RegisterRequest(BaseModel):
    """Request payload for POST /api/auth/register."""

    full_name: str = Field(..., min_length=1, max_length=120)
    email: str = Field(..., min_length=3, max_length=255)
    password: str = Field(..., min_length=8, max_length=128)
    diet: DietProfile = DietProfile.VEG
    allergens: list[str] = Field(default_factory=list)
    city: str = Field(..., min_length=1, max_length=100)
    budget: int | None = Field(default=None, gt=0)
    default_address: str | None = Field(default=None, max_length=500)

    @field_validator("full_name")
    @classmethod
    def _clean_full_name(cls, value: str) -> str:
        return _normalize_full_name(value)

    @field_validator("email")
    @classmethod
    def _clean_email(cls, value: str) -> str:
        return _normalize_email(value)

    @field_validator("city")
    @classmethod
    def _clean_city(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("city must not be empty.")
        return cleaned

    @field_validator("allergens")
    @classmethod
    def _validate_allergens(cls, value: list[str]) -> list[str]:
        return _normalize_allergens_list(value)

    @field_validator("default_address")
    @classmethod
    def _clean_address(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class LoginRequest(BaseModel):
    """Request payload for POST /api/auth/login."""

    email: str = Field(..., min_length=3, max_length=255)
    password: str = Field(..., min_length=1, max_length=128)

    @field_validator("email")
    @classmethod
    def _clean_email(cls, value: str) -> str:
        return _normalize_email(value)


class UserProfileResponse(BaseModel):
    """Safe user profile response excluding credentials and token hashes."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    is_eval: bool
    full_name: str | None = None
    diet: DietProfile
    allergens: list[str]
    city: str
    budget: int | None
    default_address: str | None
    created_at: datetime


class AuthSessionResponse(BaseModel):
    """Response payload for web registration and login."""

    token: str
    user: UserProfileResponse


class UpdateProfileRequest(BaseModel):
    """Partial update payload for PATCH /api/auth/me."""

    full_name: str | None = Field(default=None, min_length=1, max_length=120)
    diet: DietProfile | None = None
    allergens: list[str] | None = None
    city: str | None = Field(default=None, min_length=1, max_length=100)
    budget: int | None = Field(default=None, gt=0)
    default_address: str | None = Field(default=None, max_length=500)

    @field_validator("full_name")
    @classmethod
    def _clean_full_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _normalize_full_name(value)

    @field_validator("city")
    @classmethod
    def _clean_city(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("city must not be empty.")
        return cleaned

    @field_validator("allergens")
    @classmethod
    def _validate_allergens(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        return _normalize_allergens_list(value)

    @field_validator("default_address")
    @classmethod
    def _clean_address(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class TokenRevokeResponse(BaseModel):
    """Response confirming token revocation."""

    revoked: bool
