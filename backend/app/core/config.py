"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from urllib.parse import urlparse

from pydantic import Field, ValidationInfo, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]
ENV_FILE = PROJECT_ROOT / ".env"


def _normalize_psycopg_url(url: str) -> str:
    """Ensure PostgreSQL URLs use the psycopg v3 dialect."""
    if url.startswith("postgresql://"):
        return url.replace("postgresql://", "postgresql+psycopg://", 1)
    return url


class Settings(BaseSettings):
    """Typed application settings with fail-fast validation for secrets and URLs."""

    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_ENV: str = "development"
    APP_HOST: str = "0.0.0.0"
    APP_PORT: int = 8000
    LOG_LEVEL: str = "INFO"

    DATABASE_URL: str = Field(...)
    TEST_DATABASE_URL: str | None = None

    JWT_SECRET_KEY: str = Field(...)
    JWT_ALGORITHM: str = "HS256"
    JWT_EXPIRE_MINUTES: int = 60
    EVAL_TOKEN_EXPIRE_HOURS: int = 24
    EVAL_API_SECRET: str = Field(...)
    EVAL_REQUIRE_SECRET: bool = False

    PREVIEW_EXPIRE_SECONDS: int = 300
    FLAT_DELIVERY_FEE: int = 30

    # Order lifecycle simulator (cumulative elapsed seconds from Order.created_at)
    ORDER_SIMULATOR_ENABLED: bool = True
    ORDER_ACCEPT_SECONDS: int = 15
    ORDER_PREPARE_SECONDS: int = 60
    ORDER_OUT_FOR_DELIVERY_SECONDS: int = 120
    ORDER_DELIVER_SECONDS: int = 180

    MCP_MOUNT_PATH: str = "/mcp"
    MCP_ALLOWED_HOSTS: list[str] = ["127.0.0.1:*", "localhost:*", "test", "testserver"]
    CORS_ORIGINS: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]
    DATASET_ZIP_PATH: str = "data/source/1797832421911-twiggy_genie_v1.zip"

    LLM_BASE_URL: str = "http://localhost:11434/v1"
    LLM_API_KEY: str = ""
    LLM_MODEL: str = "qwen2.5:3b"
    LLM_TIMEOUT_SECONDS: float = 180.0
    AGENT_MAX_TOOL_ROUNDS: int = 6
    AGENT_HISTORY_LIMIT: int = 20

    @field_validator("DATABASE_URL", "JWT_SECRET_KEY", "EVAL_API_SECRET")
    @classmethod
    def _reject_empty_or_placeholder(cls, value: str, info: ValidationInfo) -> str:
        """Fail fast on empty or CHANGE_ME placeholder values without exposing secrets."""
        cleaned = value.strip()
        if not cleaned or "CHANGE_ME" in cleaned.upper():
            raise ValueError(
                f"{info.field_name} must be configured with a non-placeholder value."
            )
        return cleaned

    @field_validator("TEST_DATABASE_URL")
    @classmethod
    def _validate_optional_test_db_url(cls, value: str | None) -> str | None:
        """Allow TEST_DATABASE_URL to be omitted outside tests, but reject placeholders."""
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        if "CHANGE_ME" in cleaned.upper():
            raise ValueError(
                "TEST_DATABASE_URL must be configured with a non-placeholder value."
            )
        return cleaned

    @model_validator(mode="after")
    def _validate_order_simulator_thresholds(self) -> "Settings":
        """Ensure lifecycle simulator thresholds are positive and strictly increasing."""
        thresholds = (
            ("ORDER_ACCEPT_SECONDS", self.ORDER_ACCEPT_SECONDS),
            ("ORDER_PREPARE_SECONDS", self.ORDER_PREPARE_SECONDS),
            ("ORDER_OUT_FOR_DELIVERY_SECONDS", self.ORDER_OUT_FOR_DELIVERY_SECONDS),
            ("ORDER_DELIVER_SECONDS", self.ORDER_DELIVER_SECONDS),
        )
        for name, value in thresholds:
            if value <= 0:
                raise ValueError(f"{name} must be positive (> 0), got {value}.")
        if not (
            self.ORDER_ACCEPT_SECONDS
            < self.ORDER_PREPARE_SECONDS
            < self.ORDER_OUT_FOR_DELIVERY_SECONDS
            < self.ORDER_DELIVER_SECONDS
        ):
            raise ValueError(
                "Order simulator thresholds must be strictly increasing: "
                "ORDER_ACCEPT_SECONDS < ORDER_PREPARE_SECONDS < "
                "ORDER_OUT_FOR_DELIVERY_SECONDS < ORDER_DELIVER_SECONDS."
            )
        if self.LLM_TIMEOUT_SECONDS <= 0:
            raise ValueError(
                f"LLM_TIMEOUT_SECONDS must be positive (> 0), got {self.LLM_TIMEOUT_SECONDS}."
            )
        if self.APP_ENV.strip().lower() == "production" and any(
            o.strip() == "*" for o in self.CORS_ORIGINS
        ):
            raise ValueError("CORS_ORIGINS must not contain '*' in production.")
        return self

    @property
    def async_database_url(self) -> str:
        """Return normalized development database URL."""
        return _normalize_psycopg_url(self.DATABASE_URL)

    @property
    def async_test_database_url(self) -> str:
        """Return normalized test database URL after verifying isolation."""
        if not self.TEST_DATABASE_URL or not self.TEST_DATABASE_URL.strip():
            raise ValueError(
                "TEST_DATABASE_URL must be configured to run tests or evaluations."
            )
        test_url = _normalize_psycopg_url(self.TEST_DATABASE_URL.strip())
        dev_url = self.async_database_url

        test_db = urlparse(test_url).path.lstrip("/")
        dev_db = urlparse(dev_url).path.lstrip("/")

        if not test_db or "test" not in test_db.lower():
            raise ValueError(
                f"TEST_DATABASE_URL must target a dedicated test database, got '{test_db}'."
            )
        if test_db == dev_db or test_url == dev_url:
            raise ValueError(
                "TEST_DATABASE_URL must not point to the same database as DATABASE_URL."
            )
        return test_url


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
