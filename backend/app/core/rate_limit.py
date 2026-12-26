"""In-memory sliding-window rate limiter for login brute-force protection."""

import asyncio
import hashlib
import math
import time
from collections import deque
from collections.abc import Callable


def _hash_identifier(value: str) -> str:
    """Return a non-reversible SHA-256 prefix for rate-limit bucket keys."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:32]


class LoginRateLimiter:
    """Sliding-window per-IP and per-hashed-account rate limiter for failed logins."""

    def __init__(
        self,
        *,
        max_account_attempts: int = 5,
        max_ip_attempts: int = 15,
        window_seconds: int = 300,
        max_buckets: int = 10_000,
        time_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.max_account_attempts = max_account_attempts
        self.max_ip_attempts = max_ip_attempts
        self.window_seconds = window_seconds
        self.max_buckets = max_buckets
        self._time_fn = time_fn
        self._lock = asyncio.Lock()
        self._buckets: dict[str, deque[float]] = {}

    def _prune_bucket(self, key: str, now: float) -> deque[float]:
        cutoff = now - self.window_seconds
        dq = self._buckets.get(key)
        if dq is None:
            return deque()
        while dq and dq[0] <= cutoff:
            dq.popleft()
        if not dq:
            self._buckets.pop(key, None)
        return dq

    def _append_failure(self, key: str, now: float) -> None:
        dq = self._prune_bucket(key, now)
        if key not in self._buckets and len(self._buckets) >= self.max_buckets:
            # Evict oldest bucket to keep memory bounded under high-cardinality attacks.
            oldest_key = next(iter(self._buckets))
            self._buckets.pop(oldest_key, None)
        dq.append(now)
        self._buckets[key] = dq

    @staticmethod
    def _account_key(email: str) -> str:
        return f"acct:{_hash_identifier(email.strip().lower())}"

    @staticmethod
    def _ip_key(ip: str) -> str:
        return f"ip:{_hash_identifier(ip.strip() or 'unknown')}"

    async def check_allowed(self, *, ip: str, email: str) -> int:
        """Return 0 if allowed, or Retry-After seconds (>= 1) if rate-limited."""
        now = self._time_fn()
        acct_key = self._account_key(email)
        ip_key = self._ip_key(ip)
        async with self._lock:
            acct_dq = self._prune_bucket(acct_key, now)
            ip_dq = self._prune_bucket(ip_key, now)

            retry_after = 0
            if len(acct_dq) >= self.max_account_attempts:
                remaining = (acct_dq[0] + self.window_seconds) - now
                retry_after = max(retry_after, math.ceil(remaining))
            if len(ip_dq) >= self.max_ip_attempts:
                remaining = (ip_dq[0] + self.window_seconds) - now
                retry_after = max(retry_after, math.ceil(remaining))
            return max(0, retry_after)

    async def record_failure(self, *, ip: str, email: str) -> None:
        """Record a failed login attempt for both the client IP and hashed email."""
        now = self._time_fn()
        acct_key = self._account_key(email)
        ip_key = self._ip_key(ip)
        async with self._lock:
            self._append_failure(acct_key, now)
            self._append_failure(ip_key, now)

    async def clear_account(self, *, email: str) -> None:
        """Reset failure tracking for an account after a successful login."""
        acct_key = self._account_key(email)
        async with self._lock:
            self._buckets.pop(acct_key, None)

    async def reset(self) -> None:
        """Clear all tracked rate-limit buckets (intended for testing)."""
        async with self._lock:
            self._buckets.clear()


_DEFAULT_LOGIN_RATE_LIMITER = LoginRateLimiter()


def get_login_rate_limiter() -> LoginRateLimiter:
    """FastAPI dependency returning the process-wide login rate limiter."""
    return _DEFAULT_LOGIN_RATE_LIMITER
