"""Pytest configuration for Twiggy Genie backend tests."""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = PROJECT_ROOT / "backend"
for p in (str(PROJECT_ROOT), str(BACKEND_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from app.db.session import configure_windows_event_loop


def pytest_configure(config: pytest.Config) -> None:
    """Configure SelectorEventLoop on Windows before pytest-asyncio creates a loop."""
    configure_windows_event_loop()
