"""Shared fixtures for the build-state tests."""
from __future__ import annotations

import sqlite3

import pytest


@pytest.fixture
def conn() -> sqlite3.Connection:
    """An in-memory database whose rows read by column name."""
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    try:
        yield db
    finally:
        db.close()
