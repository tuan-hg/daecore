"""Build tests inherit the shared capacity fixture and own a temporary home."""
from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _residency_probe_and_home(tmp_path, monkeypatch):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    yield
