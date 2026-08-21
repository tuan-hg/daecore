"""Shared fixtures for inference subsystem contract tests."""
from __future__ import annotations

import pytest


@pytest.fixture
def prepared_model_ownership(monkeypatch):
    """Make mocked role preparation carry a successful ownership boundary."""

    from daecore.inference.model import cache

    monkeypatch.setattr(cache, "record_runtime_lease", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(cache, "collect_model_cache", cache.CacheCollectionReport)
