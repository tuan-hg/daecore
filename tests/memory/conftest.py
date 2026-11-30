"""Dir-boundary isolation for memory tests.

Any memory code that resolves ``DAECORE_HOME`` (e.g. the forget protocol's
``_daecore_home()`` / ``default_home()`` fallback) will touch the live
``~/.daecore`` install if the env var is absent. One missing redirect in a
per-test fixture is enough to corrupt the real home. This autouse fixture
redirects every memory test at the directory boundary and asserts the
redirect took hold, so the failure surfaces as a test error rather than
as live-state damage.
"""
from __future__ import annotations

from datetime import datetime

import pytest

from tests._helpers.memory_store import store_config


@pytest.fixture(autouse=True)
def _isolate_daecore_home(checked_daecore_home):
    return checked_daecore_home


@pytest.fixture(autouse=True)
def _offline_passage_geometry(offline_passage_geometry):
    """Keep offline memory tests off model staging; packing tests override this with real tokenizers."""
    return offline_passage_geometry


@pytest.fixture
def store(tmp_path):
    """A canonical store and its governed exclusion key under ``tmp_path``."""
    from daecore.memory.store import MemoryStore

    value = MemoryStore(store_config(tmp_path))
    try:
        yield value
    finally:
        value.close()


@pytest.fixture
def frozen_forget_clock(request, monkeypatch):
    """Freeze the forget protocol's clock at the requesting module's ``_NOW``."""
    now = request.module._NOW

    class FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            frozen = now.astimezone(tz)
            return frozen if tz is not None else frozen.replace(tzinfo=None)

    monkeypatch.setattr('daecore.memory.forget.datetime', FrozenDateTime)

    def set_time(value):
        nonlocal now
        now = value

    return set_time
