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


@pytest.fixture
def store(tmp_path):
    """A canonical store under ``tmp_path``, opened with a fixed test key."""
    from daecore.memory.store import MemoryStore

    value = MemoryStore(store_config(tmp_path), encryption_key=b'C' * 32)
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


@pytest.fixture
def reclassify_apply_authority():
    """Run under the offline operation that applies a reclassification."""
    from tests._helpers.operation_authority import offline_store_operation

    with offline_store_operation('daecore.cli.memory.reclassify.apply'):
        yield
