"""Server-wide cleanup for the process-global lifecycle latch."""
from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _clear_lifecycle_stopping_latch():
    """Unlatch the module-global shutdown flag after every test.

    ``_stop_file_watchers`` sets ``_state._lifecycle_stopping`` — a
    ``threading.Event`` monkeypatch cannot restore — and only a daemon
    transport start clears it. A test exercising shutdown would otherwise
    leave every later watcher/queue test silently running the
    shutting-down path, an order-dependent breakage the default
    alphabetical collection happens to hide.
    """
    from daecore.server import _state

    yield
    _state._lifecycle_stopping.clear()
