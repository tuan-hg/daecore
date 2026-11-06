"""One module owns the memory projection outbox."""
from __future__ import annotations

import importlib.util

from tests.architecture import _census


def test_memory_owns_the_only_projection_outbox_module() -> None:
    owners = {
        path.relative_to(_census.SRC).as_posix()
        for path in _census.SRC.rglob('*projection*outbox*.py')
    }
    assert owners == {'memory/projection_outbox.py'}
    assert importlib.util.find_spec('daecore.memory.projection_outbox') is not None
