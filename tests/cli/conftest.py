"""Host-independent residency probe for build-driving CLI tests.

Several tests in this package drive a real global/absorb/reembed index build
in-process (``cmd_absorb``, ``cmd_refresh``, ``build_global_index`` with a fake
embedder). The build's residency gate probes live VRAM/RAM, which on a real
host shells out to nvidia-smi/pynvml and yields a host-dependent decision
(SEQUENTIAL on a roomy reading, OFFLINE_REQUIRED when the probe reads low or
unknown) -- none of which these tests mean to exercise. An autouse fixture pins
a roomy in-memory snapshot so the gate always decides CORESIDENT (today's
default build behavior, no session release/re-probe dance), making every
build-driving test in this package deterministic and host-independent.

This replicates ``tests/indexing/conftest.py``'s probe pin (same
``ROOMY_SNAPSHOT``, same two seams). It deliberately OMITS that fixture's
``DAECORE_HOME`` setenv: the root ``tests/conftest.py`` already isolates
HOME/DAECORE_HOME per test, and the CORESIDENT residency-profile write lands
under the test's own ``config.index_path`` parent, off the live ``~/.daecore``.

Residency-specific tests here fake their own seams (they patch the build to
raise or inject a decision, and never touch the probe -- see
``test_refresh_residency.py``), so this pin is inert for them; where a test
pins its own snapshot in-body, the later patch wins.
"""
from __future__ import annotations

import pytest

from daecore.inference.accelerator import MemorySnapshot

# Large enough that decide() reads CORESIDENT with headroom to spare, and that a
# free-derived cap never shrinks a tier cap in tests that don't pin it. Mirrors
# tests/indexing/conftest.py's ROOMY_SNAPSHOT exactly.
ROOMY_SNAPSHOT = MemorySnapshot(
    vram_total_mb=49152.0,
    vram_free_mb=40960.0,
    vram_source="test-roomy",
    ram_total_mb=65536.0,
    ram_available_mb=49152.0,
    ram_source="test-roomy",
)


@pytest.fixture(scope="module")
def routes():
    """Default-help command census, isolated from the caller's environment."""
    import os

    from daecore.cli.parser import build_parser
    from daecore.cli.parser.surface import command_routes

    prior = os.environ.pop("DAECORE_SHOW_DEV", None)
    try:
        return command_routes(build_parser())
    finally:
        if prior is not None:
            os.environ["DAECORE_SHOW_DEV"] = prior


@pytest.fixture(autouse=True)
def _pin_roomy_residency_probe(monkeypatch):
    """Pin the build residency probe to a roomy snapshot (host-independent)."""
    from daecore.retrieval import indexer
    from daecore.retrieval.build import pipeline

    monkeypatch.setattr(indexer, "probe_memory_snapshot", lambda **_k: ROOMY_SNAPSHOT)
    monkeypatch.setattr(pipeline, "probe_memory_snapshot", lambda **_k: ROOMY_SNAPSHOT)
    yield
