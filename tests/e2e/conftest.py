"""Host-independent residency probe for build-driving end-to-end tests.

The N=1 workspace-collapse drills run real ``cmd_absorb`` / ``cmd_refresh``
builds in-process. The build's residency gate probes live VRAM/RAM, which on a
real host shells out to nvidia-smi/pynvml and yields a host-dependent decision
(SEQUENTIAL on a roomy reading, OFFLINE_REQUIRED when the probe reads low or
unknown) -- not what these end-to-end assertions mean to exercise. An autouse
fixture pins a roomy in-memory snapshot so the gate always decides CORESIDENT
(today's default build behavior), making the build drills deterministic and
host-independent.

This replicates ``tests/indexing/conftest.py``'s probe pin (same
``ROOMY_SNAPSHOT``, same two seams). It deliberately OMITS that fixture's
``DAECORE_HOME`` setenv: the root ``tests/conftest.py`` already isolates
HOME/DAECORE_HOME per test, and the CORESIDENT residency-profile write lands
under the test's own ``config.index_path`` parent, off the live ``~/.daecore``.
"""
from __future__ import annotations

import pytest

from daecore.inference.accelerator import MemorySnapshot

# Large enough that decide() reads CORESIDENT with headroom to spare. Mirrors
# tests/indexing/conftest.py's ROOMY_SNAPSHOT exactly.
ROOMY_SNAPSHOT = MemorySnapshot(
    vram_total_mb=49152.0,
    vram_free_mb=40960.0,
    vram_source="test-roomy",
    ram_total_mb=65536.0,
    ram_available_mb=49152.0,
    ram_source="test-roomy",
)


@pytest.fixture(autouse=True)
def _pin_roomy_residency_probe(monkeypatch):
    """Pin the build residency probe to a roomy snapshot (host-independent)."""
    from daecore.retrieval import indexer
    from daecore.retrieval.build import pipeline

    monkeypatch.setattr(indexer, "probe_memory_snapshot", lambda **_k: ROOMY_SNAPSHOT)
    monkeypatch.setattr(pipeline, "probe_memory_snapshot", lambda **_k: ROOMY_SNAPSHOT)
    yield
