"""Shared fixtures for the index-build test suite.

The residency gate and the pipeline's sequential-residency path both probe live
VRAM/RAM, which on a real host shells out (nvidia-smi/pynvml) and yields a
host-dependent decision. Neither is what a build test means to exercise, so an
autouse fixture pins a roomy in-memory snapshot: fast, deterministic, and
host-independent. A roomy reading decides CORESIDENT, which is today's build
behavior (no session release/re-probe dance), so existing build tests are
unchanged. Tests that specifically exercise a residency mode override this probe
in-body (the later patch wins).

A per-test DAECORE_HOME under tmp keeps every build — and any residency profile
it writes — off the live `~/.daecore`.
"""
from __future__ import annotations

import pytest

from daecore.inference.accelerator import MemorySnapshot

# Large enough that decide() reads CORESIDENT with headroom to spare, and that a
# memory-derived cap never shrinks a tier cap in tests that don't pin it.
ROOMY_SNAPSHOT = MemorySnapshot(
    vram_total_mb=49152.0,
    vram_free_mb=40960.0,
    vram_source="test-roomy",
    ram_total_mb=65536.0,
    ram_available_mb=49152.0,
    ram_source="test-roomy",
)


@pytest.fixture(autouse=True)
def _residency_probe_and_home(tmp_path, monkeypatch):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    from daecore.retrieval.build import pipeline
    from daecore.retrieval.build import residency as build_residency

    monkeypatch.setattr(build_residency, "probe_memory_snapshot", lambda **_k: ROOMY_SNAPSHOT)
    monkeypatch.setattr(pipeline, "probe_memory_snapshot", lambda **_k: ROOMY_SNAPSHOT)
    yield
