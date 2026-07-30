"""Directory-wide seams for build-driving server tests.

Two of them: a host-independent residency probe (below) and a quiesce point for
abandoned index writers (at the bottom of this file) -- background threads that
keep publishing generations after the call that started them has returned.

Facet-routing coverage drives a real ``build_global_index`` (with a fake
embedder) in-process, and the daemon guard tests drive
``_background_rebuild_and_swap`` with a stubbed build kernel. Both paths consult
a residency decision that probes live VRAM/RAM, which on a real host shells out
to nvidia-smi/pynvml and yields a host-dependent verdict (CORESIDENT on a roomy
reading, OFFLINE_REQUIRED when the probe reads low or unknown) -- not what the
server assertions mean to exercise. An autouse fixture pins a roomy in-memory
snapshot so the decision is deterministic and host-independent.

Three seams, because two independent decisions probe through two different
module-level imports:

- ``retrieval.indexer`` / ``retrieval.build.pipeline`` -- the build kernel's own
  residency gate, mirroring ``tests/indexing/conftest.py``.
- ``operations.resource_posture`` -- the daemon's PRE-BUILD decision
  (``decide_daemon_build_residency`` -> ``_decide_for_build_class``), which
  binds ``probe_memory_snapshot`` in its own namespace and is therefore NOT
  covered by the two kernel-side pins. ``_background_rebuild_and_swap`` defers
  and returns early on OFFLINE_REQUIRED, so without this seam a constrained host
  never reaches the build at all and every guard behind it goes unexercised.

``DAECORE_RESIDENCY`` is cleared rather than set: a forced mode is honored
verbatim and would bypass the memory legs entirely, masking the real ``decide()``
this pin means to run on roomy inputs.

The fixture deliberately OMITS ``tests/indexing/conftest.py``'s ``DAECORE_HOME``
setenv: the root ``tests/conftest.py`` already isolates HOME/DAECORE_HOME per
test, so both the residency-profile write (under the test's own
``config.index_path`` parent) and the daemon's durable residency-skip record
(under the isolated ``home()/state``) land off the live ``~/.daecore``.

The residency lifecycle tests here fake their own seams -- they patch
``decide_daemon_build_residency`` wholesale, or drive the leased kernel directly
(see ``test_lifecycle_residency.py``) -- so neither the probe nor the override is
read and this pin stays inert for them.
"""
from __future__ import annotations

import threading
import weakref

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
    """Pin every residency probe seam to a roomy snapshot (host-independent)."""
    from daecore.operations import resource_posture
    from daecore.retrieval import indexer
    from daecore.retrieval.build import pipeline

    # A forced mode would mask decide(); clear it so the real decision runs.
    monkeypatch.delenv("DAECORE_RESIDENCY", raising=False)
    monkeypatch.setattr(indexer, "probe_memory_snapshot", lambda **_k: ROOMY_SNAPSHOT)
    monkeypatch.setattr(pipeline, "probe_memory_snapshot", lambda **_k: ROOMY_SNAPSHOT)
    monkeypatch.setattr(
        resource_posture, "probe_memory_snapshot", lambda **_k: ROOMY_SNAPSHOT,
    )
    yield


# Threads that keep writing to the index AFTER the call that started them has
# returned, and that no production caller ever joins:
#
# - ``daecore-mcp-*`` -- ``mcp_tool_guard`` runs every tool body on a
#   one-worker ``ThreadPoolExecutor`` under a deadline. On expiry it raises
#   ``McpError`` to the caller and walks away: ``future.cancel()`` cannot stop
#   a future that is already running, and ``executor.shutdown(wait=False)``
#   does not wait. The worker keeps going -- for ``refresh_archive`` that means
#   a full index build that publishes a generation (pointer + activation
#   marker) minutes later, under the environment of a test that finished long
#   ago. In production that is deliberate daemon containment; in one test
#   process it is cross-test corruption.
# - ``daecore-first-build`` / ``daecore-rebuild`` -- daemon threads spawned by
#   ``_get_searcher``/warmup that run the same publishing build kernel and are
#   likewise never joined.
#
# Quiescing on both sides of every test means an abandoned writer is charged to
# the test that abandoned it instead of landing inside a later test's
# assertions. Each thread is waited on at most once, so a genuinely wedged
# worker costs the budget once rather than once per remaining test; when
# nothing is alive (the normal case) this is a bare ``enumerate()`` scan.
#
# Deliberately clock-free. ``Thread.join`` uses the ``time.monotonic`` that
# ``threading`` bound at import, whereas reading the clock here would go
# through whatever ``time.monotonic`` currently is -- and
# ``test_launcher_spawn_budget.py`` patches that module attribute
# process-wide with a finite iterator, so a bare ``time.monotonic()`` in this
# teardown raises StopIteration into an unrelated test.
_ABANDONED_INDEX_WRITER_PREFIXES = (
    'daecore-mcp-',
    'daecore-first-build',
    'daecore-rebuild',
)
_ABANDONED_JOIN_BUDGET_SEC = 60.0
_already_awaited: weakref.WeakSet = weakref.WeakSet()


def _quiesce_abandoned_index_writers() -> None:
    for thread in threading.enumerate():
        if not thread.name.startswith(_ABANDONED_INDEX_WRITER_PREFIXES):
            continue
        if thread in _already_awaited or not thread.is_alive():
            continue
        _already_awaited.add(thread)
        thread.join(timeout=_ABANDONED_JOIN_BUDGET_SEC)


@pytest.fixture(autouse=True)
def _no_abandoned_index_writers():
    """Never let an abandoned index writer run inside another test's window."""
    _quiesce_abandoned_index_writers()
    yield
    _quiesce_abandoned_index_writers()
