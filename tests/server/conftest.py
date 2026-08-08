"""Directory-wide seams for build-driving server tests.

One seam lives here: the host-independent residency probe (below). The
abandoned-index-writer quiesce that used to sit at the bottom of this file is
suite-wide now — machinery in ``tests/_server_test_helpers.py``, applied by an
autouse fixture in the root ``tests/conftest.py`` ordered before environment
restoration.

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
