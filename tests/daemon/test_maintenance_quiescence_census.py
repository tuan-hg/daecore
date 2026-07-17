"""Static census for daemon-owned mutation that must quiesce before shutdown.

Request-scoped mutation is covered by the transport admission drain. This
census covers autonomous work that can outlive a request or start without one.
"""

from __future__ import annotations

import inspect
from pathlib import Path

from daecore.server import lifecycle

ROOT = Path(__file__).resolve().parents[2]

_MUTATION_UNITS = {
    "src/daecore/cli/daemon_commands.py": {
        'background_mutation_unit("daemon-scheduler")',
        'background_mutation_unit("package-convergence")',
        'background_mutation_unit("archon-reconcilers")',
        'background_mutation_unit("archon-bus-drain")',
    },
    "src/daecore/server/lifecycle.py": {
        'background_mutation_unit("automatic-index-build")',
    },
    "src/daecore/server/tool_runtime.py": {
        'background_mutation_unit("due-forget-sweep")',
    },
    "src/daecore/server/watcher.py": {
        'background_mutation_unit("live-reindex-watcher")',
    },
    "src/daecore/store/outbox.py": {
        'background_mutation_unit("projection-outbox")',
    },
}


def test_every_autonomous_mutation_lane_has_one_named_quiescence_unit():
    for relative_path, required_calls in _MUTATION_UNITS.items():
        source = (ROOT / relative_path).read_text(encoding="utf-8")
        for call in required_calls:
            assert source.count(call) == 1, f"{relative_path} must contain exactly one {call}"


def test_both_automatic_index_build_workers_use_the_guarded_runner():
    for worker in (
        lifecycle._background_rebuild_worker,
        lifecycle._background_first_build,
    ):
        assert "_run_automatic_index_build()" in inspect.getsource(worker)


def test_maintenance_quiescence_route_remains_registered():
    source = (ROOT / "src/daecore/server/transport.py").read_text(encoding="utf-8")
    assert source.count("'/admin/maintenance/quiesce'") == 1
    assert "quiescence.request_quiescence(" in source
    assert "quiescence.wait_for_quiescence(" in source
    assert source.index("maintenance = await maintenance_cache.get()") < source.index(
        "controller.is_accepting_requests()"
    )
