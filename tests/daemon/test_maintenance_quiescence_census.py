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
    # A directory key spans every module in the package: the loops live in
    # services.py, but the exactly-one contract must also catch a duplicate
    # registration added in a sibling module.
    "src/daecore/cli/daemon_commands": {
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
        'background_mutation_unit("mcp-tool-execution")',
    },
    "src/daecore/server/transport.py": {
        'background_mutation_unit("due-forget-sweep")',
    },
    "src/daecore/server/watcher.py": {
        'background_mutation_unit("live-reindex-watcher")',
        'background_mutation_unit("native-memory-sync")',
    },
    "src/daecore/store/outbox.py": {
        'background_mutation_unit("projection-outbox")',
    },
}


def test_every_autonomous_mutation_lane_has_one_named_quiescence_unit():
    for relative_path, required_calls in _MUTATION_UNITS.items():
        target = ROOT / relative_path
        files = sorted(target.rglob("*.py")) if target.is_dir() else [target]
        assert files, f"{relative_path} matched no source files"
        source = "".join(path.read_text(encoding="utf-8") for path in files)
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
    assert "Route(\n                '/admin/maintenance/quiesce'" in source
    assert "Route(\n                '/admin/maintenance/reopen'" in source
    assert "quiescence.request_quiescence(" in source
    assert "quiescence.wait_for_quiescence(" in source
    assert source.index("maintenance = await maintenance_cache.get()") < source.index(
        "controller.is_accepting_requests()"
    )


def test_boot_mutations_finish_before_http_bind_can_accept_maintenance():
    source = (ROOT / "src/daecore/server/transport.py").read_text(encoding="utf-8")
    run_http = inspect.getsource(__import__("daecore.server.transport", fromlist=["run_http"]).run_http)

    assert run_http.index(
        "_common_boot(start_lifecycle_services=True)"
    ) < run_http.index("mod.mcp.run(")
    assert source.index(
        "def _common_boot(*, start_lifecycle_services: bool = True)"
    ) < source.index("def run_http(")


def test_maintenance_fence_uses_only_public_launcher_control_surface():
    source = (ROOT / "src/daecore/daemon/maintenance/fence.py").read_text(
        encoding="utf-8"
    )

    assert "mcp_launcher._" not in source
