"""Static census for daemon-owned mutation that must quiesce before shutdown.

Request-scoped mutation is covered by the transport admission drain. This
census covers autonomous work that can outlive a request or start without one.
"""

from __future__ import annotations

import inspect
from pathlib import Path

from daecore.server import lifecycle
from tests.architecture import _census

ROOT = Path(__file__).resolve().parents[2]

_MUTATION_UNITS = {
    # A directory key spans every module in the package: the loops live in
    # services.py, but the name-set contract must also catch a stray
    # registration added in a sibling module.
    "src/daecore/cli/daemon_commands": {
        "daemon-scheduler",
        "package-convergence",
        "assurance-monitor",
    },
    "src/daecore/server/lifecycle.py": {
        "automatic-index-build",
    },
    "src/daecore/server/tool_runtime.py": {
        "mcp-tool-execution",
    },
    "src/daecore/server/transport.py": {
        "memory-store-initialize",
    },
    "src/daecore/server/watcher.py": {
        "live-reindex-watcher",
        "native-memory-sync",
    },
    "src/daecore/memory/projection_outbox.py": {
        "projection-outbox",
    },
    "src/daecore/memory/forget.py": {
        "due-forget-sweep",
    },
}

def test_every_autonomous_mutation_lane_has_one_named_quiescence_unit():
    # One NAMED unit per lane, entered from however many admission sites the
    # lane's architecture needs (the bounded change queues enter the same unit
    # from the per-path apply and the scope recovery). The set contract still
    # catches an unregistered lane name and a lane losing its unit entirely.
    for relative_path, required_names in _MUTATION_UNITS.items():
        target = ROOT / relative_path
        files = sorted(target.rglob("*.py")) if target.is_dir() else [target]
        assert files, f"{relative_path} matched no source files"
        found = set().union(*(
            _census.static_string_call_arguments(
                path, frozenset({"background_mutation_unit"})
            )
            for path in files
        ))
        assert found == required_names, (
            f"{relative_path} quiescence-unit names drifted: "
            f"found {sorted(found)}, expected {sorted(required_names)}"
        )


def test_erasure_entrypoints_share_the_memory_owned_quiescence_unit():
    for relative_path in (
        'src/daecore/memory/store.py',
        'src/daecore/server/tool_runtime.py',
    ):
        source = (ROOT / relative_path).read_text(encoding='utf-8')
        assert 'due_forget_mutation_unit' in source
    transport = (ROOT / 'src/daecore/server/transport.py').read_text(
        encoding='utf-8'
    )
    assert 'erasure_startup_convergence' in transport
    assert '_get_memory_store()' in transport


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
    # The one path admitted past both gates is the receipt acknowledgement
    # inside a planned drain's settlement window. It is weighed only inside
    # the refusal branch, after both gate states are known and before either
    # refusal is answered, so the serving path never evaluates it. Anchored
    # on the call site inside the gate, not the helper's definition.
    refusal_branch = source.index(
        "if maintenance is not None or not controller.is_accepting_requests():"
    )
    exemption = source.index("and await _receipt_ack_admitted_during_drain(request)")
    assert refusal_branch < exemption
    assert exemption < source.index(
        "return JSONResponse(maintenance, status_code=503)"
    )
    assert "def _receipt_ack_window_open" in source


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
