"""Static census for daemon-owned mutation that must quiesce before shutdown.

Request-scoped mutation is covered by the transport admission drain. This
census covers autonomous work that can outlive a request or start without one.
"""

from __future__ import annotations

from pathlib import Path

from tests.architecture import _census

ROOT = Path(__file__).resolve().parents[2]

_MUTATION_UNITS = {
    # A directory key spans every module in the package, so the name-set
    # contract also catches a stray registration added in a sibling module.
    # The daemon process's service loops live in its services.py; the
    # background labeler belongs to the daemon package.
    "src/daecore/daemon": {
        "facet-labeler",
    },
    "src/daecore/daemon_process": {
        "daemon-scheduler",
        "package-convergence",
        "assurance-monitor",
    },
    "src/daecore/server/index_rebuilds.py": {
        "automatic-index-build",
    },
    "src/daecore/server/tool_runtime.py": {
        "mcp-tool-execution",
    },
    # The boot drift snapshot enters the package-convergence lane's unit: a
    # second admission site for the unit the scheduler owns, not a new lane.
    # Boot also finishes an interrupted classifier removal before serving.
    "src/daecore/server/boot.py": {
        "classifier-installation",
        "memory-store-initialize",
        "package-convergence",
    },
    "src/daecore/server/watch/queues.py": {
        "live-reindex-watcher",
        "native-memory-sync",
    },
    "src/daecore/server/watch/native_sync.py": {
        "native-memory-sync",
    },
    "src/daecore/server/workspace_lifecycle.py": {
        "workspace-availability", "workspace-lifecycle",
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
        'src/daecore/server/content_access.py',
    ):
        source = (ROOT / relative_path).read_text(encoding='utf-8')
        assert 'due_forget_mutation_unit' in source
    boot = (ROOT / 'src/daecore/server/boot.py').read_text(
        encoding='utf-8'
    )
    assert 'erasure_startup_convergence' in boot
    assert 'get_context().memory_store()' in boot


def test_maintenance_quiescence_route_remains_registered():
    from starlette.applications import Starlette

    from daecore.server.http.builder import wrap_http_app

    base = Starlette()
    wrap_http_app(base)
    routes = {route.path: route for route in base.routes}
    for path in ('/admin/maintenance/quiesce', '/admin/maintenance/reopen'):
        assert routes[path].methods == {'POST'}
        assert callable(routes[path].endpoint)


# Execution and ordering are proved through serving in test_first_build_async,
# test_boot_wiring and test_maintenance_quiesce_route; source spellings do not
# establish that a worker or an HTTP request actually respects admission.


def test_maintenance_fence_uses_only_public_launcher_control_surface():
    source = "".join(
        (ROOT / "src/daecore/daemon" / name).read_text(encoding="utf-8")
        for name in ("fence.py", "maintenance_client.py", "frozen_read_window.py")
    )

    assert "mcp_launcher" not in source
    for owner in ("trust", "replacement", "spawning"):
        assert f"{owner}._" not in source
