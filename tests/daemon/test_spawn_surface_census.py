from __future__ import annotations

import ast

from tests.architecture import _census

ROOT = _census.REPO
RELAY_STARTUP = 'src/daecore/relay_support/startup.py'


class _CallSites(ast.NodeVisitor):
    def __init__(self, relative: str, matches, found: set[str]) -> None:
        self.relative, self.matches, self.found = relative, matches, found
        self.scope: list[str] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef

    def visit_Call(self, node: ast.Call) -> None:
        if self.matches(node.func):
            self.found.add(f"{self.relative}::{'.'.join(self.scope) or '<module>'}")
        self.generic_visit(node)


def _qualified_call_sites(matches) -> set[str]:
    """Every production call whose callee ``matches``, as ``path::scope``.

    The census reads authored source; the generated relay repeats ``relay_support`` byte for byte (its freshness
    check guarantees it), so classifying the source modules classifies the artifact.
    """
    found: set[str] = set()
    for path in _census.source_python_files():
        tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
        _CallSites(path.relative_to(ROOT).as_posix(), matches, found).visit(tree)
    return found


def _qualified_popen_sites() -> set[str]:
    """Return every direct ``subprocess.Popen``-style site in production."""
    return _qualified_call_sites(lambda func: isinstance(func, ast.Attribute) and func.attr == 'Popen')


def _qualified_named_call_sites(name: str) -> set[str]:
    return _qualified_call_sites(
        lambda func: (func.id if isinstance(func, ast.Name) else getattr(func, 'attr', None)) == name,
    )


def _function_source(relative: str, qualified_name: str) -> str:
    path = ROOT / relative
    source = path.read_text(encoding='utf-8')
    tree = ast.parse(source, filename=str(path))
    match: ast.FunctionDef | ast.AsyncFunctionDef | None = None

    class Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.scope: list[str] = []

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            self.scope.append(node.name)
            self.generic_visit(node)
            self.scope.pop()

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            nonlocal match
            self.scope.append(node.name)
            if '.'.join(self.scope) == qualified_name:
                match = node
            self.generic_visit(node)
            self.scope.pop()

        visit_AsyncFunctionDef = visit_FunctionDef

    Visitor().visit(tree)
    assert match is not None, f'missing spawn surface {relative}::{qualified_name}'
    segment = ast.get_source_segment(source, match)
    assert segment is not None
    return segment


def _assert_guard_precedes_action(
    relative: str,
    qualified_name: str,
    guard: str,
    action: str,
) -> None:
    source = _function_source(relative, qualified_name)
    assert guard in source
    assert action in source
    assert source.index(guard) < source.rindex(action)


def test_process_spawn_site_census_is_exact() -> None:
    """A new process-creation site must be classified before it can ship."""
    # Every child process starts through the runtime-use owner, which holds its
    # runtime through child startup and exit.
    assert _qualified_popen_sites() == {
        'src/daecore/runtime_use.py::runtime_popen',
        # The handover runs on a launcher's Python before any runtime exists, so it cannot
        # reach that owner; test_launcher_interrupts covers how it waits for its next stage.
        'src/daecore/_handover.py::_wait_for_child',
    }
    assert _qualified_named_call_sites('runtime_popen') == {
        'src/daecore/relay_support/spawn_tracking.py::tracked_daemon_popen',
        # Synchronous native probes retain admission until confirmed child
        # exit; tests/inference/test_probe_process.py covers their OS lifetime.
        'src/daecore/inference/probe.py::run_python_probe',
        # Synchronous setup helpers own their descendants until cancellation
        # cleanup completes; test_subprocess_policies covers that boundary.
        'src/daecore/subprocesses.py::run_captured',
        # Bounded document sessions use the same process-tree cancellation
        # owner; test_document_extraction_session covers reuse and deadlines.
        'src/daecore/document_extraction/session.py::_Worker.__init__',
        # The update's real search ends with its pipe; test_update_proof covers the survivor that recovery stops.
        'src/daecore/daemon/update/proof.py::_start',
        # The decoder check's unsandboxed control ends in its exchange, which kills and reaps it;
        # test_decoder_level_probe covers a peer left alive after a missing, wrong or late reply.
        'src/daecore/document_extraction/level_probe.py::ProbeProgram._start',
    }


def test_every_production_daemon_spawn_surface_has_lifecycle_exclusion() -> None:
    _assert_guard_precedes_action(
        'src/daecore/daemon/spawning.py',
        'spawn_detached',
        'daemon_spawn_refusal(',
        'spawn_daemon_process(',
    )
    relay_spawn = _function_source(RELAY_STARTUP, '_spawn_elected_daemon')
    relay_turn = _function_source(RELAY_STARTUP, '_spawn_turn')
    # Election owns every lifecycle refusal; the outer spawn surface may
    # reach process creation only after that helper returns the leader token.
    assert '_native_maintenance_artifact_refusal()' in relay_turn
    assert relay_turn.index('_native_maintenance_artifact_refusal()') < relay_turn.index(
        '_native_lifecycle_spawn_refusal()',
    )
    assert '_spawn_turn(' in relay_spawn
    assert relay_spawn.index('_spawn_turn(') < relay_spawn.index(
        'spawn_daemon_process(',
    )
    # The helper is not a new admission surface. Exactly those two guarded
    # callers may reach it; the WMI broker only transfers their sealed argv
    # and the spawned `serve` process repeats the full startup gate below.
    assert _qualified_named_call_sites('spawn_daemon_process') == {
        'src/daecore/daemon/spawning.py::spawn_detached',
        f'{RELAY_STARTUP}::_spawn_elected_daemon',
    }
    assert _qualified_named_call_sites('tracked_daemon_popen') == {
        'src/daecore/daemon/spawn_guard.py::hand_off_serve_to_current',
        'src/daecore/relay_support/spawn_broker.py::_run_daemon_spawn_broker',
        f'{RELAY_STARTUP}::spawn_daemon_process',
    }
    # Relocation restarts through the shared selected-runtime owner, which
    # refuses before it can start a daemon.
    assert 'restart_current()' in _function_source('src/daecore/daemon/relocation/coordinator.py', 'restart_daemon')
    _assert_guard_precedes_action(
        'src/daecore/daemon/maintenance_client.py',
        'restart_daemon',
        'daemon_spawn_refusal()',
        'spawn_and_wait(',
    )
    serve_module = 'src/daecore/daemon_process/serve.py'
    serve = _function_source(serve_module, 'run_daemon')
    # The outdated-runtime handoff spawns the promoted runtime's serve, so it
    # must sit AFTER the durable maintenance/disable refusals (an outdated
    # install must not relaunch anything a fence refuses) and BEFORE the
    # startup lease (the outdated process must never compete for it). The
    # successor re-runs the full serve gauntlet itself.
    checks = [serve.index(check) for check in (
        '_refuse_during_maintenance()',
        '_refuse_while_disabled()',
        '_leave_startup_to_the_promoted_runtime(',
        '_take_startup_lease_and_serve(',
    )]
    assert checks == sorted(checks)
    probe = 'maintenance_artifact_spawn_refusal()'
    assert _function_source(serve_module, '_refuse_during_maintenance').count(probe) == 1
    assert (ROOT / serve_module).read_text(encoding='utf-8').count(probe) == 2
    assert 'user_disabled_spawn_refusal()' in _function_source(serve_module, '_refuse_while_disabled')
    assert 'outdated_runtime_spawn_divergence()' in _function_source(
        serve_module, '_leave_startup_to_the_promoted_runtime',
    )
    under_lease = _function_source(serve_module, '_take_startup_lease_and_serve')
    assert 'LifecycleMode.STARTUP' in under_lease
    assert under_lease.count(probe) == 1
    assert under_lease.index('acquire_lifecycle_lease(') < under_lease.index(probe)
    publication = _function_source('src/daecore/daemon_process/start.py', 'DaemonStartup.publish')
    assert publication.index('self._publish_pidfile()') < publication.index('self.startup_lease.release()')
    publisher = _function_source('src/daecore/daemon_process/start.py', 'DaemonStartup._publish_pidfile')
    assert 'write_pidfile(self.pidfile, self.pidfile_data, readers=self.readers)' in publisher

    _assert_guard_precedes_action(
        'src/daecore/cli/commands/restart.py',
        '_cmd_restart',
        'daemon_spawn_refusal()',
        'spawning.spawn_and_wait(',
    )

    # Normal update's candidate releases its complete offline fence before
    # restoring service.
    transaction = _function_source(
        'src/daecore/daemon/update/transaction.py', '_execute',
    )
    fenced = _function_source(
        'src/daecore/daemon/update/transaction.py', '_run_fenced_update',
    )
    completion = _function_source(
        'src/daecore/daemon/update/transaction.py', '_finish_execution',
    )
    assert 'enter_offline_maintenance(' in fenced
    assert 'verify(' in fenced
    assert 'fence.restart_on_reopen = False' in fenced
    assert transaction.index('_run_fenced_update(') < transaction.index('_finish_execution(')
    service = _function_source(
        'src/daecore/daemon/update/completion.py', 'complete_service',
    )
    assert 'complete_service(' in completion
    assert 'restart_runtime_daemon(exe)' in service


def test_real_daemon_harnesses_route_through_authoritative_serve_gate() -> None:
    bootstrap = (ROOT / 'tests' / 'setup' / 'test_bootstrap_ordering.py').read_text(
        encoding='utf-8',
    )
    assert 'subprocess.Popen' in bootstrap
    assert "'serve'" in bootstrap or '"serve"' in bootstrap
