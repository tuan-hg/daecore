from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _qualified_popen_sites() -> set[str]:
    """Return every direct ``subprocess.Popen``-style site in production."""
    found: set[str] = set()
    for path in (ROOT / 'src' / 'daecore').rglob('*.py'):
        tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
        relative = path.relative_to(ROOT).as_posix()

        class Visitor(ast.NodeVisitor):
            def __init__(self, source_id: str) -> None:
                self.scope: list[str] = []
                self.source_id = source_id

            def visit_ClassDef(self, node: ast.ClassDef) -> None:
                self.scope.append(node.name)
                self.generic_visit(node)
                self.scope.pop()

            def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
                self.scope.append(node.name)
                self.generic_visit(node)
                self.scope.pop()

            visit_AsyncFunctionDef = visit_FunctionDef

            def visit_Call(self, node: ast.Call) -> None:
                if isinstance(node.func, ast.Attribute) and node.func.attr == 'Popen':
                    scope = '.'.join(self.scope) or '<module>'
                    found.add(f'{self.source_id}::{scope}')
                self.generic_visit(node)

        Visitor(relative).visit(tree)
    return found


def _qualified_named_call_sites(name: str) -> set[str]:
    found: set[str] = set()
    for path in (ROOT / 'src' / 'daecore').rglob('*.py'):
        tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
        relative = path.relative_to(ROOT).as_posix()

        class Visitor(ast.NodeVisitor):
            def __init__(self, source_id: str) -> None:
                self.scope: list[str] = []
                self.source_id = source_id

            def visit_ClassDef(self, node: ast.ClassDef) -> None:
                self.scope.append(node.name)
                self.generic_visit(node)
                self.scope.pop()

            def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
                self.scope.append(node.name)
                self.generic_visit(node)
                self.scope.pop()

            visit_AsyncFunctionDef = visit_FunctionDef

            def visit_Call(self, node: ast.Call) -> None:
                called = (
                    node.func.id if isinstance(node.func, ast.Name)
                    else node.func.attr if isinstance(node.func, ast.Attribute)
                    else None
                )
                if called == name:
                    scope = '.'.join(self.scope) or '<module>'
                    found.add(f'{self.source_id}::{scope}')
                self.generic_visit(node)

        Visitor(relative).visit(tree)
    return found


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
    assert _qualified_popen_sites() == {
        'src/daecore/cli/relocate_commands/move.py::restart_daemon',
        'src/daecore/daemon/spawn_guard.py::hand_off_serve_to_current',
        'src/daecore/eval/shadow_replay/fixture_store.py::RealDaemonFixtureStore.ensure_initialized',
        'src/daecore/scripts/mcp_relay.py::_run_daemon_spawn_broker',
        'src/daecore/scripts/mcp_relay.py::_spawn_daemon_process',
    }


def test_every_production_daemon_spawn_surface_has_lifecycle_exclusion() -> None:
    _assert_guard_precedes_action(
        'src/daecore/scripts/mcp_launcher.py',
        '_spawn_daemon_detached',
        'daemon_spawn_refusal(',
        '_spawn_daemon_process(',
    )
    relay_spawn = _function_source(
        'src/daecore/scripts/mcp_relay.py', '_maybe_spawn_daemon',
    )
    relay_turn = _function_source(
        'src/daecore/scripts/mcp_relay.py', '_spawn_turn',
    )
    # Election owns every lifecycle refusal; the outer spawn surface may
    # reach process creation only after that helper returns the leader token.
    assert '_native_maintenance_artifact_refusal()' in relay_turn
    assert relay_turn.index('_native_maintenance_artifact_refusal()') < relay_turn.index(
        '_native_lifecycle_spawn_refusal()',
    )
    assert '_spawn_turn(' in relay_spawn
    assert relay_spawn.index('_spawn_turn(') < relay_spawn.index(
        '_spawn_daemon_process(',
    )
    # The helper is not a new admission surface. Exactly those two guarded
    # callers may reach it; the WMI broker only transfers their sealed argv
    # and the spawned `serve` process repeats the full startup gate below.
    assert _qualified_named_call_sites('_spawn_daemon_process') == {
        'src/daecore/scripts/mcp_launcher.py::_spawn_daemon_detached',
        'src/daecore/scripts/mcp_relay.py::_maybe_spawn_daemon',
    }
    _assert_guard_precedes_action(
        'src/daecore/cli/relocate_commands/move.py',
        'restart_daemon',
        'daemon_spawn_refusal()',
        'subprocess.Popen',
    )
    serve = _function_source('src/daecore/cli/daemon_commands/serve.py', 'cmd_serve')
    assert 'acquire_lifecycle_lease' in serve
    assert 'LifecycleMode.STARTUP' in serve
    assert serve.count('maintenance_artifact_spawn_refusal()') == 2
    # The outdated-runtime handoff spawns the promoted runtime's serve, so it
    # must sit AFTER the durable maintenance/disable refusals (an outdated
    # install must not relaunch anything a fence refuses) and BEFORE the
    # startup lease (the outdated process must never compete for it). The
    # successor re-runs the full serve gauntlet itself.
    assert serve.index('maintenance_artifact_spawn_refusal()') < serve.index(
        'outdated_runtime_spawn_divergence()',
    )
    assert serve.index('user_disabled_spawn_refusal()') < serve.index(
        'outdated_runtime_spawn_divergence()',
    )
    assert serve.index('outdated_runtime_spawn_divergence()') < serve.rindex(
        'acquire_lifecycle_lease',
    )
    assert serve.index('acquire_lifecycle_lease') < serve.rindex(
        'maintenance_artifact_spawn_refusal()',
    )
    serve_window = _function_source(
        'src/daecore/cli/daemon_commands/serve.py',
        '_cmd_serve_with_lifecycle_lease',
    )
    assert serve_window.index('write_pidfile(pidfile, pidfile_data)') < serve_window.index(
        'startup_lease.release()',
    )

    _assert_guard_precedes_action(
        'src/daecore/cli/restart_commands.py',
        '_cmd_restart',
        'daemon_spawn_refusal()',
        '_spawn_and_wait_with_backoff',
    )

    # The update transition owner holds the lifecycle maintenance lease from
    # before the daemon stop and provably releases it before any replacement
    # daemon spawns: a spawn under an active maintenance lease is refused, so
    # the release must precede the restart on every path.
    transaction = _function_source(
        'src/daecore/daemon/activation.py', 'run_update_transition',
    )
    assert 'acquire_lifecycle_lease' in transaction
    assert 'LifecycleMode.MAINTENANCE' in transaction
    assert 'operation="update"' in transaction
    locked = _function_source(
        'src/daecore/daemon/activation.py', '_run_update_transition_locked',
    )
    assert locked.index('stop_active_daemon') < locked.index('_move_pair')
    verify = _function_source(
        'src/daecore/daemon/activation.py', '_PairSwap.verify_and_commit',
    )
    assert verify.index('self.release_lease()') < verify.index(
        'self.seams.restart_daemon',
    )
    # Restoration restarts the predecessor through the same spawn gate, so
    # restore_pair must release the lease before its restart too — it is
    # reached from paths that never enter verify_and_commit's release.
    restore = _function_source(
        'src/daecore/daemon/activation.py', '_PairSwap.restore_pair',
    )
    assert restore.index('self.release_lease()') < restore.index(
        'self.seams.restart_daemon',
    )


def test_real_daemon_harnesses_route_through_authoritative_serve_gate() -> None:
    fixture = _function_source(
        'src/daecore/eval/shadow_replay/fixture_store.py',
        'RealDaemonFixtureStore.ensure_initialized',
    )
    assert "'serve'" in fixture or '"serve"' in fixture

    bootstrap = (ROOT / 'tests' / 'setup' / 'test_bootstrap_ordering.py').read_text(
        encoding='utf-8',
    )
    assert 'subprocess.Popen' in bootstrap
    assert "'serve'" in bootstrap or '"serve"' in bootstrap
