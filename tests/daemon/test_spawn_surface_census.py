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
        'src/daecore/cli/ui_commands.py::_spawn_vite_dev_server',
        'src/daecore/daemon/spawn_guard.py::hand_off_serve_to_current',
        'src/daecore/eval/shadow_replay/fixture_store.py::RealDaemonFixtureStore.ensure_initialized',
        'src/daecore/operations/host_align.py::_probe_daemon_restart',
        'src/daecore/scripts/mcp_launcher.py::_spawn_daemon_detached',
        'src/daecore/scripts/mcp_relay.py::_maybe_spawn_daemon',
    }


def test_every_production_daemon_spawn_surface_has_lifecycle_exclusion() -> None:
    _assert_guard_precedes_action(
        'src/daecore/scripts/mcp_launcher.py',
        '_spawn_daemon_detached',
        'daemon_spawn_refusal(',
        'subprocess.Popen',
    )
    _assert_guard_precedes_action(
        'src/daecore/scripts/mcp_relay.py',
        '_maybe_spawn_daemon',
        '_native_maintenance_artifact_refusal()',
        'subprocess.Popen',
    )
    _assert_guard_precedes_action(
        'src/daecore/cli/relocate_commands/move.py',
        'restart_daemon',
        'daemon_spawn_refusal()',
        'subprocess.Popen',
    )
    _assert_guard_precedes_action(
        'src/daecore/operations/host_align.py',
        '_probe_daemon_restart',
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
    assert serve_window.index('tmp.replace(pidfile)') < serve_window.index(
        'startup_lease.release()',
    )

    _assert_guard_precedes_action(
        'src/daecore/cli/restart_commands.py',
        '_cmd_restart',
        'daemon_spawn_refusal()',
        '_spawn_and_wait_with_backoff',
    )

    update = _function_source('src/daecore/cli/update_commands.py', '_cmd_update')
    assert 'acquire_lifecycle_lease' in update
    assert 'LifecycleMode.MAINTENANCE' in update
    assert "operation='update'" in update
    assert "[new_exe, 'restart']" in update
    assert update.index('acquire_lifecycle_lease') < update.index('_stop_daemon()')
    assert update.index('lifecycle_lease.release()') < update.index(
        "[new_exe, 'restart']",
    )

    hook_path = (
        ROOT
        / 'src'
        / 'daecore'
        / 'setup'
        / 'templates'
        / 'claude-code'
        / 'hooks'
        / 'session'
        / 'session-start-daecore-daemon.js'
    )
    hook = hook_path.read_text(encoding='utf-8')
    assert hook.count('childProcess.spawn(') == 1
    assert hook.count('childProcess.spawnSync(') == 1
    blocker_function = hook[
        hook.index('function spawnBlocker(root)'):
        hook.index('function spawnDaemonUnchecked(root)')
    ]
    assert 'maintenanceIntent()' in blocker_function
    assert 'maintenanceManifest()' in blocker_function
    assert 'disabled(root)' in blocker_function
    assert 'lifecycleMaintenance()' in blocker_function
    assert 'uninstallRecovery()' in blocker_function
    spawn_function = hook[
        hook.index('function spawnDaemon()'):
        hook.index('function daemonServing(')
    ]
    assert spawn_function.index('spawnBlocker(root)') < spawn_function.index(
        'spawnDaemonUnchecked(root)',
    )


def test_session_hook_reuses_one_spawn_blocker_evaluation_per_path() -> None:
    hook_path = (
        ROOT
        / 'src'
        / 'daecore'
        / 'setup'
        / 'templates'
        / 'claude-code'
        / 'hooks'
        / 'session'
        / 'session-start-daecore-daemon.js'
    )
    hook = hook_path.read_text(encoding='utf-8')

    assert 'function spawnBlocker(root)' in hook
    assert hook.count('const recovery = uninstallRecovery();') == 1
    assert hook.count('const intent = maintenanceIntent();') == 1
    assert hook.count('const manifest = maintenanceManifest();') == 1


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


def test_non_daemon_process_spawn_is_explicitly_classified() -> None:
    ui = _function_source('src/daecore/cli/ui_commands.py', '_spawn_vite_dev_server')
    assert "[pnpm, 'dev']" in ui
