"""`daecore update` — plan building, topology gate, and schema-aware refresh."""
from __future__ import annotations

import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest import mock

from daecore.cli import update_commands as up


class VenvDetectionTests(unittest.TestCase):
    def test_pipx_layout_detected(self):
        root = Path('C:/Users/u/pipx/venvs/daecore') if up.os.name == 'nt' else Path('/home/u/.local/pipx/venvs/daecore')
        self.assertTrue(up._is_pipx_venv(root))

    def test_plain_venv_rejected(self):
        self.assertFalse(up._is_pipx_venv(Path('C:/Users/u/.venvs/daecore')))

    def test_venv_root_is_grandparent_of_executable(self):
        exe = Path('C:/x/pipx/venvs/daecore/Scripts/python.exe')
        self.assertEqual(up._venv_root(exe), Path('C:/x/pipx/venvs/daecore'))


class UvResolutionTests(unittest.TestCase):
    """`_uv_exe` prefers a PATH uv, else a venv-local uv (daecore ships uv),
    else None. The venv-local lookup is what makes the fast hardlink dep-sync
    path reachable for an operator with no uv on PATH."""

    def test_path_uv_wins_over_venv(self):
        with mock.patch('shutil.which', return_value='/usr/bin/uv'):
            # A PATH hit short-circuits — the (nonexistent) venv is never read.
            self.assertEqual(up._uv_exe(Path('C:/nope/venv')), '/usr/bin/uv')

    def test_venv_local_uv_found_when_path_has_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            venv = Path(tmp)
            uv_path = up._exe(venv, 'uv')  # Scripts/uv.exe or bin/uv
            uv_path.parent.mkdir(parents=True, exist_ok=True)
            uv_path.write_text('', encoding='utf-8')
            with mock.patch('shutil.which', return_value=None):
                self.assertEqual(up._uv_exe(venv), str(uv_path))

    def test_none_when_no_uv_on_path_or_in_venv(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch('shutil.which', return_value=None):
                self.assertIsNone(up._uv_exe(Path(tmp)))  # empty venv


class ResolveSourceTests(unittest.TestCase):
    def test_default_is_published_package(self):
        self.assertEqual(up.resolve_source(None), 'daecore')

    def test_local_tree_with_pyproject_resolves_absolute(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / 'pyproject.toml').write_text('[project]\n', encoding='utf-8')
            self.assertEqual(up.resolve_source(tmp), str(Path(tmp).resolve()))

    def test_local_tree_without_pyproject_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                up.resolve_source(tmp)


class StopDaemonPidfileTests(unittest.TestCase):
    """The daemon writes daemon.pid as JSON; a silently unparsed pidfile
    would leave the OLD daemon serving the OLD code after an update."""

    def _stop_with_pidfile(self, content):
        with tempfile.TemporaryDirectory() as tmp:
            pidfile = Path(tmp) / 'daemon.pid'
            pidfile.write_text(content, encoding='utf-8')
            with mock.patch(
                'daecore.cli.daemon_commands._default_pidfile_path',
                return_value=pidfile,
            ), mock.patch(
                'daecore.scripts.mcp_launcher._terminate_pid',
                return_value=True,
            ) as terminate:
                stopped = up._stop_daemon()
        return stopped, terminate

    def test_json_pidfile_pid_is_terminated(self):
        import json as _json
        stopped, terminate = self._stop_with_pidfile(_json.dumps({
            'pid': 4242, 'host': '127.0.0.1', 'port': 7424,
            'runtime_fingerprint': 'abc',
        }))
        self.assertTrue(stopped)
        terminate.assert_called_once_with(4242)

    def test_legacy_bare_int_pidfile_still_parses(self):
        stopped, terminate = self._stop_with_pidfile('4242\n')
        self.assertTrue(stopped)
        terminate.assert_called_once_with(4242)

    def test_unparseable_pidfile_returns_false(self):
        stopped, terminate = self._stop_with_pidfile('not a pidfile')
        self.assertFalse(stopped)
        terminate.assert_not_called()


class CmdUpdateFlowTests(unittest.TestCase):
    def _args(self, **kw):
        base = {'source': None, 'check': False, 'no_refresh': False, 'full': False}
        base.update(kw)
        return Namespace(**base)

    def test_enable_flag_dispatches_to_auto_update_toggle(self):
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch('daecore.daemon.update_config.set_auto_update',
                        return_value=Path(tmp) / 'daecore.toml') as toggle, \
             mock.patch.object(up, '_run') as run:
            rc = up.cmd_update(self._args(enable=True, project_root=tmp))
            self.assertEqual(rc, 0)
            toggle.assert_called_once()
            self.assertTrue(toggle.call_args.kwargs['enabled'])
            run.assert_not_called()  # toggle mode never installs

    def test_non_pipx_install_refused(self):
        with mock.patch.object(up, '_venv_root', return_value=Path('C:/plain/venv')), \
             mock.patch.object(up, '_stored_index_schema_version', return_value=None):
            self.assertEqual(up.cmd_update(self._args()), 2)

    def test_check_mode_changes_nothing(self):
        with mock.patch.object(up, '_venv_root', return_value=Path('C:/u/pipx/venvs/daecore')), \
             mock.patch.object(up, '_stored_index_schema_version', return_value='11'), \
             mock.patch.object(up, '_run') as run, \
             mock.patch.object(up, '_stop_daemon') as stop:
            self.assertEqual(up.cmd_update(self._args(check=True)), 0)
            run.assert_not_called()
            stop.assert_not_called()

    def _run_full(self, *, stored='13', migrate_code=3, no_refresh=False,
                  workspace=True, gpu_probes=(None, None), full=False, uv=None):
        """Drive the in-process update flow. ``migrate_code`` is the exit code of
        the migrate-schema seam: 0 = migrated/current, 3 = needs rebuild,
        anything else = error (must fail safe to a rebuild)."""
        calls = []
        lock_present_during_install = []
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            lock = ws / 'update.lock'
            if workspace:
                (ws / 'daecore.toml').write_text('', encoding='utf-8')

            def _record(cmd, **_kw):
                calls.append(cmd)
                if 'runpip' in cmd or ('install' in cmd and '--force' in cmd):
                    lock_present_during_install.append(lock.exists())
                return 0

            with mock.patch.object(up, '_venv_root', return_value=Path('C:/u/pipx/venvs/daecore')), \
                 mock.patch.object(up, '_stored_index_schema_version', return_value=stored), \
                 mock.patch.object(up, '_stop_daemon', return_value=True), \
                 mock.patch.object(up, '_needs_detached_handoff', return_value=False), \
                 mock.patch.object(up, '_update_lock_path', return_value=lock), \
                 mock.patch.object(up, '_accelerated_gpu_package', side_effect=list(gpu_probes)), \
                 mock.patch.object(up, '_uv_exe', return_value=uv), \
                 mock.patch.object(up, '_run_migrate_schema', return_value=(migrate_code, 'schema note')), \
                 mock.patch('shutil.which', return_value='pipx'), \
                 mock.patch.object(up.Path, 'cwd', return_value=ws), \
                 mock.patch.object(up, '_run', side_effect=_record):
                rc = up.cmd_update(self._args(no_refresh=no_refresh, full=full))
            lock_gone_after = not lock.exists()
        return rc, calls, lock_present_during_install, lock_gone_after

    def test_incremental_install_reinstalls_code_then_syncs_deps(self):
        # Default path: force-reinstall daecore only (no deps), then a dep sync
        # that lets the resolver skip everything already satisfied.
        rc, calls, _, _ = self._run_full(migrate_code=0)
        self.assertEqual(rc, 0)
        self.assertTrue(any(
            c[:4] == ['pipx', 'runpip', 'daecore', 'install'] and '--no-deps' in c
            for c in calls), calls)
        self.assertTrue(any(
            c == ['pipx', 'runpip', 'daecore', 'install', 'daecore'] for c in calls), calls)
        self.assertFalse(any('--force' in c for c in calls))  # never the sledgehammer

    def test_full_flag_uses_force_reinstall_sledgehammer(self):
        rc, calls, _, _ = self._run_full(migrate_code=0, full=True)
        self.assertEqual(rc, 0)
        self.assertTrue(any(c[1:] == ['install', '--force', 'daecore'] for c in calls), calls)
        self.assertFalse(any('runpip' in c for c in calls))

    def test_uv_present_uses_uv_installer(self):
        rc, calls, _, _ = self._run_full(migrate_code=0, uv='uv')
        self.assertEqual(rc, 0)
        self.assertTrue(any(
            c[:3] == ['uv', 'pip', 'install'] and '--reinstall' in c for c in calls), calls)
        self.assertFalse(any('runpip' in c for c in calls))

    def test_in_place_migration_skips_refresh(self):
        rc, calls, _, _ = self._run_full(migrate_code=0)
        self.assertEqual(rc, 0)
        self.assertFalse(any(c[-1] == 'refresh' for c in calls))

    def test_schema_needs_rebuild_triggers_refresh(self):
        rc, calls, _, _ = self._run_full(migrate_code=3)
        self.assertEqual(rc, 0)
        self.assertTrue(any(c[-1] == 'refresh' for c in calls))

    def test_no_refresh_flag_defers_rebuild(self):
        rc, calls, _, _ = self._run_full(migrate_code=3, no_refresh=True)
        self.assertEqual(rc, 0)
        self.assertFalse(any(c[-1] == 'refresh' for c in calls))

    def test_unexpected_migrate_exit_fails_safe_to_rebuild(self):
        # exit 1/2 (error / argparse "unknown subcommand" on a stale exe) must
        # rebuild, never silently skip the index.
        rc, calls, _, _ = self._run_full(migrate_code=1)
        self.assertEqual(rc, 0)
        self.assertTrue(any(c[-1] == 'refresh' for c in calls))

    def test_error_under_no_refresh_surfaces_and_exits_nonzero(self):
        # A migration ERROR (exit 1) under --no-refresh must surface the
        # diagnostic AND make `daecore update` exit nonzero — never report a
        # false success over an index left mismatched/unbuilt.
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            rc, calls, _, _ = self._run_full(migrate_code=1, no_refresh=True)
        self.assertNotEqual(rc, 0)  # unresolved error -> nonzero exit
        self.assertFalse(any(c[-1] == 'refresh' for c in calls))  # rebuild deferred
        self.assertIn('schema note', buf.getvalue())  # the error IS surfaced

    def test_no_workspace_skips_workspace_steps(self):
        rc, calls, _, _ = self._run_full(migrate_code=0, workspace=False)
        self.assertEqual(rc, 0)
        self.assertNotIn('refresh', [c[-1] for c in calls])

    def test_update_lock_held_during_install_and_released_after(self):
        # The launcher refuses relay spawns while the lock exists — it must
        # cover the install window and never outlive the update.
        rc, _calls, lock_during, lock_gone = self._run_full(migrate_code=0)
        self.assertEqual(rc, 0)
        self.assertTrue(lock_during and all(lock_during))
        self.assertTrue(lock_gone)

    def test_clobbered_gpu_flavor_is_restored_after_install(self):
        # A dependency reinstall that pulls a plain onnxruntime over a GPU wheel
        # is detected and restored (matters on --full / a dep bump).
        rc, calls, _, _ = self._run_full(
            migrate_code=0, gpu_probes=('onnxruntime-directml', None),
        )
        self.assertEqual(rc, 0)
        self.assertTrue(any(
            c[-3:] == ['--force-reinstall', '--no-deps', 'onnxruntime-directml']
            for c in calls), calls)

    def test_surviving_gpu_flavor_is_not_reinstalled(self):
        rc, calls, _, _ = self._run_full(
            migrate_code=0, gpu_probes=('onnxruntime-directml', 'onnxruntime-directml'),
        )
        self.assertEqual(rc, 0)
        self.assertFalse(any('onnxruntime-directml' in c for c in calls))

    def test_host_step_renders_setup_not_install_bootstrap(self):
        # The host-config step must call `setup --host all --yes` (templates
        # only) — NOT the 5-verb `install` bootstrap that warms models + runs a
        # full re-embed. The latter was the 7m45s "host templates" regression.
        rc, calls, _, _ = self._run_full(migrate_code=0)
        self.assertEqual(rc, 0)
        self.assertTrue(any(c[-4:] == ['setup', '--host', 'all', '--yes'] for c in calls), calls)
        self.assertFalse(any(len(c) == 2 and c[1] == 'install' for c in calls), calls)

    def test_up_to_date_short_circuits_before_daemon_stop(self):
        with mock.patch.object(up, '_venv_root', return_value=Path('C:/u/pipx/venvs/daecore')), \
             mock.patch.object(up, '_stored_index_schema_version', return_value='13'), \
             mock.patch.object(up, '_is_up_to_date', return_value=True), \
             mock.patch.object(up, '_stop_daemon') as stop, \
             mock.patch.object(up, '_run') as run:
            rc = up.cmd_update(self._args())
        self.assertEqual(rc, 0)
        stop.assert_not_called()   # nothing stale -> never even stop the daemon
        run.assert_not_called()    # ...nor reinstall

    def test_check_mode_reports_up_to_date(self):
        with mock.patch.object(up, '_venv_root', return_value=Path('C:/u/pipx/venvs/daecore')), \
             mock.patch.object(up, '_stored_index_schema_version', return_value='13'), \
             mock.patch.object(up, '_is_up_to_date', return_value=True), \
             mock.patch.object(up, '_stop_daemon') as stop, \
             mock.patch.object(up, '_run') as run:
            rc = up.cmd_update(self._args(check=True))
        self.assertEqual(rc, 0)
        stop.assert_not_called()
        run.assert_not_called()

    def test_setup_failure_blocks_success_and_marker(self):
        # A failed `setup --host all --yes` must make the update exit nonzero and
        # NOT write the no-op marker — otherwise the next run would short-circuit
        # over stale host wiring (Codex F2, in-process path).
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / 'daecore.toml').write_text('', encoding='utf-8')

            def _run_side(cmd, **_kw):
                return 9 if (len(cmd) >= 2 and cmd[1] == 'setup') else 0

            with mock.patch.object(up, '_venv_root', return_value=Path('C:/u/pipx/venvs/daecore')), \
                 mock.patch.object(up, '_stored_index_schema_version', return_value='13'), \
                 mock.patch.object(up, '_stop_daemon', return_value=True), \
                 mock.patch.object(up, '_needs_detached_handoff', return_value=False), \
                 mock.patch.object(up, '_update_lock_path', return_value=ws / 'update.lock'), \
                 mock.patch.object(up, '_accelerated_gpu_package', return_value=None), \
                 mock.patch.object(up, '_uv_exe', return_value=None), \
                 mock.patch.object(up, '_source_tree_hash', return_value='H'), \
                 mock.patch.object(up, '_is_up_to_date', return_value=False), \
                 mock.patch.object(up, '_reconcile_schema', return_value=(0, 'current')), \
                 mock.patch.object(up, '_installed_version', return_value='0.2.0'), \
                 mock.patch.object(up, '_write_update_marker') as wm, \
                 mock.patch('shutil.which', return_value='pipx'), \
                 mock.patch.object(up.Path, 'cwd', return_value=ws), \
                 mock.patch.object(up, '_run', side_effect=_run_side):
                rc = up.cmd_update(self._args())
            self.assertNotEqual(rc, 0)   # setup failure -> nonzero exit
            wm.assert_not_called()       # ...and NO marker over a failed setup


class DetachedHandoffTests(unittest.TestCase):
    """The Windows path: the install phase must leave this process."""

    def _args(self, **kw):
        base = {'source': None, 'check': False, 'no_refresh': False, 'full': False}
        base.update(kw)
        return Namespace(**base)

    def _cfg(self, **kw):
        base = {
            'parent_pid': 4242,
            'venv_root': 'C:\\u\\pipx\\venvs\\daecore',
            'pipx': 'C:\\py\\Scripts\\pipx.exe',
            'python': 'C:\\u\\pipx\\venvs\\daecore\\Scripts\\python.exe',
            'daecore': 'C:\\u\\pipx\\venvs\\daecore\\Scripts\\daecore.exe',
            'install_spec': 'daecore',
            'workspace': 'C:\\ws',
            'stored_schema_version': '13',
            'no_refresh': False,
            'full': False,
            'uv': None,
            'color': False,
            'update_lock': 'C:\\u\\.daecore\\update.lock',
        }
        base.update(kw)
        return base

    def test_rendered_script_compiles_and_embeds_config(self):
        src = up._render_handoff_script(self._cfg())
        compile(src, '<handoff>', 'exec')
        self.assertIn('pipx.exe', src)
        self.assertIn('venvs\\\\daecore', src)  # JSON-escaped Windows path
        self.assertIn("'install', '--force'", src)  # the --full sledgehammer branch
        # The hardening trio: update lock held for the window, GPU flavor
        # captured/restored around the dependency reinstall, wheel pre-built once.
        self.assertIn('update_lock', src)
        self.assertIn('accelerated_gpu_package', src)
        self.assertIn("'wheel', '--no-deps'", src)
        # Guard against a one-path edit: the handoff (a string, no typecheck)
        # must carry the incremental install + in-place schema migration too,
        # not just the old force-reinstall + rebuild.
        self.assertIn("'runpip', 'daecore', 'install', '--force-reinstall', '--no-deps'", src)
        self.assertIn("'--reinstall', '--no-deps'", src)  # uv code-only path
        self.assertIn("'migrate-schema'", src)
        self.assertIn('raise SystemExit(overall)', src)  # handoff propagates schema OR setup failure

    def test_rendered_script_round_trips_config(self):
        import json as _json
        cfg = self._cfg()
        src = up._render_handoff_script(cfg)
        embedded = src.split("r'''", 1)[1].split("'''", 1)[0]
        self.assertEqual(_json.loads(embedded), cfg)

    def test_rendered_script_renders_setup_for_host_configs(self):
        # The detached (Windows) path is a string with no typechecker — pin the
        # install->setup swap and the post-flight marker/panel wiring here too.
        src = up._render_handoff_script(self._cfg())
        self.assertIn("'setup', '--host', 'all', '--yes'", src)
        self.assertIn("'host configs'", src)
        self.assertIn('write_marker', src)
        self.assertIn('changed_panel', src)
        # The old 5-verb bootstrap call must be gone from the host-config step.
        self.assertNotIn("[CFG['daecore'], 'install']", src)

    def test_sweep_uses_prefix_match_not_wildcard_like(self):
        # `-like` treats [ ] ? * as wildcard metacharacters; a bracketed venv
        # path would silently sweep nothing and the install would hit EPERM.
        src = up._render_handoff_script(
            self._cfg(venv_root='C:\\Users\\u[work]\\pipx\\venvs\\daecore'),
        )
        compile(src, '<handoff>', 'exec')
        self.assertIn('StartsWith', src)
        self.assertNotIn('-like', src)

    def test_handoff_spawns_base_interpreter_and_skips_inprocess_install(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / 'daecore.toml').write_text('', encoding='utf-8')
            base_py = Path(up.sys.executable)
            with mock.patch.object(up, '_venv_root', return_value=Path('C:/u/pipx/venvs/daecore')), \
                 mock.patch.object(up, '_stored_index_schema_version', return_value='11'), \
                 mock.patch.object(up, '_stop_daemon', return_value=True), \
                 mock.patch.object(up, '_needs_detached_handoff', return_value=True), \
                 mock.patch.object(up, '_base_python', return_value=base_py), \
                 mock.patch.object(up, '_update_lock_path', return_value=ws / 'update.lock'), \
                 mock.patch.object(up.Path, 'cwd', return_value=ws), \
                 mock.patch.object(up, '_run') as run, \
                 mock.patch('shutil.which', return_value='C:/py/Scripts/pipx.exe'), \
                 mock.patch.object(up.subprocess, 'Popen') as popen:
                rc = up.cmd_update(self._args())
            self.assertEqual(rc, 0)
            run.assert_not_called()
            popen.assert_called_once()
            argv = popen.call_args.args[0]
            self.assertEqual(argv[0], str(base_py))
            self.assertTrue(argv[1].endswith('daecore-update-handoff.py'))
            self.assertTrue(Path(argv[1]).exists())

    def test_inprocess_update_without_pipx_fails_clean(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            with mock.patch.object(up, '_venv_root', return_value=Path('C:/u/pipx/venvs/daecore')), \
                 mock.patch.object(up, '_stored_index_schema_version', return_value=None), \
                 mock.patch.object(up, '_stop_daemon', return_value=False), \
                 mock.patch.object(up, '_needs_detached_handoff', return_value=False), \
                 mock.patch('shutil.which', return_value=None), \
                 mock.patch.object(up.Path, 'cwd', return_value=ws), \
                 mock.patch.object(up, '_run') as run:
                rc = up.cmd_update(self._args())
            self.assertEqual(rc, 2)
            run.assert_not_called()

    def test_handoff_without_pipx_on_path_fails_clean(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            with mock.patch.object(up, '_venv_root', return_value=Path('C:/u/pipx/venvs/daecore')), \
                 mock.patch.object(up, '_stored_index_schema_version', return_value=None), \
                 mock.patch.object(up, '_stop_daemon', return_value=False), \
                 mock.patch.object(up, '_needs_detached_handoff', return_value=True), \
                 mock.patch.object(up.Path, 'cwd', return_value=ws), \
                 mock.patch('shutil.which', return_value=None), \
                 mock.patch.object(up.subprocess, 'Popen') as popen:
                rc = up.cmd_update(self._args())
            self.assertEqual(rc, 2)
            popen.assert_not_called()


class HandoffBehaviorTests(unittest.TestCase):
    """Behaviorally exercise the _HANDOFF_BODY string — the Windows production
    path. The string is a second copy of install()/reconcile_schema() with no
    typechecker; substring presence alone lets a one-path edit (e.g. dropping
    the dep-sync pass) ship green. These exec the rendered body and drive it
    with a mocked subprocess.run, asserting the install SEQUENCE and the
    reconcile decision tree — the only way to catch handoff/in-process drift."""

    def _ns(self, **cfg_over):
        cfg = {
            'parent_pid': 1, 'venv_root': r'C:\u\pipx\venvs\daecore',
            'pipx': r'C:\py\Scripts\pipx.exe', 'python': r'C:\v\python.exe',
            'daecore': r'C:\v\daecore.exe', 'install_spec': 'whl', 'workspace': r'C:\ws',
            'stored_schema_version': '13', 'no_refresh': False, 'full': False,
            'uv': None, 'color': False, 'update_lock': r'C:\u\.daecore\update.lock',
        }
        cfg.update(cfg_over)
        src = up._render_handoff_script(cfg)
        ns = {'__name__': 'handoff_under_test'}
        exec(compile(src, '<handoff>', 'exec'), ns)  # noqa: S102 — the body under test
        return ns

    @staticmethod
    def _fake_run(calls, rc_for=None):
        class _Completed:
            def __init__(self, rc):
                self.returncode, self.stdout, self.stderr = rc, '', ''

        def run(cmd, **kw):
            calls.append(list(cmd))
            return _Completed(rc_for(cmd) if rc_for else 0)
        return run

    def test_install_incremental_sequence(self):
        ns = self._ns(full=False, uv=None)
        calls = []
        with mock.patch('subprocess.run', side_effect=self._fake_run(calls)):
            self.assertEqual(ns['install']('whl'), 0)
        runpip = [c for c in calls if 'runpip' in c]
        self.assertEqual(len(runpip), 2, calls)  # code-only pass THEN dep sync
        self.assertEqual(runpip[0][-3:], ['--force-reinstall', '--no-deps', 'whl'])
        self.assertEqual(runpip[1][2:], ['daecore', 'install', 'whl'])  # bare sync pass

    def test_install_uv_branch(self):
        ns = self._ns(full=False, uv='uv')
        calls = []
        with mock.patch('subprocess.run', side_effect=self._fake_run(calls)):
            ns['install']('whl')
        uvc = [c for c in calls if c and c[0] == 'uv']
        self.assertEqual(len(uvc), 2, calls)
        self.assertIn('--reinstall', uvc[0])
        self.assertIn('--no-deps', uvc[0])
        self.assertNotIn('--reinstall', uvc[1])  # the sync pass installs only what's missing
        self.assertFalse(any('runpip' in c for c in calls))

    def test_install_full_branch(self):
        ns = self._ns(full=True)
        calls = []
        with mock.patch('subprocess.run', side_effect=self._fake_run(calls)):
            ns['install']('spec')
        self.assertTrue(any(c[1:3] == ['install', '--force'] for c in calls), calls)
        self.assertFalse(any('runpip' in c for c in calls))

    def test_reconcile_migrated_skips_refresh(self):
        ns = self._ns()
        calls = []
        run = self._fake_run(calls, lambda cmd: 0)
        with mock.patch('subprocess.run', side_effect=run):
            ns['reconcile_schema'](r'C:\ws')
        self.assertFalse(any('refresh' in c for c in calls))

    def test_reconcile_needs_rebuild_runs_refresh(self):
        ns = self._ns()
        calls = []
        run = self._fake_run(calls, lambda cmd: 3 if 'migrate-schema' in cmd else 0)
        with mock.patch('subprocess.run', side_effect=run):
            ns['reconcile_schema'](r'C:\ws')
        self.assertTrue(any('refresh' in c for c in calls))

    def test_reconcile_error_rebuilds_and_surfaces(self):
        import contextlib
        import io
        ns = self._ns()
        calls = []
        run = self._fake_run(calls, lambda cmd: 1 if 'migrate-schema' in cmd else 0)
        buf = io.StringIO()
        with mock.patch('subprocess.run', side_effect=run), contextlib.redirect_stdout(buf):
            ns['reconcile_schema'](r'C:\ws')
        self.assertTrue(any('refresh' in c for c in calls))  # fail-safe rebuild
        self.assertIn('failed', buf.getvalue())              # error surfaced

    def test_reconcile_error_under_no_refresh_still_surfaces(self):
        # The fix: --no-refresh defers the rebuild but must NOT mask an error.
        import contextlib
        import io
        ns = self._ns(no_refresh=True)
        calls = []
        run = self._fake_run(calls, lambda cmd: 1 if 'migrate-schema' in cmd else 0)
        buf = io.StringIO()
        with mock.patch('subprocess.run', side_effect=run), contextlib.redirect_stdout(buf):
            rc, action = ns['reconcile_schema'](r'C:\ws')     # (rc, action) contract
        self.assertEqual(rc, 1)                               # unresolved error signalled
        self.assertEqual(action, 'error')
        self.assertFalse(any('refresh' in c for c in calls))  # rebuild still deferred
        self.assertIn('failed', buf.getvalue())               # but the error is NOT masked

    def test_changed_panel_renders_version_transition(self):
        import contextlib
        import io
        ns = self._ns()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ns['changed_panel']('0.1.0', '0.2.0', 'incremental', True, 'current')
        out = buf.getvalue()
        self.assertIn('0.1.0', out)
        self.assertIn('0.2.0', out)
        self.assertIn('schema', out)

    def test_write_marker_persists_and_skips_without_hash(self):
        import json as _json
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / 'm.json'
            ns = self._ns(source_hash='H', marker_path=str(marker), venv_root='C:/v/dc')
            ns['write_marker']('0.2.0')
            self.assertEqual(
                _json.loads(marker.read_text(encoding='utf-8')),
                {'source_hash': 'H', 'version': '0.2.0', 'venv': 'C:/v/dc'},
            )
            marker.unlink()
            # No fingerprint (published spec) -> nothing recorded.
            ns2 = self._ns(source_hash=None, marker_path=str(marker))
            ns2['write_marker']('0.3.0')
            self.assertFalse(marker.exists())

    def test_failed_setup_does_not_report_success(self):
        # The detached path: a nonzero `setup` step must surface as a failure
        # that blocks the success summary + marker (Codex F2). Driven via the
        # handoff's reconcile path is separate; here we assert the step rc that
        # main() folds into `overall` is propagated by `step`.
        ns = self._ns()
        calls = []
        run = self._fake_run(calls, lambda cmd: 7 if ('setup' in cmd) else 0)
        with mock.patch('subprocess.run', side_effect=run):
            rc = ns['step']('host configs', [r'C:\v\daecore.exe', 'setup', '--host', 'all', '--yes'])
        self.assertEqual(rc, 7)  # nonzero rc returned (not swallowed) -> main folds into `overall`

    def test_failed_rebuild_does_not_report_success(self):
        # A `daecore refresh` that exits nonzero must surface as (rc, 'error') —
        # never (0, 'rebuilt'), which would print a green summary and write the
        # marker over a broken index. (Matches the in-process check=True contract.)
        ns = self._ns()
        calls = []
        run = self._fake_run(
            calls,
            lambda cmd: 3 if 'migrate-schema' in cmd else (2 if 'refresh' in cmd else 0),
        )
        with mock.patch('subprocess.run', side_effect=run):
            rc, action = ns['reconcile_schema'](r'C:\ws')
        self.assertEqual(rc, 2)
        self.assertEqual(action, 'error')
        self.assertTrue(any('refresh' in c for c in calls))  # the rebuild WAS attempted


class SourceHashAndMarkerTests(unittest.TestCase):
    def test_source_hash_none_for_published_spec(self):
        self.assertIsNone(up._source_tree_hash('daecore'))  # not a local tree

    def test_source_hash_stable_then_content_and_rename_sensitive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'src' / 'daecore').mkdir(parents=True)
            leaf = root / 'src' / 'daecore' / 'a.py'
            leaf.write_text('x = 1\n', encoding='utf-8')
            (root / 'pyproject.toml').write_text('[project]\n', encoding='utf-8')
            h1 = up._source_tree_hash(str(root))
            self.assertEqual(h1, up._source_tree_hash(str(root)))      # deterministic
            leaf.write_text('x = 2\n', encoding='utf-8')
            self.assertNotEqual(h1, up._source_tree_hash(str(root)))   # content folded in
            leaf.write_text('x = 1\n', encoding='utf-8')
            restored = up._source_tree_hash(str(root))
            self.assertEqual(h1, restored)
            leaf.rename(root / 'src' / 'daecore' / 'b.py')
            self.assertNotEqual(restored, up._source_tree_hash(str(root)))  # path folded in

    def test_marker_round_trip_and_none_never_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / 'update-state.json'
            with mock.patch.object(up, '_update_marker_path', return_value=marker):
                up._write_update_marker('abc123', '0.2.0', 'C:/v/daecore')
                self.assertEqual(
                    up._read_update_marker(),
                    {'source_hash': 'abc123', 'version': '0.2.0', 'venv': 'C:/v/daecore'},
                )
                marker.unlink()
                up._write_update_marker(None, '0.3.0', 'C:/v/daecore')  # published -> no-op
                self.assertFalse(marker.exists())
                self.assertEqual(up._read_update_marker(), {})  # absent reads as {}

    def test_source_hash_covers_non_python_package_data(self):
        # A template/json/asset-only change MUST move the fingerprint, or the
        # no-op path would skip shipping it (Codex F1).
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'src' / 'daecore' / 'setup' / 'templates').mkdir(parents=True)
            (root / 'src' / 'daecore' / '__init__.py').write_text('x = 1\n', encoding='utf-8')
            tpl = root / 'src' / 'daecore' / 'setup' / 'templates' / 'AGENTS.md'
            tpl.write_text('v1\n', encoding='utf-8')
            (root / 'pyproject.toml').write_text('[project]\n', encoding='utf-8')
            before = up._source_tree_hash(str(root))
            tpl.write_text('v2\n', encoding='utf-8')   # data-only edit, no *.py change
            self.assertNotEqual(before, up._source_tree_hash(str(root)))


class IsUpToDateTests(unittest.TestCase):
    def _plan(self, **kw):
        base = dict(
            venv_root=Path('C:/u/pipx/venvs/daecore'),
            install_spec='C:/src',
            current_version='0.1.0',
            workspace=Path('C:/ws'),
            stored_schema_version=None,
        )
        base.update(kw)
        return up.UpdatePlan(**base)

    def _marker(self, plan, **over):
        m = {'source_hash': 'HASH', 'venv': str(plan.venv_root)}
        m.update(over)
        return m

    def test_published_spec_never_current(self):
        self.assertFalse(up._is_up_to_date(self._plan(), 'dc', None))

    def test_hash_mismatch_not_current(self):
        plan = self._plan()
        with mock.patch.object(up, '_read_update_marker', return_value=self._marker(plan, source_hash='OTHER')):
            self.assertFalse(up._is_up_to_date(plan, 'dc', 'HASH'))

    def test_marker_from_other_venv_not_current(self):
        plan = self._plan()
        with mock.patch.object(up, '_read_update_marker',
                               return_value={'source_hash': 'HASH', 'venv': 'C:/some/other/venv'}):
            self.assertFalse(up._is_up_to_date(plan, 'dc', 'HASH'))

    def test_all_current_true(self):
        from daecore import storage
        plan = self._plan(stored_schema_version=str(storage.SCHEMA_VERSION))
        with mock.patch.object(up, '_read_update_marker', return_value=self._marker(plan)), \
             mock.patch.object(up, '_templates_current', return_value=True):
            self.assertTrue(up._is_up_to_date(plan, 'dc', 'HASH'))

    def test_schema_drift_not_current(self):
        plan = self._plan(stored_schema_version='0.0-stale')
        with mock.patch.object(up, '_read_update_marker', return_value=self._marker(plan)), \
             mock.patch.object(up, '_templates_current', return_value=True):
            self.assertFalse(up._is_up_to_date(plan, 'dc', 'HASH'))

    def test_stale_templates_not_current(self):
        from daecore import storage
        plan = self._plan(stored_schema_version=str(storage.SCHEMA_VERSION))
        with mock.patch.object(up, '_read_update_marker', return_value=self._marker(plan)), \
             mock.patch.object(up, '_templates_current', return_value=False):
            self.assertFalse(up._is_up_to_date(plan, 'dc', 'HASH'))

    def test_no_workspace_skips_workspace_checks(self):
        plan = self._plan(workspace=None)
        with mock.patch.object(up, '_read_update_marker', return_value=self._marker(plan)):
            self.assertTrue(up._is_up_to_date(plan, 'dc', 'HASH'))


if __name__ == '__main__':
    unittest.main()
