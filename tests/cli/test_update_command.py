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
        base = {'source': None, 'check': False, 'no_refresh': False}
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

    def _run_full(self, *, stored, new, no_refresh=False, workspace=True,
                  gpu_probes=(None, None)):
        calls = []
        lock_present_during_install = []
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            lock = ws / 'update.lock'
            if workspace:
                (ws / 'daecore.toml').write_text('', encoding='utf-8')

            def _record(cmd, **_kw):
                calls.append(cmd)
                if 'install' in cmd and '--force' in cmd:
                    lock_present_during_install.append(lock.exists())
                return 0

            with mock.patch.object(up, '_venv_root', return_value=Path('C:/u/pipx/venvs/daecore')), \
                 mock.patch.object(up, '_stored_index_schema_version', return_value=stored), \
                 mock.patch.object(up, '_new_schema_version', return_value=new), \
                 mock.patch.object(up, '_stop_daemon', return_value=True), \
                 mock.patch.object(up, '_needs_detached_handoff', return_value=False), \
                 mock.patch.object(up, '_update_lock_path', return_value=lock), \
                 mock.patch.object(up, '_accelerated_gpu_package', side_effect=list(gpu_probes)), \
                 mock.patch('shutil.which', return_value='pipx'), \
                 mock.patch.object(up.Path, 'cwd', return_value=ws), \
                 mock.patch.object(up, '_run', side_effect=_record):
                rc = up.cmd_update(self._args(no_refresh=no_refresh))
            lock_gone_after = not lock.exists()
        return rc, calls, lock_present_during_install, lock_gone_after

    def test_schema_bump_triggers_refresh(self):
        rc, calls, _, _ = self._run_full(stored='11', new='12')
        self.assertEqual(rc, 0)
        self.assertTrue(any(c[1:] == ['install', '--force', 'daecore'] for c in calls))
        self.assertTrue(any(c[-1] == 'refresh' for c in calls))

    def test_same_schema_skips_refresh(self):
        rc, calls, _, _ = self._run_full(stored='12', new='12')
        self.assertEqual(rc, 0)
        self.assertFalse(any(c[-1] == 'refresh' for c in calls))

    def test_no_refresh_flag_defers_even_on_bump(self):
        rc, calls, _, _ = self._run_full(stored='11', new='12', no_refresh=True)
        self.assertEqual(rc, 0)
        self.assertFalse(any(c[-1] == 'refresh' for c in calls))

    def test_no_workspace_skips_workspace_steps(self):
        rc, calls, _, _ = self._run_full(stored=None, new='12', workspace=False)
        self.assertEqual(rc, 0)
        flat = [c[-1] for c in calls]
        self.assertNotIn('refresh', flat)
        self.assertNotIn('install', [c[-1] for c in calls if c[0] != 'pipx'])

    def test_update_lock_held_during_install_and_released_after(self):
        # The launcher refuses relay spawns while the lock exists — it must
        # cover the install window and never outlive the update.
        rc, _calls, lock_during, lock_gone = self._run_full(stored='12', new='12')
        self.assertEqual(rc, 0)
        self.assertEqual(lock_during, [True])
        self.assertTrue(lock_gone)

    def test_clobbered_gpu_flavor_is_restored_after_install(self):
        # pipx's --force-reinstall cascades to dependencies: a transitive
        # plain-onnxruntime reinstall silently replaces a DirectML/CUDA wheel.
        rc, calls, _, _ = self._run_full(
            stored='12', new='12',
            gpu_probes=('onnxruntime-directml', None),
        )
        self.assertEqual(rc, 0)
        self.assertTrue(any(
            c[-3:] == ['--force-reinstall', '--no-deps', 'onnxruntime-directml']
            for c in calls
        ))

    def test_surviving_gpu_flavor_is_not_reinstalled(self):
        rc, calls, _, _ = self._run_full(
            stored='12', new='12',
            gpu_probes=('onnxruntime-directml', 'onnxruntime-directml'),
        )
        self.assertEqual(rc, 0)
        self.assertFalse(any('--no-deps' in c for c in calls))


class DetachedHandoffTests(unittest.TestCase):
    """The Windows path: the install phase must leave this process."""

    def _args(self, **kw):
        base = {'source': None, 'check': False, 'no_refresh': False}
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
            'stored_schema_version': '11',
            'no_refresh': False,
            'update_lock': 'C:\\u\\.daecore\\update.lock',
        }
        base.update(kw)
        return base

    def test_rendered_script_compiles_and_embeds_config(self):
        src = up._render_handoff_script(self._cfg())
        compile(src, '<handoff>', 'exec')
        self.assertIn('pipx.exe', src)
        self.assertIn('venvs\\\\daecore', src)  # JSON-escaped Windows path
        self.assertIn("'install', '--force'", src)
        # The hardening trio: update lock held for the window, GPU flavor
        # captured/restored around the dependency reinstall, wheel pre-built
        # once for pipx's two install passes.
        self.assertIn('update_lock', src)
        self.assertIn('accelerated_gpu_package', src)
        self.assertIn("'wheel', '--no-deps'", src)

    def test_rendered_script_round_trips_config(self):
        import json as _json
        cfg = self._cfg()
        src = up._render_handoff_script(cfg)
        embedded = src.split("r'''", 1)[1].split("'''", 1)[0]
        self.assertEqual(_json.loads(embedded), cfg)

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


if __name__ == '__main__':
    unittest.main()
