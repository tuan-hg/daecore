"""Integration coverage for `daecore update`'s side-by-side install.

Unlike test_update_command.py, this file lets the real staging ->
`activation.run_update_transition` -> `runtime.flip_to` chain run under an
isolated DAECORE_HOME. Only the network/process seams (wheel build, pip
install, venv creation, and the subprocesses the CLI and the activation owner
spawn) are faked; staging, journal, pointer, and GC stay real.
"""
from __future__ import annotations

import contextlib
import io
import os
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from daecore.cli import update_commands as up
from daecore.daemon import activation, runtime, update

pytestmark = pytest.mark.usefixtures('runtime_replacement_authority')

def _fake_create_venv(target_dir: Path) -> None:
    """Create the executable and candidate-relay paths used by the real install flow."""
    target_dir.mkdir(parents=True, exist_ok=True)
    for name in ('daecore', 'python'):
        exe = up._exe(target_dir, name)
        exe.parent.mkdir(parents=True, exist_ok=True)
        exe.write_text('', encoding='utf-8')
    parts = ('Lib',) if os.name == 'nt' else ('lib', 'python3.12')
    site = target_dir.joinpath(*parts, 'site-packages')
    relay = site / 'daecore' / 'relay.py'
    relay.parent.mkdir(parents=True, exist_ok=True)
    (relay.parent / '__init__.py').write_text('', encoding='utf-8')
    # Distinct per runtime so a test can tell WHICH runtime's relay was published.
    relay.write_text(f'# candidate stable relay {target_dir.name}\n', encoding='utf-8')
    dist_info = site / 'daecore-9.9.9.dist-info'
    dist_info.mkdir(parents=True, exist_ok=True)
    (dist_info / 'METADATA').write_text('Version: 9.9.9\n', encoding='utf-8')
    (dist_info / 'RECORD').write_text('daecore/__init__.py,,\n', encoding='utf-8')


class _Harness:
    """Drives `up.cmd_update(--source)` through the real staging/activation
    chain under an isolated DAECORE_HOME. Context manager, mirroring
    tests/daemon/test_runtime.py's `_Sandbox`: `with _Harness() as h: h.update()`.

    Seams faked: wheel build (`_build_wheel_once`), the source-tree fingerprint
    (`source_tree_hash`, so a test can force a new runtime dir by changing
    `h.source_hash` between `update()` calls), the pip-install closure
    (`_runtime_pip_install`), venv creation (`_default_create_venv`), the
    reconcile-pending probe, the GPU-flavor probe, the installed-version
    probe, the daemon-liveness / stop / wait boundary, and both subprocess
    spawners -- the CLI's `_run` and the activation owner's `subprocess.run`
    -- which record into `h.calls` with return codes selectable via
    `h.run_rc_for`.
    Left REAL: `install_side_by_side`, `activation.run_update_transition` and
    its journal, `runtime.flip_to`/`current_target`/`health`, and
    `activation.gc_runtimes`.
    """

    def __enter__(self) -> _Harness:
        self._stack = contextlib.ExitStack()
        tmp = Path(self._stack.enter_context(tempfile.TemporaryDirectory()))
        self.home = tmp / 'daecore-home'
        self.home.mkdir()
        self.workspace = tmp / 'workspace'
        self.workspace.mkdir()
        (self.workspace / 'daecore.toml').write_text('', encoding='utf-8')
        self.source = tmp / 'source-tree'
        self.source.mkdir()
        (self.source / 'pyproject.toml').write_text('[project]\n', encoding='utf-8')

        lifecycle_env = (
            {'LOCALAPPDATA': str(tmp / 'local-app-data')}
            if os.name == 'nt'
            else {'XDG_RUNTIME_DIR': str(tmp / 'xdg-runtime')}
        )
        self._stack.enter_context(mock.patch.dict(os.environ, {
            'DAECORE_HOME': str(self.home),
            'HOME': str(tmp / 'user-home'),
            'USERPROFILE': str(tmp / 'user-home'),
            **lifecycle_env,
        }, clear=False))
        expected_runtime_root = self.home / 'runtime'
        assert update.default_runtime_root().resolve() == expected_runtime_root.resolve()
        assert not expected_runtime_root.exists()

        self.source_hash = 'abcd1234ef'
        self.calls: list[list[str]] = []
        self.run_rc_for = lambda cmd: 0
        # Armed by a test to fail ONE activation after staging completes.
        self.stop_daemon_error: Exception | None = None

        def _record_run(cmd, **_kw):
            self.calls.append(list(cmd))
            return self.run_rc_for(cmd)

        real_subprocess_run = activation.subprocess.run
        # Resolved, because a temp dir can arrive as an 8.3 short path while
        # the runtime root the CLI builds renders the long form.
        candidate_root = expected_runtime_root.resolve()

        def _record_subprocess(cmd, **kw):
            """Stand in for the activation owner's process boundary.

            Provider overlay installs and model preparation both spawn the
            CANDIDATE interpreter, so recording those keeps the ordering and
            executable assertions real without a runnable venv. Every other
            spawn reaching this module-level seam (the workspace and revision
            git probes) stays real, so faking one boundary cannot silently
            rewrite an unrelated one.
            """
            argv = list(cmd)
            try:
                spawns_candidate = Path(argv[0]).resolve().is_relative_to(candidate_root)
            except (IndexError, OSError, ValueError):
                spawns_candidate = False
            if not spawns_candidate:
                return real_subprocess_run(cmd, **kw)
            self.calls.append(argv)
            return SimpleNamespace(
                returncode=self.run_rc_for(argv), stdout='', stderr='',
            )

        def _stop_daemon(**_kw):
            if self.stop_daemon_error is not None:
                error, self.stop_daemon_error = self.stop_daemon_error, None
                raise error
            return False

        self._stack.enter_context(mock.patch.object(
            activation.subprocess, 'run', side_effect=_record_subprocess))
        self._stack.enter_context(mock.patch.object(
            activation, 'request_daemon_stop', side_effect=_stop_daemon))
        self._stack.enter_context(mock.patch.object(
            activation, 'wait_for_daemon_absence', return_value=None))
        self._stack.enter_context(mock.patch.object(
            activation, '_default_snapshot_alive', return_value=False))
        self._stack.enter_context(mock.patch.object(
            up, '_build_wheel_once',
            return_value=('C:/fake/daecore-9.9.9-py3-none-any.whl', '9.9.9')))
        self._stack.enter_context(mock.patch.object(
            up, 'source_tree_hash', side_effect=lambda _spec: self.source_hash))
        self._stack.enter_context(mock.patch.object(
            up, '_runtime_pip_install', return_value=(lambda venv_dir, ver: None)))
        self.create_venv = self._stack.enter_context(mock.patch(
            'daecore.daemon.update._default_create_venv',
            side_effect=_fake_create_venv))
        self._stack.enter_context(mock.patch.object(up, '_run', side_effect=_record_run))
        self._stack.enter_context(mock.patch(
            'daecore.inference.accelerator.inspect_runtime_identity',
            return_value=('cpu', '1.24.4')))
        self._stack.enter_context(mock.patch(
            'daecore.inference.accelerator.verify_runtime_provider',
            return_value=(True, '')))
        self._stack.enter_context(mock.patch(
            'daecore.daemon.update.validate_runtime_candidate',
        ))
        self._stack.enter_context(mock.patch.object(
            up, '_refresh_stable_launcher', return_value=None,
        ))
        self._stack.enter_context(mock.patch.object(
            up, '_installed_version', return_value='9.9.9'))
        self._stack.enter_context(mock.patch(
            'daecore.daemon.identity.runtime_version_for_install',
            return_value='9.9.9',
        ))
        # The exact-runtime detection probe is mocked because the fake new exe
        # cannot answer `_drift-plan`; its invocations are still recorded so
        # ordering, executable, and cwd assertions remain real.
        self._stack.enter_context(mock.patch.object(
            up, '_templates_current', return_value=True))
        self.reconcile_probes: list[tuple] = []

        def _record_probe(new_exe, cwd, *, expected_version=None):
            self.reconcile_probes.append((new_exe, cwd))
            return []

        self._stack.enter_context(mock.patch.object(
            up, '_remaining_reconcile_rules', side_effect=_record_probe))
        self._stack.enter_context(mock.patch.object(
            up.Path, 'cwd', return_value=self.workspace))
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self._stack.close()
        return False

    def update(self, **kw) -> int:
        base = dict(
            source=str(self.source),
            no_restart=True, skip_models=False,
            enable=False, disable=False,
        )
        base.update(kw)
        return up.cmd_update(Namespace(**base))


class SideBySideUpdateIntegrationTests(unittest.TestCase):
    def test_single_update_flips_runtime_and_orders_steps_through_new_exe(self):
        with _Harness() as h:
            rc = h.update()
            self.assertEqual(rc, 0)

            target = runtime.current_target()
            self.assertIsNotNone(target)
            self.assertEqual(target.name, 'daecore-9.9.9+srcabcd1234ef')

            self.assertTrue(any(c[-2:] == ['models', 'prepare'] for c in h.calls), h.calls)
            # Decoupled: no reconcile subprocess ever spawns; only the
            # plan-only detection probe runs, and through the NEW exe so the
            # hint reflects the installed code's fingerprints.
            self.assertFalse(any(c[-1] == 'reconcile' for c in h.calls), h.calls)
            new_exe = str(up._exe(target, 'daecore'))
            setup_call = next(
                c for c in h.calls
                if c[-4:] == ['setup', '--refresh-templates', '--yes', '--force']
            )
            self.assertEqual(setup_call[0], new_exe)
            self.assertEqual([p[0] for p in h.reconcile_probes], [new_exe])

    def test_second_update_promotes_a_new_runtime_and_closes_the_rollback_window(self):
        """A committed activation ends the predecessor's protection: the
        rollback marker is consumed and the old runtime becomes eligible for
        ordinary collection. Operator-chosen rollback is not a product
        surface -- a defect is corrected by applying a newer release."""
        with _Harness() as h:
            h.update()
            first = runtime.current_target()

            h.source_hash = 'ffff00002a'
            rc = h.update()
            self.assertEqual(rc, 0)

            second = runtime.current_target()
            self.assertNotEqual(second, first)
            self.assertEqual(second.name, 'daecore-9.9.9+srcffff00002a')

            health = runtime.health()
            self.assertEqual(health.current_target, second)
            self.assertFalse(health.has_rollback)
            self.assertIsNone(health.rollback_target)
            self.assertFalse((h.home / 'runtime' / 'current.rollback').exists())
            self.assertTrue(first.exists(), 'one predecessor gets a process-safety grace')

    def test_two_updates_keep_the_stable_relay_current_and_outside_collected_runtimes(self):
        """Hosts run the relay from a stable path that no runtime GC sweeps.

        Every promotion must republish the promoted runtime's relay there, and
        the relay's own spawn ladder must resolve the promoted interpreter, so
        a relay that outlives two promotions still recovers a daemon after the
        runtime it was born with is collected.
        """
        from daecore import relay
        from daecore.paths import relay_script_path

        with _Harness() as h:
            h.update()
            first = runtime.current_target()
            stable = relay_script_path(h.home)
            self.assertTrue(stable.is_file())
            self.assertFalse(stable.resolve().is_relative_to((h.home / 'runtime').resolve()))
            self.assertIn(first.name, stable.read_text(encoding='utf-8'))

            h.source_hash = 'ffff00002a'
            h.update()
            second = runtime.current_target()
            self.assertIn(second.name, stable.read_text(encoding='utf-8'))
            self.assertNotIn(first.name, stable.read_text(encoding='utf-8'))
            self.assertEqual(
                relay._current_runtime_python(),
                up._exe(second, 'python'),
                'the relay spawn ladder must select the promoted runtime',
            )

            h.source_hash = '11112222bb'
            h.update()
            third = runtime.current_target()
            self.assertFalse(first.exists(), 'the original runtime is collected')
            self.assertTrue(stable.is_file(), 'collection never touches the stable relay')
            self.assertIn(third.name, stable.read_text(encoding='utf-8'))
            self.assertEqual(relay._current_runtime_python(), up._exe(third, 'python'))

    def test_retry_after_a_failed_activation_reuses_the_staged_runtime(self):
        """An activation that fails AFTER staging leaves a complete candidate
        on disk. The retry must reuse that build rather than rebuild it, and
        the reused dir must survive the commit's collection sweep."""
        with _Harness() as h:
            h.stop_daemon_error = RuntimeError('daemon refused to stop')
            self.assertNotEqual(h.update(), 0)

            # Nothing was promoted, but the proven candidate stayed on disk.
            self.assertIsNone(runtime.current_target())
            staged = h.home / 'runtime' / 'daecore-9.9.9+srcabcd1234ef'
            self.assertTrue(staged.is_dir())
            builds_after_first = h.create_venv.call_count

            rc = h.update()

            self.assertEqual(rc, 0)
            # Resolve both sides: the harness home may arrive as an 8.3 short
            # path while the pointer readback renders the long form.
            self.assertEqual(runtime.current_target().resolve(), staged.resolve())
            self.assertTrue(staged.is_dir(), 'the live runtime was collected')
            self.assertEqual(
                h.create_venv.call_count, builds_after_first,
                'the retry rebuilt a candidate it should have reused')

    def test_third_update_keeps_only_the_active_runtime_and_one_predecessor(self):
        with _Harness() as h:
            h.update()
            first = runtime.current_target()

            h.source_hash = 'ffff00002a'
            h.update()
            second = runtime.current_target()

            h.source_hash = '11112222bb'
            rc = h.update()
            self.assertEqual(rc, 0)
            third = runtime.current_target()

            self.assertFalse(first.exists(), 'oldest runtime dir should have been GC-ed')
            self.assertTrue(second.exists(), 'one predecessor survives until the next commit')
            self.assertTrue(third.exists())

            # Scope to `daecore-*` dirs (mirrors `gc_runtimes`/`find_repair_target`'s
            # own glob) rather than every dir entry: `runtime/current` also lives in
            # this directory, and on a platform where `_flip_pointer` succeeds with a
            # REAL symlink (POSIX, or Windows with Developer Mode) `Path.is_dir()`
            # follows it to a directory too, wrongly pulling 'current' into the set.
            remaining = {
                p.name for p in (h.home / 'runtime').glob('daecore-*')
                if p.is_dir() and not p.name.endswith('.gc-tmp')
            }
            self.assertEqual(remaining, {second.name, third.name})

    def test_same_source_noop_does_not_touch_the_live_runtime(self):
        """A current source tree is a true no-op, not a forced rebuild."""
        with _Harness() as h:
            h.update()
            first = runtime.current_target()
            sentinel = first / 'sentinel-live-runtime.txt'
            sentinel.write_text('do-not-delete', encoding='utf-8')

            rc = h.update()

            self.assertEqual(rc, 0)
            self.assertTrue(first.exists())
            self.assertEqual(runtime.current_target(), first)
            self.assertTrue(
                sentinel.exists(),
                'the live runtime dir was changed by a no-op update')

    def test_failed_gpu_restore_renders_fail_not_a_false_ok(self):
        with _Harness() as h:
            before = runtime.current_target()

            def _rc_for(cmd):
                if cmd[-2:] == ['install', 'onnxruntime-directml==1.24.4']:
                    return 1
                return 0
            h.run_rc_for = _rc_for

            buf = io.StringIO()
            with mock.patch(
                'daecore.inference.accelerator.inspect_runtime_identity',
                return_value=('dml', '1.24.4'),
            ), mock.patch(
                'daecore.inference.accelerator.verify_runtime_provider',
                return_value=(False, 'CPU only'),
            ), contextlib.redirect_stdout(buf):
                rc = h.update()

            self.assertNotEqual(rc, 0)
            self.assertEqual(runtime.current_target(), before)
            self.assertTrue(any(
                cmd[-2:] == ['install', 'onnxruntime-directml==1.24.4']
                for cmd in h.calls
            ))


if __name__ == '__main__':
    unittest.main()
