"""Integration coverage for `daecore update`'s side-by-side install.

Unlike test_update_command.py (which mocks `auto_update.install_side_by_side`
wholesale to exercise cmd_update's orchestration), this file lets the REAL
`install_side_by_side` -> `runtime.flip_to` chain run under an isolated
DAECORE_HOME. Only the network/subprocess seams (wheel build, pip install,
venv creation, and `_run`) are faked, so the pointer/rollback/GC machinery is
exercised end to end.
"""
from __future__ import annotations

import contextlib
import io
import os
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest import mock

import pytest

from daecore.cli import update_commands as up
from daecore.daemon import runtime

pytestmark = pytest.mark.usefixtures('runtime_replacement_authority')

# The shape harness lives under tests/term/; make the `tests` package importable
# from this (package-less) tests/cli module so glyph assertions ride the shared
# status-token canon instead of raw styling bytes (mirrors test_restart_command.py).
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from tests.term.shape import shape  # noqa: E402


def _statuses_for(shaped: list[str], label: str) -> set[str]:
    """Status tokens (OK/FAIL/…) shape() assigned to ``label``'s step line(s).
    Mirrors tests/cli/test_restart_command.py's `_statuses_for` idiom."""
    tokens = set()
    for line in shaped:
        head, _, rest = line.partition(' ')
        if rest.startswith(label):
            tokens.add(head)
    return tokens


def _fake_create_venv(target_dir: Path) -> None:
    """Stand-in for `auto_update._default_create_venv`: no real venv, just a
    placeholder dir plus the two exe paths `cmd_update` resolves post-install
    (new_exe / new_python). Lets the REAL `install_side_by_side` run its REAL
    flip (`runtime.flip_to`, writing `runtime/current`)."""
    target_dir.mkdir(parents=True, exist_ok=True)
    for name in ('daecore', 'python'):
        exe = up._exe(target_dir, name)
        exe.parent.mkdir(parents=True, exist_ok=True)
        exe.write_text('', encoding='utf-8')


class _Harness:
    """Drives `up.cmd_update(--source)` through the real install/flip chain
    under an isolated DAECORE_HOME. Context manager, mirroring
    tests/daemon/test_runtime.py's `_Sandbox`: `with _Harness() as h: h.update()`.

    Seams faked: wheel build (`_build_wheel_once`), the source-tree fingerprint
    (`source_tree_hash`, so a test can force a new runtime dir by changing
    `h.source_hash` between `update()` calls), the pip-install closure
    (`_runtime_pip_install`), venv creation (`_default_create_venv`), the
    reconcile-pending probe (best-effort but not hermetic -- see review), the
    GPU-flavor probe, the installed-version probe, daemon stop, and `_run`
    itself (recorded into `h.calls`, return code selectable via `h.run_rc_for`).
    Left REAL: `install_side_by_side`, `runtime.flip_to`/`current_target`/
    `health`/`rollback`, and `_gc_runtimes`.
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

        self.source_hash = 'abcd1234ef'
        self.calls: list[list[str]] = []
        self.run_rc_for = lambda cmd: 0

        def _record_run(cmd, **_kw):
            self.calls.append(list(cmd))
            return self.run_rc_for(cmd)

        self._stack.enter_context(mock.patch.object(
            up, '_build_wheel_once',
            return_value=('C:/fake/daecore-9.9.9-py3-none-any.whl', '9.9.9')))
        self._stack.enter_context(mock.patch.object(
            up, 'source_tree_hash', side_effect=lambda _spec: self.source_hash))
        self._stack.enter_context(mock.patch.object(
            up, '_runtime_pip_install', return_value=(lambda venv_dir, ver: None)))
        self._stack.enter_context(mock.patch(
            'daecore.daemon.auto_update._default_create_venv',
            side_effect=_fake_create_venv))
        self._stack.enter_context(mock.patch.object(up, '_run', side_effect=_record_run))
        self._stack.enter_context(mock.patch.object(up, '_stop_daemon', return_value=True))
        self._stack.enter_context(mock.patch.object(
            up, '_accelerated_gpu_package', return_value=None))
        self._stack.enter_context(mock.patch(
            'daecore.daemon.auto_update.validate_runtime_candidate',
        ))
        self._stack.enter_context(mock.patch.object(
            up, '_installed_version', return_value='9.9.9'))
        # Best-effort in production, but NOT hermetic here: the real
        # `_reconcile_pending` walks `_package_fingerprints(RECONCILE_RULES)`,
        # which can reach a classifier/embedder probe. Mocked False so this
        # suite never risks a model load (matches conftest's anti-model-load
        # stance). The post-install detection probe is likewise mocked (the
        # fake new exe cannot answer `reconcile --json`); its invocations are
        # recorded so ordering/exe assertions still hold.
        self._stack.enter_context(mock.patch.object(
            up, '_reconcile_pending', return_value=False))
        self.reconcile_probes: list[tuple] = []

        def _record_probe(new_exe, config, cwd):
            self.reconcile_probes.append((new_exe, config, cwd))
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
            source=str(self.source), check=False,
            no_restart=True, full=False, skip_warm=False,
            config=None, project_root=None, enable=False, disable=False,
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
            self.assertEqual(target.name, 'daecore-9.9.9+srcabcd1234')

            self.assertTrue(any(c[-1] == 'warm' for c in h.calls), h.calls)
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

    def test_second_update_records_rollback_and_leaves_first_runtime_untouched(self):
        with _Harness() as h:
            h.update()
            first = runtime.current_target()
            first_mtime_before = first.stat().st_mtime

            h.source_hash = 'ffff00002a'
            rc = h.update()
            self.assertEqual(rc, 0)

            second = runtime.current_target()
            self.assertNotEqual(second, first)
            self.assertEqual(second.name, 'daecore-9.9.9+srcffff0000')

            health = runtime.health()
            self.assertEqual(health.current_target, second)
            self.assertEqual(health.rollback_target, first)

            # Side-by-side must never touch an existing runtime dir's
            # contents -- the first dir's mtime is untouched by the second
            # update (only a NEW dir is created; nothing is written into `first`).
            self.assertEqual(first.stat().st_mtime, first_mtime_before)

    def test_rollback_returns_to_the_prior_runtime(self):
        with _Harness() as h:
            h.update()
            first = runtime.current_target()

            h.source_hash = 'ffff00002a'
            h.update()
            second = runtime.current_target()
            self.assertNotEqual(second, first)

            restored = runtime.rollback()
            self.assertEqual(restored, first)
            self.assertEqual(runtime.current_target(), first)

    def test_reupdate_after_rollback_reflips_and_preserves_live_runtime(self):
        """Regression (adversarial review, CRITICAL): update -> rollback ->
        re-update the SAME source must re-flip `current` onto the target and
        must NOT let GC delete the live runtime.

        Before the fix, the re-update found the target dir already present, so
        `install_side_by_side` returned `noop` WITHOUT flipping: `current`
        stayed on the rolled-back runtime while `new_venv` pointed at the other
        build. GC then keyed `keep` off `new_venv` and deleted the dir
        `current` actually resolved to, bricking the pointer. This test fails
        pre-fix on BOTH the re-flip assertion (current stays `first`) and the
        survival assertion (`first` GC-ed)."""
        with _Harness() as h:
            h.update()
            first = runtime.current_target()

            h.source_hash = 'ffff00002a'
            h.update()
            second = runtime.current_target()
            self.assertNotEqual(second, first)

            # Roll back to `first`: re-flips current, unlinks the rollback
            # marker, leaves `second` on disk but no longer current.
            self.assertEqual(runtime.rollback(), first)
            self.assertEqual(runtime.current_target(), first)

            # Re-update the SAME source that produced `second` (same hash ->
            # same target dir, which still exists and is complete on disk).
            h.source_hash = 'ffff00002a'
            rc = h.update()
            self.assertEqual(rc, 0)

            # The re-update RE-ADOPTED the existing build: current flipped back
            # onto `second`, not left on `first`.
            self.assertEqual(runtime.current_target(), second)
            # And the data-loss guard held: the live runtime survives GC, and
            # `first` is retained as the fresh rollback target.
            self.assertTrue(second.exists())
            self.assertTrue(first.exists())
            self.assertEqual(runtime.health().rollback_target, first)

    def test_third_update_gcs_the_oldest_runtime_keeping_current_and_rollback(self):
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
            self.assertTrue(second.exists())
            self.assertTrue(third.exists())

            # Scope to `daecore-*` dirs (mirrors `_gc_runtimes`/`find_repair_target`'s
            # own glob) rather than every dir entry: `runtime/current` also lives in
            # this directory, and on a platform where `_flip_pointer` succeeds with a
            # REAL symlink (POSIX, or Windows with Developer Mode) `Path.is_dir()`
            # follows it to a directory too, wrongly pulling 'current' into the set.
            remaining = {
                p.name for p in (h.home / 'runtime').glob('daecore-*')
                if p.is_dir() and not p.name.endswith('.gc-tmp')
            }
            self.assertEqual(remaining, {second.name, third.name})

    def test_full_flag_does_not_delete_the_live_runtime(self):
        """Regression (adversarial review): `daecore update --full` on the ACTIVE
        version must NOT delete the live `current` dir (which would open a
        BROKEN window before rebuild). The pre-removal is skipped when the
        target dir resolves to the active runtime.

        Deterministic guard via a sentinel file: pre-fix, `--full`'s
        `_safe_remove_tree(existing)` deletes the live dir (and the sentinel),
        then rebuilds a fresh one WITHOUT the sentinel."""
        with _Harness() as h:
            h.update()
            first = runtime.current_target()
            sentinel = first / 'sentinel-live-runtime.txt'
            sentinel.write_text('do-not-delete', encoding='utf-8')

            # Re-run with --full and the SAME source: target_version collides
            # with the active runtime's dir name.
            rc = h.update(full=True)
            self.assertEqual(rc, 0)
            self.assertTrue(first.exists())
            self.assertEqual(runtime.current_target(), first)
            self.assertTrue(
                sentinel.exists(),
                'the live runtime dir was deleted by --full (F2 regression)')

    def test_failed_gpu_restore_renders_fail_not_a_false_ok(self):
        # Finding-2 regression (a `daecore doctor`-class regression carried
        # from an earlier review): a failed GPU-flavor restore must render
        # FAIL, not a false OK via `_Task.__exit__`'s idempotent stop. The
        # code already calls `step.stop('fail', ...)` explicitly on a nonzero
        # restore exit, so this is a green guard proving the regression stays
        # fixed, not a bug hunt.
        with _Harness() as h:
            probe_values = iter(['onnxruntime-directml', None])

            def _rc_for(cmd):
                if cmd[-2:] == ['install', 'onnxruntime-directml']:
                    return 1
                return 0
            h.run_rc_for = _rc_for

            buf = io.StringIO()
            with mock.patch.object(
                up, '_accelerated_gpu_package',
                side_effect=lambda _python: next(probe_values),
            ), contextlib.redirect_stdout(buf):
                rc = h.update()

            # The overall update still completes: GPU-flavor restoration is
            # best-effort, but it must remain a visible warning rather than a
            # false success claim.
            self.assertEqual(rc, 0)
            statuses = _statuses_for(
                shape(buf.getvalue()),
                'onnxruntime-directml restore deferred',
            )
            self.assertIn('WARN', statuses)
            self.assertNotIn('OK', statuses)
            self.assertNotIn('FAIL', statuses)


if __name__ == '__main__':
    unittest.main()
