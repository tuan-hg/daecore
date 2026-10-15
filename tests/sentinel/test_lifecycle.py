"""Unit + real-filesystem tests for sentinel lifecycle.

Named defect classes: scope idempotency (a second disable/enable must be
a no-op, not a duplicate write or an error) and cross-scope composition
(``is_disabled_any`` must go quiet when EITHER user or project scope is
disabled). These exercise the real filesystem under an isolated
``DAECORE_HOME`` (see conftest) rather than mocking ``Path`` — the bugs
this guards against live in the path-resolution + exists() interplay.
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pytest

from daecore.server import boot as server_boot

pytestmark = pytest.mark.usefixtures("control_plane_authority")

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore import enablement as lifecycle  # noqa: E402
from daecore import paths  # noqa: E402
from daecore.relay_support.protocol import STAYS_OFF_NOTICE, TURNED_OFF_NOTICE  # noqa: E402


class _SentinelTestBase(unittest.TestCase):
    """Per-test project root; user scope is isolated by the conftest fixture."""

    def setUp(self) -> None:
        self._project_root = Path(tempfile.mkdtemp(prefix='daecore-sentinel-proj-'))

    def tearDown(self) -> None:
        import shutil
        shutil.rmtree(self._project_root, ignore_errors=True)


class IsolationProofTests(_SentinelTestBase):
    """Confirm the autouse conftest fixture actually redirected the home."""

    def test_user_home_is_redirected_to_tmp(self) -> None:
        # If isolation failed, this resolves to the real ~/.daecore and the
        # remaining tests would mutate live state. Pin it explicitly.
        resolved = lifecycle.user_daecore_home()
        self.assertEqual(resolved, paths.home())
        self.assertNotEqual(resolved, Path.home() / '.daecore')


class DisableEnableTests(_SentinelTestBase):
    """Disable/enable create/remove the sentinel and are idempotent."""

    def test_disable_user_creates_sentinel(self) -> None:
        [result] = lifecycle.disable(scope='user')
        self.assertEqual(result.status, 'created')
        self.assertTrue(result.target_path.exists())
        self.assertTrue(lifecycle.is_disabled(scope='user'))

    def test_disable_user_second_call_is_noop(self) -> None:
        lifecycle.disable(scope='user')
        [result] = lifecycle.disable(scope='user')
        self.assertEqual(result.status, 'noop')
        # Still exactly one sentinel; idempotency must not duplicate or error.
        self.assertTrue(lifecycle.is_disabled(scope='user'))

    def test_enable_user_removes_sentinel(self) -> None:
        lifecycle.disable(scope='user')
        [result] = lifecycle.enable(scope='user')
        self.assertEqual(result.status, 'removed')
        self.assertFalse(result.target_path.exists())
        self.assertFalse(lifecycle.is_disabled(scope='user'))

    def test_enable_user_when_absent_is_noop(self) -> None:
        [result] = lifecycle.enable(scope='user')
        self.assertEqual(result.status, 'noop')
        self.assertFalse(lifecycle.is_disabled(scope='user'))

    def test_disable_then_enable_returns_to_clean_state(self) -> None:
        lifecycle.disable(scope='user')
        lifecycle.enable(scope='user')
        self.assertFalse(lifecycle.is_disabled(scope='user'))

    def test_disable_project_second_call_is_noop(self) -> None:
        [first] = lifecycle.disable(scope='project', project_root=self._project_root)
        [second] = lifecycle.disable(scope='project', project_root=self._project_root)
        self.assertEqual((first.status, second.status), ('created', 'noop'))
        self.assertTrue(lifecycle.is_disabled(scope='project', project_root=self._project_root))

    def test_disable_then_enable_project_returns_to_clean_state(self) -> None:
        lifecycle.disable(scope='project', project_root=self._project_root)
        lifecycle.enable(scope='project', project_root=self._project_root)
        self.assertFalse(lifecycle.is_disabled(scope='project', project_root=self._project_root))

    def test_disable_writes_valid_json_body(self) -> None:
        [result] = lifecycle.disable(scope='user')
        body = json.loads(result.target_path.read_text(encoding='utf-8'))
        self.assertEqual(set(body), {'disabled_at', '_daecore_owned'})
        self.assertEqual(body['_daecore_owned'], 'lifecycle.disable-sentinel@1')


class ScopeCompositionTests(_SentinelTestBase):
    """is_disabled_any composes user OR project scope."""

    def test_any_false_when_neither_disabled(self) -> None:
        self.assertFalse(lifecycle.is_disabled_any(project_root=self._project_root))

    def test_any_true_when_only_user_disabled(self) -> None:
        lifecycle.disable(scope='user')
        self.assertTrue(lifecycle.is_disabled_any(project_root=self._project_root))

    def test_any_true_when_only_project_disabled(self) -> None:
        lifecycle.disable(scope='project', project_root=self._project_root)
        self.assertTrue(lifecycle.is_disabled_any(project_root=self._project_root))

    def test_any_ignores_project_when_no_root_given(self) -> None:
        # Project sentinel exists, but is_disabled_any without a root only
        # consults user scope — so it stays False.
        lifecycle.disable(scope='project', project_root=self._project_root)
        self.assertFalse(lifecycle.is_disabled_any())

    def test_disable_all_creates_both_scopes(self) -> None:
        results = lifecycle.disable(scope='all', project_root=self._project_root)
        statuses = {r.scope: r.status for r in results}
        self.assertEqual(statuses, {'user': 'created', 'project': 'created'})
        self.assertTrue(lifecycle.is_disabled_any(project_root=self._project_root))

    def test_disable_all_without_root_raises(self) -> None:
        # scope='all' needs a project_root to locate the project leg; absent
        # one, disable() fails loud rather than silently disabling only user
        # scope — consistent with sentinel_path() and the disable() contract.
        for project_root in ({}, {'project_root': None}):
            with self.assertRaises(ValueError):
                lifecycle.disable(scope='all', **project_root)

    def test_disable_project_without_root_raises(self) -> None:
        with self.assertRaises(ValueError):
            lifecycle.disable(scope='project')

    def test_enable_all_without_root_raises(self) -> None:
        # enable() is symmetric with disable() on the project-root requirement.
        with self.assertRaises(ValueError):
            lifecycle.enable(scope='all')


class SentinelStateTests(_SentinelTestBase):
    """Three-state probe: enabled / disabled / indeterminate.

    The CLI dispatch gate fails closed on ``indeterminate``, so the probe must
    distinguish "the sentinel is absent" from "the filesystem would not say" —
    the distinction ``Path.exists()`` swallows.
    """

    def test_state_enabled_when_absent(self) -> None:
        self.assertEqual(lifecycle.sentinel_state(scope='user'), 'enabled')

    def test_state_disabled_when_present(self) -> None:
        lifecycle.disable(scope='user')
        self.assertEqual(lifecycle.sentinel_state(scope='user'), 'disabled')

    def test_state_indeterminate_on_permission_fault(self) -> None:
        with mock.patch.object(Path, 'stat', side_effect=PermissionError('locked')):
            self.assertEqual(lifecycle.sentinel_state(scope='user'), 'indeterminate')

    def test_parent_that_is_a_file_reads_as_enabled(self) -> None:
        # `.daecore` existing as a FILE means the sentinel path cannot exist —
        # that is a definite "not fenced", not an unreadable one.
        (self._project_root / '.daecore').write_text('not a dir', encoding='utf-8')
        self.assertEqual(
            lifecycle.sentinel_state(scope='project', project_root=self._project_root),
            'enabled',
        )

    def test_is_disabled_reads_indeterminate_as_false(self) -> None:
        # The boolean view stays tolerant for display/stay-quiet callers
        # (status rendering, transition UX); serving-path gates use the
        # tri-state probes and fail closed — pinned in
        # ServingPathFailClosedTests below.
        with mock.patch.object(Path, 'stat', side_effect=PermissionError('locked')):
            self.assertFalse(lifecycle.is_disabled(scope='user'))

    def test_any_disabled_wins_over_indeterminate(self) -> None:
        def fake_state(*, scope, project_root=None):
            return {'user': 'disabled', 'project': 'indeterminate'}[scope]

        with mock.patch.object(lifecycle, 'sentinel_state', side_effect=fake_state):
            self.assertEqual(
                lifecycle.sentinel_state_any(project_root=self._project_root),
                'disabled',
            )

    def test_any_indeterminate_wins_over_enabled(self) -> None:
        # One unreadable scope means the fence cannot be ruled out by the
        # scope that read cleanly.
        def fake_state(*, scope, project_root=None):
            return {'user': 'enabled', 'project': 'indeterminate'}[scope]

        with mock.patch.object(lifecycle, 'sentinel_state', side_effect=fake_state):
            self.assertEqual(
                lifecycle.sentinel_state_any(project_root=self._project_root),
                'indeterminate',
            )

    def test_any_enabled_when_both_scopes_read_clean(self) -> None:
        self.assertEqual(
            lifecycle.sentinel_state_any(project_root=self._project_root),
            'enabled',
        )


class ServingPathFailClosedTests(_SentinelTestBase):
    """The spawn/serve gates refuse on an unreadable sentinel.

    The daemon those gates admit serves mutation tools and runs entry-path
    forget sweeps, so 'the fence cannot be ruled out' must refuse the spawn
    — the CLI dispatch gate's posture, extended to the launcher, the native
    relay, the daemon spawn guard, and the stdio transport. Each refusal
    names the fault distinctly from a deliberate disable.
    """

    def _unreadable(self):
        original = Path.stat

        def sentinel_fault(path, *args, **kwargs):
            if path.name == 'disabled':
                raise PermissionError('locked')
            return original(path, *args, **kwargs)

        return mock.patch.object(Path, 'stat', sentinel_fault)

    def test_spawn_guard_refuses_retryably_on_unreadable_sentinel(self) -> None:
        from daecore.daemon.spawn_guard import user_disabled_spawn_refusal

        with self._unreadable():
            decision = user_disabled_spawn_refusal()
        self.assertIsNotNone(decision)
        self.assertTrue(decision.active)
        self.assertTrue(decision.retryable, 'a transient I/O fault clears on retry')
        self.assertEqual(decision.reason, STAYS_OFF_NOTICE)

    def test_spawn_guard_still_refuses_terminally_on_a_real_sentinel(self) -> None:
        from daecore.daemon.spawn_guard import user_disabled_spawn_refusal

        lifecycle.disable(scope='user')
        decision = user_disabled_spawn_refusal()
        self.assertIsNotNone(decision)
        self.assertFalse(decision.retryable)

    def test_spawn_guard_admits_when_the_probe_reads_clean(self) -> None:
        from daecore.daemon.spawn_guard import user_disabled_spawn_refusal

        self.assertIsNone(user_disabled_spawn_refusal())

    def test_launcher_exits_cleanly_and_names_the_fault(self) -> None:
        import contextlib
        import io

        from daecore.scripts import mcp_launcher

        err = io.StringIO()
        with self._unreadable(), contextlib.redirect_stderr(err):
            with self.assertRaises(SystemExit) as ctx:
                mcp_launcher.main()
        self.assertEqual(ctx.exception.code, 0)
        self.assertIn(STAYS_OFF_NOTICE, err.getvalue())

    def test_relay_native_probe_mirrors_the_tri_state(self) -> None:
        from daecore.relay_support import startup

        self.assertEqual(startup.native_lifecycle_state(), 'enabled')
        with self._unreadable():
            self.assertEqual(startup.native_lifecycle_state(), 'indeterminate')
            self.assertTrue(startup.native_lifecycle_disabled())
        lifecycle.disable(scope='user')
        self.assertEqual(startup.native_lifecycle_state(), 'disabled')

    def test_stdio_transport_never_boots_on_an_unreadable_sentinel(self) -> None:
        import contextlib
        import io

        from daecore.server import transport

        err = io.StringIO()
        with mock.patch.object(server_boot, 'common_boot') as boot, \
                mock.patch('daecore.server.response_write.serve_stdio') as serve, \
                self._unreadable(), contextlib.redirect_stderr(err):
            transport.run_stdio()
        boot.assert_not_called()
        serve.assert_not_called()
        self.assertIn(STAYS_OFF_NOTICE, err.getvalue())

    def test_stdio_transport_never_boots_while_disabled(self) -> None:
        import contextlib
        import io
        import os

        from daecore.server import transport

        lifecycle.disable(scope='user')
        err = io.StringIO()
        with mock.patch.object(server_boot, 'common_boot') as boot, \
                mock.patch('daecore.server.response_write.serve_stdio') as serve, \
                mock.patch.dict(os.environ, {'CLAUDE_PROJECT_DIR': str(self._project_root)}), \
                contextlib.redirect_stderr(err):
            transport.run_stdio()
        boot.assert_not_called()
        serve.assert_not_called()
        self.assertIn(TURNED_OFF_NOTICE, err.getvalue())


class ScopeValidationTests(_SentinelTestBase):
    """Invalid scopes raise; project paths resolve under the project dir."""

    def test_invalid_scope_raises(self) -> None:
        with self.assertRaises(ValueError):
            lifecycle.disable(scope='bogus')  # type: ignore[arg-type]

    def test_project_sentinel_lives_under_the_home_not_the_project(self) -> None:
        path = lifecycle.sentinel_path('project', self._project_root)
        self.assertEqual(path.parent, paths.home() / 'disabled-workspaces')
        self.assertNotIn(self._project_root.resolve(), path.parents)

    def test_sentinel_path_project_without_root_raises(self) -> None:
        with self.assertRaises(ValueError):
            lifecycle.sentinel_path('project', None)


class StatusReportTests(_SentinelTestBase):
    """status() reflects on-disk sentinel presence per scope."""

    def test_status_reports_user_disabled_with_note(self) -> None:
        lifecycle.disable(scope='user')
        report = lifecycle.status()
        self.assertTrue(report.user_disabled)
        self.assertTrue(any('user' in n.lower() for n in report.notes))
        joined = ' '.join(report.notes)
        # The note states the shape of the fence and the one way out of it.
        # Enumerating the exempt verbs here duplicated a list the operations
        # registry owns, and drifted from it.
        self.assertIn('inspection', joined.lower())
        self.assertIn('remain available', joined.lower())
        self.assertIn('daecore enable', joined)

    def test_status_without_project_root_leaves_project_fields_none(self) -> None:
        report = lifecycle.status()
        self.assertIsNone(report.project_disabled)
        self.assertIsNone(report.project_sentinel)
        self.assertIsNone(report.project_sentinel_state)

    def test_status_names_an_unreadable_sentinel_instead_of_enabled(self) -> None:
        # Every gated surface fails closed on this exact probe; status is the
        # diagnostic their refusals point at, so it must name the fault, not
        # report a healthy 'enabled' install that contradicts them. The fault
        # is scoped to the sentinel file so the rest of status() (store
        # probe) still answers — the realistic ACL-on-one-file shape.
        real_stat = Path.stat

        def _selective(path, *args, **kwargs):
            if path.name == 'disabled':
                raise PermissionError('locked')
            return real_stat(path, *args, **kwargs)

        with mock.patch.object(Path, 'stat', _selective):
            report = lifecycle.status()
        self.assertEqual(report.user_sentinel_state, 'indeterminate')
        self.assertFalse(report.user_disabled)
        self.assertTrue(
            any('could not be read' in note for note in report.notes),
            report.notes,
        )
        self.assertTrue(any('FAILING CLOSED' in note for note in report.notes))

    def test_status_reports_project_scope_when_root_given(self) -> None:
        lifecycle.disable(scope='project', project_root=self._project_root)
        report = lifecycle.status(project_root=self._project_root)
        self.assertTrue(report.project_disabled)
        self.assertFalse(report.user_disabled)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()


@pytest.mark.parametrize('disabled', [True, False])
def test_linked_sentinel_never_modifies_another_file(tmp_path, disabled):
    target = lifecycle.sentinel_path('project', tmp_path)
    target.parent.mkdir(parents=True)
    protected = tmp_path / 'private'
    protected.write_bytes(b'protected original')
    target.hardlink_to(protected)
    action = lifecycle.disable if disabled else lifecycle.enable
    [result] = action(scope='project', project_root=tmp_path)
    assert result.status == 'error'
    assert protected.read_bytes() == b'protected original'
    assert target.exists()


@pytest.mark.parametrize('disabled', [True, False])
def test_sentinel_operation_retains_selected_parent(tmp_path, monkeypatch, disabled):
    import os
    from contextlib import contextmanager

    from daecore import private_files
    from tests.core.test_rooted_file_read import _alias

    target = lifecycle.sentinel_path('project', tmp_path)
    target.parent.mkdir(parents=True)
    if not disabled:
        lifecycle.disable(scope='project', project_root=tmp_path)
    outside = tmp_path / 'private'
    outside.mkdir()
    protected = outside / target.name
    protected.write_bytes(b'protected original')
    moved = tmp_path / 'moved'
    original = private_files.control_directory

    @contextmanager
    def substitute(path, **kwargs):
        with original(path, **kwargs) as fd:
            if path == target.parent:
                if os.name == 'nt':
                    with pytest.raises(OSError):
                        path.rename(moved)
                else:
                    path.rename(moved)
                    _alias(path, outside)
            yield fd

    monkeypatch.setattr(private_files, 'control_directory', substitute)
    action = lifecycle.disable if disabled else lifecycle.enable
    [result] = action(scope='project', project_root=tmp_path)
    assert result.status == ('created' if disabled else 'removed')
    assert protected.read_bytes() == b'protected original'
    assert ((target.parent if os.name == 'nt' else moved) / target.name).exists() is disabled
