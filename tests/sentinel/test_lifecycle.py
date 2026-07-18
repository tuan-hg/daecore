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

import pytest

pytestmark = pytest.mark.usefixtures("control_plane_authority")

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore import paths  # noqa: E402
from daecore.sentinel import lifecycle  # noqa: E402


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

    def test_disable_writes_valid_json_body(self) -> None:
        [result] = lifecycle.disable(scope='user', reason='maintenance window')
        body = json.loads(result.target_path.read_text(encoding='utf-8'))
        self.assertEqual(body['reason'], 'maintenance window')
        self.assertIn('disabled_at', body)
        self.assertEqual(body['_daecore_owned'], 'lifecycle.disable-sentinel@1')


class DryRunTests(_SentinelTestBase):
    """dry_run reports the intended action without touching the filesystem."""

    def test_disable_dry_run_does_not_write(self) -> None:
        [result] = lifecycle.disable(scope='user', dry_run=True)
        self.assertEqual(result.status, 'dry-run-create')
        self.assertFalse(result.target_path.exists())

    def test_enable_dry_run_does_not_remove(self) -> None:
        lifecycle.disable(scope='user')
        [result] = lifecycle.enable(scope='user', dry_run=True)
        self.assertEqual(result.status, 'dry-run-remove')
        self.assertTrue(result.target_path.exists())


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
        with self.assertRaises(ValueError):
            lifecycle.disable(scope='all')

    def test_disable_project_without_root_raises(self) -> None:
        with self.assertRaises(ValueError):
            lifecycle.disable(scope='project')

    def test_enable_all_without_root_raises(self) -> None:
        # enable() is symmetric with disable() on the project-root requirement.
        with self.assertRaises(ValueError):
            lifecycle.enable(scope='all')


class ScopeValidationTests(_SentinelTestBase):
    """Invalid scopes raise; project paths resolve under the project dir."""

    def test_invalid_scope_raises(self) -> None:
        with self.assertRaises(ValueError):
            lifecycle.disable(scope='bogus')  # type: ignore[arg-type]

    def test_project_sentinel_lives_under_project_dir(self) -> None:
        path = lifecycle.sentinel_path('project', self._project_root)
        self.assertEqual(path.parent, (self._project_root / '.daecore').resolve())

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

    def test_status_without_project_root_leaves_project_fields_none(self) -> None:
        report = lifecycle.status()
        self.assertIsNone(report.project_disabled)
        self.assertIsNone(report.project_sentinel)

    def test_status_reports_project_scope_when_root_given(self) -> None:
        lifecycle.disable(scope='project', project_root=self._project_root)
        report = lifecycle.status(project_root=self._project_root)
        self.assertTrue(report.project_disabled)
        self.assertFalse(report.user_disabled)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
