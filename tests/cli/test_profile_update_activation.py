"""Candidate preparation, profile activation, and immediate rollback."""
import unittest
from pathlib import Path
from unittest import mock

from daecore.cli import exit_codes
from daecore.cli import update_commands as up
from tests.cli.test_update_command import CmdUpdateFlowTests as _CmdUpdateFlowTests


class UndoActivationTests(unittest.TestCase):
    def test_no_rollback_marker_names_a_working_repair(self):
        with mock.patch('daecore.daemon.runtime.rollback', return_value=None):
            message = up._undo_activation(
                previous_record=None, execution_profile=mock.Mock(),
            )
        self.assertIn('no previous runtime exists', message)
        self.assertIn('daecore doctor', message)
        self.assertNotIn('runtime rollback', message)

    def test_successful_rollback_restores_the_previous_record(self):
        profile_seam = mock.Mock()
        record = object()
        with mock.patch(
            'daecore.daemon.runtime.rollback',
            return_value=Path('C:/rt/daecore-0.9'),
        ), mock.patch.object(up, '_run', return_value=0) as run:
            message = up._undo_activation(
                previous_record=record, execution_profile=profile_seam,
            )
        profile_seam.restore_record.assert_called_once_with(record)
        profile_seam.remove_state.assert_not_called()
        self.assertTrue(run.called)
        self.assertIn('previous runtime restored and serving', message)

    def test_rollback_without_a_previous_record_removes_state(self):
        profile_seam = mock.Mock()
        with mock.patch(
            'daecore.daemon.runtime.rollback',
            return_value=Path('C:/rt/daecore-0.9'),
        ), mock.patch.object(up, '_run', return_value=0):
            up._undo_activation(
                previous_record=None, execution_profile=profile_seam,
            )
        profile_seam.remove_state.assert_called_once_with()
        profile_seam.restore_record.assert_not_called()


class ProfileUpdateActivationTests(unittest.TestCase):
    def setUp(self):
        self.flow = _CmdUpdateFlowTests()
        self.flow.setUp()
        self.addCleanup(self.flow.doCleanups)

    def _run_full(self, **kwargs):
        return self.flow._run_full(**kwargs)

    def test_embedding_contract_change_stages_without_activation(self):
        from daecore.inference import profile

        rc, calls, _, _ = self._run_full(
            accelerator='dml',
            provider_results=(
                (False, 'CPU only'),
                (False, 'candidate still CPU only'),
                (True, ''),
            ),
            served_compat_contract='legacy-embed-space.v0',
        )

        self.assertEqual(rc, 0)
        self.assertEqual(self.flow._install_activations, [False])
        record = profile.load_state_strict()
        self.assertEqual(record.pending['profile'], 'dml.v1')
        self.assertEqual(self.flow._install_versions, ['9.9.9+dml'])
        self.assertIn('daecore-9.9.9', str(record.pending['runtime_target']))
        self.assertFalse(any('_config-migrate' in c for c in calls), calls)
        self.assertFalse(any(c[-1] == 'restart' for c in calls), calls)
        self.assertTrue(any(c[-2:] == ['models', 'prepare'] for c in calls), calls)

    def test_failed_daemon_verification_undoes_activation(self):
        rc, calls, _, _ = self._run_full(daemon_verified=False)
        self.assertEqual(rc, exit_codes.FAILED)
        self.assertEqual(len(self.flow._undo_calls), 1)
        self.assertTrue(any(c[-1] == 'restart' for c in calls), calls)

    def test_update_restarts_daemon_on_success(self):
        rc, calls, _, _ = self._run_full()
        self.assertEqual(rc, 0)
        self.assertTrue(any(c[-1] == 'restart' for c in calls), calls)

    def test_failed_restart_fails_the_update(self):
        def fail_restart(cmd):
            return 1 if cmd and cmd[-1] == 'restart' else None

        rc, calls, _, _ = self._run_full(run_override=fail_restart)
        self.assertEqual(rc, exit_codes.FAILED)
        self.assertTrue(any(c[-1] == 'restart' for c in calls), calls)

    def test_no_restart_flag_skips_restart(self):
        rc, calls, _, _ = self._run_full(no_restart=True)
        self.assertEqual(rc, 0)
        self.assertFalse(any(c[-1] == 'restart' for c in calls), calls)

    def test_models_prepare_runs_before_activation(self):
        rc, calls, _, _ = self._run_full()
        self.assertEqual(rc, 0)
        prepare_idx = next(
            i for i, command in enumerate(calls)
            if command[-2:] == ['models', 'prepare']
        )
        migrate_idx = next(
            i for i, command in enumerate(calls) if '_config-migrate' in command
        )
        prepare_cmd = calls[prepare_idx]
        self.assertIn('daecore-9.9.9', str(prepare_cmd[0]))
        self.assertIn('-m', prepare_cmd)
        self.assertIn('--apply', calls[migrate_idx])
        self.assertLess(prepare_idx, migrate_idx)

    def test_candidate_prepare_sees_the_target_profile(self):
        from daecore.inference import profile

        seen = {}

        def capture(cmd):
            if cmd[-2:] == ['models', 'prepare']:
                record = profile.load_state().record
                seen['pending'] = dict(record.pending) if record.pending else None

        rc, _calls, _, _ = self._run_full(
            accelerator='dml',
            provider_results=(
                (False, 'CPU only'),
                (False, 'candidate still CPU only'),
                (True, ''),
            ),
            run_override=capture,
        )

        self.assertEqual(rc, 0)
        self.assertEqual(seen['pending']['profile'], 'dml.v1')
        self.assertIn('daecore-9.9.9', seen['pending']['runtime_target'])
        final = profile.load_state().record
        self.assertEqual(final.active_profile, 'dml.v1')
        self.assertIsNone(final.pending)

    def test_failed_staging_clears_transient_pending_state(self):
        from daecore.inference import profile

        def fail_prepare(cmd):
            return 3 if cmd[-2:] == ['models', 'prepare'] else None

        rc, _calls, _, _ = self._run_full(
            accelerator='dml',
            provider_results=(
                (False, 'CPU only'),
                (False, 'candidate still CPU only'),
                (True, ''),
            ),
            run_override=fail_prepare,
        )

        self.assertEqual(rc, exit_codes.FAILED)
        record = profile.load_state().record
        self.assertTrue(record is None or record.pending is None)

    def test_unloadable_configuration_refuses_before_staging(self):
        rc, calls, _, _ = self._run_full(
            served_compat_contract=up._ConfigUnavailableError(
                'AuthorityMissingError: daecore.toml is missing',
            ),
        )
        self.assertEqual(rc, exit_codes.FAILED)
        self.assertEqual(self.flow._install_versions, [])
        self.assertFalse(any(c[-2:] == ['models', 'prepare'] for c in calls), calls)

    def test_failed_config_migration_aborts_the_update(self):
        def fail_migrate(cmd):
            return 1 if '_config-migrate' in cmd else None

        rc, calls, _, _ = self._run_full(run_override=fail_migrate)
        self.assertEqual(rc, exit_codes.FAILED)
        self.assertTrue(any('_config-migrate' in c for c in calls), calls)
        self.assertFalse(any(c[-1] == 'restart' for c in calls), calls)

    def test_update_lock_covers_migration_and_restart(self):
        rc, calls, _, lock_idle = self._run_full(remaining_rules=['schema'])
        self.assertEqual(rc, 0)
        self.assertEqual(calls[-1][-1], 'restart', calls)
        guarded = [
            held for command, held in self.flow._lock_present_during_commands
            if 'refresh' in command or command[-1] == 'restart'
        ]
        self.assertEqual(guarded, [True, True])
        self.assertTrue(lock_idle)
