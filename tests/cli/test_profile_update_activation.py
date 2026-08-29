"""How `daecore update` renders a transition the owner did not commit.

Staging, activation, and restoration belong to `daecore.daemon.activation`.
What remains at the CLI seam is the operator-facing half: the refusal that
happens before a transition is ever started, and the wording, hints, and
lifecycle verdict each non-committed outcome earns.
"""
from __future__ import annotations

import io
import unittest
from pathlib import Path
from unittest import mock

import pytest

from daecore.cli import exit_codes
from daecore.cli import update_commands as up
from daecore.daemon import activation
from daecore.daemon import update as daemon_update

pytestmark = pytest.mark.usefixtures('runtime_replacement_authority')


class RenderedTransitionOutcomeTests(unittest.TestCase):
    def setUp(self):
        from daecore.inference import profile as execution_profile

        execution_profile.invalidate_cache()
        self.addCleanup(execution_profile.invalidate_cache)
        from tests._helpers.execution_profile import write_execution_profile

        write_execution_profile()

    def _render(self, outcome, *, served=None, config_error=None):
        """Run one update whose transition returns `outcome`; capture output.

        Every currency probe is pinned to "a code update is required" so the
        run reaches the transition owner and the returned outcome is the only
        thing under test.
        """
        plan = up.UpdatePlan(
            venv_root=Path('C:/u/pipx/venvs/daecore'),
            install_spec='daecore',
            current_version='9.9.8',
        )
        requests: list[activation.UpdateActivationRequest] = []
        stdout, stderr = io.StringIO(), io.StringIO()
        identity = (
            {'side_effect': config_error} if config_error is not None
            else {'return_value': served}
        )
        with mock.patch.object(up, 'build_plan', return_value=plan), \
             mock.patch.object(up, 'source_tree_hash', return_value=None), \
             mock.patch.object(up, '_published_code_current', return_value=False), \
             mock.patch.object(up, '_index_embedding_identity', **identity), \
             mock.patch.object(up, '_build_wheel_once', return_value=None), \
             mock.patch.object(up, '_installed_version', return_value='9.9.8'), \
             mock.patch('daecore.daemon.runtime.current_target', return_value=None), \
             mock.patch('daecore.daemon.update.detect_seed_drift', return_value=None), \
             mock.patch(
                 'daecore.daemon.update.poll_pypi_latest',
                 return_value=daemon_update.VersionPollResult(latest_version='9.9.9'),
             ), \
             mock.patch(
                 'daecore.inference.accelerator.verify_runtime_provider',
                 return_value=(True, ''),
             ), \
             mock.patch(
                 'daecore.daemon.activation.run_update_transition',
                 side_effect=lambda request, **_kw: requests.append(request) or outcome,
             ) as transition, \
             mock.patch('daecore.daemon.update.write_update_state') as receipt, \
             mock.patch.object(up, '_run', return_value=0), \
             mock.patch('sys.stdout', stdout), \
             mock.patch('sys.stderr', stderr):
            rc = up.cmd_update(_args())
        return SimpleResult(
            rc=rc,
            requests=requests,
            transition=transition,
            receipt=receipt,
            stdout=stdout.getvalue(),
            stderr=stderr.getvalue(),
        )

    def test_pending_transition_names_the_command_that_completes_it(self):
        result = self._render(activation.ActivationOutcome(
            status='staged-pending',
            detail=(
                'the staged runtime uses a different corpus embedding '
                'execution than the served index'
            ),
            target_dir=Path('C:/rt/daecore-9.9.9'),
        ))

        self.assertEqual(result.rc, exit_codes.OK)
        self.assertIn('waiting for an index rebuild', result.stdout)
        self.assertIn('different corpus embedding execution', result.stdout)
        self.assertIn('fix: daecore refresh', result.stdout)
        self.assertIn('new hardware settings are ready', result.stdout)
        self.assertNotIn('without a final check', result.stdout)
        # Staged is not promoted: the run is OK, but no provenance is claimed.
        result.receipt.assert_not_called()

    def test_a_corpus_execution_change_is_declared_in_the_request(self):
        served = up._ServedEmbeddingIdentity(
            'legacy-embed-space.v0',
            'CPUExecutionProvider',
            'int8-cpu',
            'int8-cpu',
            7,
        )
        result = self._render(
            activation.ActivationOutcome(
                status='staged-pending',
                detail='the served index owes new corpus vectors',
                target_dir=Path('C:/rt/daecore-9.9.9'),
            ),
            served=served,
        )

        request = result.requests[0]
        self.assertTrue(request.embedding_execution_change)
        self.assertEqual(request.served_generation, 7)
        self.assertEqual(result.rc, exit_codes.OK)

    def test_restored_failure_says_which_runtime_is_serving_now(self):
        result = self._render(activation.ActivationOutcome(
            status='failed-restored',
            detail='the candidate daemon never proved its profile',
            notes=('the staged runtime directory was left in place',),
        ))

        self.assertEqual(result.rc, exit_codes.FAILED)
        self.assertIn('the previous version was restored', result.stderr)
        self.assertIn('never proved its profile', result.stderr)
        # Cleanup notes are advisory next to a healthy predecessor, so they
        # ride the ordinary output stream, not the failure stream.
        self.assertIn('recovery', result.stdout)
        self.assertIn('staged runtime directory', result.stdout)

    def test_incomplete_restoration_earns_its_own_lifecycle_verdict(self):
        result = self._render(activation.ActivationOutcome(
            status='restoration-failed',
            detail='the runtime pointer could not be returned to daecore-9.9.8',
            notes=('the profile record still names the candidate',),
        ))

        self.assertEqual(result.rc, exit_codes.FAILED)
        self.assertIn('previous version was not fully restored', result.stderr)
        self.assertIn('the profile record still names the candidate', result.stderr)
        # The lifecycle rail must close on the preserved journal, because the
        # next `daecore update` resumes recovery instead of starting fresh.
        self.assertIn('the recovery record was kept', result.stdout)

    def test_incomplete_restoration_never_claims_the_predecessor_is_serving(self):
        result = self._render(activation.ActivationOutcome(
            status='restoration-failed',
            detail='the runtime pointer could not be returned to daecore-9.9.8',
        ))

        rendered = result.stderr
        self.assertIn('previous version was not fully restored', rendered)
        self.assertNotIn('the previous version was restored', rendered)
        self.assertNotIn('could not switch to the new version', rendered)
        self.assertIn('fix: daecore update', rendered)
        self.assertIn('fix: daecore doctor', rendered)

    def test_unloadable_configuration_refuses_before_any_transition(self):
        result = self._render(
            activation.ActivationOutcome(status='committed', detail='unused'),
            config_error=up._ConfigUnavailableError(
                'AuthorityMissingError: daecore.toml is missing',
            ),
        )

        self.assertEqual(result.rc, exit_codes.FAILED)
        self.assertIn('configuration could not be loaded', result.stderr)
        self.assertIn('daecore.toml is missing', result.stderr)
        result.transition.assert_not_called()
        result.receipt.assert_not_called()


class SimpleResult:
    """One rendered update run: verdict, request, and captured streams."""

    def __init__(self, **fields):
        self.__dict__.update(fields)


def _args(**kw):
    from argparse import Namespace

    base = {
        'source': None, 'check': False, 'full': False,
        'accelerator': None, 'no_restart': False, 'skip_models': False,
    }
    base.update(kw)
    return Namespace(**base)


if __name__ == '__main__':
    unittest.main()
