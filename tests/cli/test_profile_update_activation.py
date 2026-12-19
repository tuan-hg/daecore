"""How `daecore update` renders a transition the owner did not commit.

Staging, activation, and restoration belong to `daecore.daemon.activation`.
What remains at the CLI seam is the operator-facing half: the refusal that
happens before a transition is ever started, and the wording, hints, and
lifecycle verdict each non-committed outcome earns.
"""
from __future__ import annotations

import io
from pathlib import Path
from unittest import mock

import pytest

from daecore import exit_codes, package_build
from daecore.cli.commands.update import command as up
from daecore.cli.commands.update import installed_runtime
from daecore.cli.commands.update import packages as update_packages
from daecore.cli.commands.update import plan as update_plan
from daecore.daemon import activation, embedding_transition, runtime_switch

pytestmark = pytest.mark.usefixtures('runtime_replacement_authority')


class RenderedTransitionOutcomeTests:
    @pytest.fixture(autouse=True)
    def _execution_profile(self):
        from daecore.inference import profile as execution_profile
        from tests._helpers.execution_profile import write_execution_profile

        execution_profile.invalidate_cache()
        write_execution_profile()
        yield
        execution_profile.invalidate_cache()

    def _render(self, outcome, *, served=None, config_error=None):
        """Run one update whose transition returns `outcome`; capture output.

        Every currency probe is pinned to "a code update is required" so the
        run reaches the transition owner and the returned outcome is the only
        thing under test.
        """
        plan = update_plan.UpdatePlan(
            venv_root=Path('C:/u/pipx/venvs/daecore'),
            source=None,
            current_version='9.9.8',
            version='9.9.9',
            runtime_name='9.9.9',
        )
        requests: list[activation.UpdateActivationRequest] = []
        stdout, stderr = io.StringIO(), io.StringIO()
        identity = (
            {'side_effect': config_error} if config_error is not None
            else {'return_value': served}
        )
        with mock.patch.object(update_plan, 'build_plan', return_value=plan), \
             mock.patch.object(package_build, 'source_tree_hash', return_value=None), \
             mock.patch.object(update_packages.PublishedRelease, 'installed_in', return_value=False), \
             mock.patch.object(embedding_transition, 'index_embedding_identity', **identity), \
             mock.patch.object(installed_runtime, 'installed_version', return_value='9.9.8'), \
             mock.patch('daecore.daemon.runtime.current_target', return_value=None), \
             mock.patch(
                 'daecore.inference.accelerator.verify_runtime_provider',
                 return_value=(True, ''),
             ), \
             mock.patch(
                 'daecore.daemon.activation.run_update_transition',
                 side_effect=lambda request, **_kw: requests.append(request) or outcome,
             ) as transition, \
             mock.patch('daecore.daemon.update.state.write_update_state') as receipt, \
             mock.patch.object(installed_runtime, 'run_quietly', return_value=0), \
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

    def test_restored_failure_says_which_runtime_is_serving_now(self):
        result = self._render(runtime_switch.ActivationOutcome(
            status='failed-restored',
            detail='the candidate daemon never proved its profile',
            notes=('the staged runtime directory was left in place',),
        ))

        assert result.rc == exit_codes.FAILED
        # The update worker showed the cause where it happened; the verdict
        # says what is running now.
        assert 'Previous installation restored' in result.stdout
        assert 'never proved its profile' not in result.stdout + result.stderr
        # Cleanup notes are advisory next to a healthy predecessor, so they
        # ride the ordinary output stream, not the failure stream.
        assert 'Recovery' in result.stdout
        assert 'staged runtime directory' in result.stdout

    def test_incomplete_restoration_earns_its_own_lifecycle_verdict(self):
        result = self._render(runtime_switch.ActivationOutcome(
            status='restoration-failed',
            detail='the runtime pointer could not be returned to daecore-9.9.8',
            notes=('the profile record still names the candidate',),
        ))

        assert result.rc == exit_codes.FAILED
        assert 'previous installation was not fully restored' in result.stderr
        assert 'the profile record still names the candidate' in result.stderr
        # The lifecycle flow must close on the preserved journal, because the
        # next `daecore update` resumes recovery instead of starting fresh.
        assert 'the recovery record was kept' in result.stdout

    def test_incomplete_restoration_never_claims_the_predecessor_is_serving(self):
        result = self._render(runtime_switch.ActivationOutcome(
            status='restoration-failed',
            detail='the runtime pointer could not be returned to daecore-9.9.8',
        ))

        rendered = result.stderr
        assert 'previous installation was not fully restored' in rendered
        assert 'the previous version was restored' not in rendered
        assert 'Could not switch installations' not in rendered
        assert 'fix: run `daecore update`; if it fails again, run `daecore doctor`' in rendered

    def test_unloadable_configuration_refuses_before_any_transition(self):
        result = self._render(
            runtime_switch.ActivationOutcome(status='committed', detail='unused'),
            config_error=embedding_transition.ConfigUnavailableError(
                'AuthorityMissingError: daecore.toml is missing',
            ),
        )

        assert result.rc == exit_codes.FAILED
        assert 'Configuration could not be loaded' in result.stderr
        assert 'daecore.toml is missing' in result.stderr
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
        'accelerator': None,
    }
    base.update(kw)
    return Namespace(**base)
