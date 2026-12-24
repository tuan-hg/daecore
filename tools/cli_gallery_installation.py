"""The gallery's screens for installing, updating and running Daecore, rendered from fixtures like the rest of
``cli_gallery``."""
from __future__ import annotations

import argparse
import sys
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from daecore import term
from daecore.daemon.runtime_switch import ActivationOutcome
from daecore.daemon.update import progress as update_progress
from tools.cli_gallery_memory import _answer_yes


def _installed(title: str) -> None:
    """The install code's screen once its work settled: the title the new version's screen continues."""
    import json

    from daecore import _handover

    working, done = _handover.install_rows({'mode': 'provision' if title.startswith('Setting up') else 'update'})
    screen = _handover.Screen()
    screen.title(title)
    screen.work(working)
    screen.done(done)
    term.continue_screen(json.dumps({'started': screen.started}))


_BEFORE_RESTART = (update_progress.CHECK, update_progress.PAUSE, update_progress.SAVE, update_progress.PREPARE,
                   update_progress.TEST)


@contextmanager
def updating(*steps):
    """An update's screen after these steps, from the launcher's rows on. The real owners draw it."""
    from daecore.cli.commands.update.screen import UpdateScreen

    title = r'Updating from C:\Users\person\daecore'
    _installed(title)
    with UpdateScreen() as screen:
        flow = screen.begin(title, numbered=True)
        for step in steps:
            update_progress.show(step)
        yield flow


def update():
    from daecore.cli.commands.update.receipt import UpdateReceipt, render_receipt

    # Show a pause that requires the operator to repair the shared index.
    paused = ('paused', {'detail': 'the index was built with older document settings',
                         'required_action': 'daecore refresh --all'})
    for disabled, rebuild in ((False, None), (True, None), (False, ('background', None)), (False, paused)):
        last = update_progress.FINISH if disabled else update_progress.RESTART
        with updating(*_BEFORE_RESTART, last) as flow:
            render_receipt(UpdateReceipt('0.3.0', '0.3.1', restarted=not disabled, remains_disabled=disabled,
                                         index_rebuild=rebuild), flow)


def recovery():
    """The new version fails its real search, and the previous one is restored."""
    from daecore.cli.commands.update.receipt import render_activation_problem
    from daecore.daemon.update.proof import ProofFailed, recall_failure

    with updating(*_BEFORE_RESTART) as flow:
        update_progress.show_failure(ProofFailed(recall_failure({'error': {'message': 'service unavailable'}})))
        update_progress.show(update_progress.RESTORE)
        update_progress.show(update_progress.RESTART)
        render_activation_problem(ActivationOutcome('failed-restored', '', daemon_restarted=True),
                                  flow=flow, remains_disabled=False)


def failure():
    """A failure told once: the failing step with its path and fix, then the update's verdict.

    The model row comes from the real refusal wording and model observer.
    """
    from unittest import mock

    from daecore import paths
    from daecore.cli.commands.update.receipt import render_activation_problem
    from daecore.inference.model_preparation import RolePrepareOutcome
    from daecore.inference.model_progress import model_preparation_observer
    from daecore.private_files import ControlCustodyError, custody_refusal

    home = Path('C:/Users/person/.daecore')
    # A string path keeps one spelling on every platform.
    refusal = ControlCustodyError('control path has untrusted write access',
                                  'C:/Users/person/.daecore/models/managed', 'write')
    with mock.patch.object(paths, 'home', lambda: home), mock.patch.object(paths, 'models_home', lambda: home / 'models'):
        problem, remedy = custody_refusal(refusal)
    with updating(*_BEFORE_RESTART[:-1]) as flow:
        observe = model_preparation_observer(rerun='daecore update')
        with observe('embedder', 'example') as report:
            report(RolePrepareOutcome('embedder', 'failed', problem, refusal.path, remedy))
        update_progress.show_failure(update_progress.ShownFailure())
        update_progress.show(update_progress.RESTORE)
        update_progress.show(update_progress.FINISH)
        render_activation_problem(ActivationOutcome('failed-restored', ''), flow=flow, remains_disabled=True)


def refused():
    """A refusal before any change: the cause with its remedy, then an honest verdict."""
    from daecore.cli.commands.update.receipt import render_activation_problem

    with updating(update_progress.CHECK, update_progress.PAUSE) as flow:
        render_activation_problem(ActivationOutcome(
            'failed', 'Daecore could not be paused safely: it did not confirm the pause and is accepting work again',
            repair='daecore disable, then daecore update'), flow=flow, remains_disabled=False)


def capacity():
    """Model pressure and uncertainty rendered by the shared production owner."""
    from daecore.artifact_cleanup import CapacityPreparation
    from daecore.inference.model_preparation import PlannedTransfer, PreparePlan
    from daecore.inference.model_progress import report_capacity_preparation

    transfer = PlannedTransfer('embedder', 'example/model', ('model.onnx',), 128 << 20, 128 << 20)
    before, after = PreparePlan((transfer,), 192 << 20), PreparePlan((transfer,), 512 << 20)
    report_capacity_preparation(CapacityPreparation(before, after, after.disk_sufficient, {
        'bytes_removed': 320 << 20, 'deferred': 1, 'errors': (),
    }), rerun='daecore update --models', stream=sys.stdout)
    unknown = PreparePlan((replace(transfer, download_bytes=None),), 512 << 20)
    report_capacity_preparation(CapacityPreparation(unknown, unknown, unknown.disk_sufficient),
                                rerun='daecore update --models', stream=sys.stdout)


def passed_steps():
    """The results of a first setup with an NVIDIA card, in order."""
    from daecore.setup.bootstrap.types import StepResult

    return [StepResult(name, 'ok', seconds=seconds) for name, seconds in (
        ('filesystem', 0.8), ('models', 48.0), ('setup', 1.2), ('native-memory', 1.6), ('acceleration', 171.0),
        ('daemon+mcp', 4.6), ('doctor', 22.0))]


def setup_receipt(steps=None, readiness=None, *, existing=False, started=None):
    """Setup's receipt for these results, or for a setup whose every step passed. Its real owner writes it."""
    from unittest.mock import patch

    from daecore.inference import profile
    from daecore.setup.bootstrap.receipt import render_completion
    from daecore.setup.bootstrap.types import InstallReadiness, InstallResult

    steps = steps or passed_steps()
    readiness = readiness or InstallReadiness('memory-ready', True, 0, 'Memory tools verified')
    plan = SimpleNamespace(existing_setup=existing, setup_hosts=('example',), refresh=None,
                           shown_steps=[step.name for step in steps])
    card = profile.HardwareSnapshot('win32', 'AMD64', True, 'NVIDIA GeForce RTX 3060 Ti', 'nvidia', None)
    active = SimpleNamespace(profile=profile.profile_for_mode('cuda'))
    with patch.object(profile, 'active_profile', return_value=active), \
            patch.object(profile, 'probe_hardware', return_value=card):
        render_completion(plan, InstallResult(readiness.exit_code, tuple(steps), readiness),
                          home=r'C:\Users\person\.daecore', started=started)


def setup():
    for existing in (False, True):
        setup_receipt(existing=existing)


def short_of_memory():
    """The results and the readiness of a setup whose model check never got its memory."""
    from daecore.setup.bootstrap.types import BLOCKED_BY_PREREQUISITE, InstallReadiness, StepResult

    failed = StepResult('models', 'failed', 1, 'not enough free memory: needs 432 MiB, 325 MiB free', seconds=9.0)
    waiting = [StepResult(name, 'blocked', 1, f'{BLOCKED_BY_PREREQUISITE}: models')
               for name in ('setup', 'native-memory', 'daemon+mcp', 'doctor')]
    return [passed_steps()[0], failed, *waiting], InstallReadiness(
        'failed', False, 1, 'steps requiring attention: models',
        'close other programs that use memory, then run daecore setup')


def setup_ends():
    """A setup whose graphics card could not be set up, then one whose model check failed: each cause once, on its
    own row, and one fix."""
    from daecore.setup.bootstrap.readiness import WORKS_IN_PART
    from daecore.setup.bootstrap.types import InstallReadiness, StepResult

    card = StepResult('acceleration', 'unfinished', seconds=64.0, note='pypi.org could not be reached; searches use the CPU')
    setup_receipt([card if step.name == card.name else step for step in passed_steps()],
                  InstallReadiness('partial', True, 4, WORKS_IN_PART, 'daecore setup --accelerator auto'))
    setup_receipt(*short_of_memory())


def first_run():
    """`daecore setup` on a new machine: the install under setup's title, then setup's receipt
    once its full-screen pages close."""
    _installed(r'Setting up C:\Users\person\.daecore')
    setup_receipt()


def install_ends():
    """An install that fails under its title, one stopped with Ctrl-C, and a machine with no build."""
    from unittest import mock

    from daecore import _handover

    failed = _handover.Screen()
    failed.title('Updating to v0.3.1')
    failed.work('Installing')
    failed.failed('Could not install Daecore', 'package installation failed (exit 2)\n'
                  'error: Failed to fetch: https://pypi.org/simple/onnxruntime/')
    stopped = _handover.Screen()
    stopped.title('Updating to v0.3.1')
    stopped.work('Installing')
    stopped.cancelled('nothing changed')
    with mock.patch.object(_handover, 'this_platform', lambda: ('aarch64-pc-windows-msvc', 'Windows on Arm')):
        _handover.Screen().problem(*_handover.platform_refusal())


def not_set_up():
    """Before setup: the launcher's answers for a command, `setup --guide` and an agent host,
    then doctor's answer where setup was undone, all one sentence."""
    import _daecore_entry as launcher

    fresh = launcher.RuntimeSelection(None, False)
    for command, args in (('daecore', ['status']), ('daecore', ['setup', '--guide']), ('daecore-mcp', [])):
        launcher.answer_without_runtime(command, args, fresh)
    term.precondition(launcher.NOT_SET_UP, 'setup', stream=sys.stdout)


def version_notice():
    """The line before an interactive command: a newer Daecore command, then the daily notices
    for a newer release and for a newer commit in a source install's folder."""
    from unittest import mock

    from daecore.cli import version_notice as notice
    from daecore.daemon import release_notices

    newer = SimpleNamespace(seed_version='0.3.1', active_version='0.3.0')
    claims = (release_notices.ReleaseNotice('0.3.2', False, '0.3.1', 'daecore update'),
              release_notices.ReleaseNotice('1a2b3c4d5e6f7a8b', True, '0.3.0+src1f2e',
                                            r'daecore update --source C:\Users\person\daecore'))
    with mock.patch('daecore.daemon.runtime.detect_seed_drift', lambda: newer):
        notice.show(argparse.Namespace(cmd='status'))
    for claimed in claims:
        with mock.patch('daecore.daemon.runtime.detect_seed_drift', lambda: None), \
                mock.patch.object(release_notices, 'claim_human_release_notice', lambda claimed=claimed: claimed):
            notice.show(argparse.Namespace(cmd='status'))


def _restart_rows(flow, *, running: bool) -> None:
    """The rows `daecore restart` shows while it works, typed here because they wrap that work."""
    endpoint = '127.0.0.1:7424'
    flow.stage('resolved', 'Resolved the Daecore endpoint', detail=endpoint)
    flow.stage('preflight', 'Verifying Daecore ownership', detail='before termination')
    if running:
        flow.stage('apply', 'Draining and stopping Daecore', detail=endpoint)
        with term.task('Draining and stopping Daecore', stream=sys.stdout) as step:
            step.stop('ok')
    flow.stage('apply', 'Starting Daecore', detail=endpoint)
    with term.task('Starting Daecore', stream=sys.stdout) as step:
        step.stop('ok')


def restart():
    """`daecore restart` replacing a running Daecore."""
    from daecore.cli.commands.restart import _report_verified

    with term.lifecycle(None, stream=sys.stdout) as flow:
        _restart_rows(flow, running=True)
        _report_verified(flow, was_running=True, lingering_pid=None, finish=True)


def _disabled_state(status: str):
    from daecore.enablement import SentinelResult

    return [SentinelResult('user', Path(r'C:\Users\person\.daecore\disabled'), status)]


def enable():
    """`daecore enable` starting Daecore again, then `daecore enable atlas` for one workspace."""
    from daecore.cli.commands.lifecycle import (
        _run_lifecycle_transition,
        _show_workspace_availability,
    )
    from daecore.cli.commands.restart import _report_verified
    from daecore.daemon.disable import DaemonControlResult

    def started():
        with term.child_flow(stream=sys.stdout) as flow:
            _restart_rows(flow, running=False)
            _report_verified(flow, was_running=False, lingering_pid=None, finish=False)
        return DaemonControlResult('started', 'Daecore is running and verified')

    _run_lifecycle_transition(action='enable', sentinel_stage='Removing disabled state',
                              daemon_stage='Restarting Daecore', daemon_stage_detail='waiting for verified health',
                              transition=lambda: _disabled_state('removed'), daemon_control=started)
    _show_workspace_availability(disable=False, already=False, label='atlas', root=r'C:\Users\person\atlas',
                                 token='atlas', warning=None)


def disable():
    """`daecore disable` stopping Daecore, then `daecore disable atlas` for one workspace."""
    from daecore.cli.commands.lifecycle import (
        _run_lifecycle_transition,
        _show_workspace_availability,
    )
    from daecore.daemon.disable import DaemonControlResult

    _run_lifecycle_transition(action='disable', sentinel_stage='Creating disabled state',
                              daemon_stage='Stopping Daecore', daemon_stage_detail='waiting for shutdown',
                              transition=lambda: _disabled_state('created'),
                              daemon_control=lambda: DaemonControlResult('stopped', '127.0.0.1:7424 is down'))
    _show_workspace_availability(disable=True, already=False, label='atlas', root=r'C:\Users\person\atlas',
                                 token='atlas', warning=None)


def uninstall():
    """`daecore uninstall`, which keeps memory: what goes and what stays, its one question answered, then the
    receipt. Its notices are typed here from the removal step's wording."""
    from daecore.cli.commands import setup as command
    from daecore.setup.uninstall_types import UninstallNotice

    home = r'C:\Users\person\.daecore'
    files = [SimpleNamespace(target_path=Path(name), planned_status='removed', planned_detail='')
             for name in ('.claude.json', 'CLAUDE.md', 'config.toml', 'AGENTS.md')]
    notices = [('ok', 'Stop Daecore', 'Daecore stopped'),
               ('ok', 'Host wiring', '4 artifacts unwired'),
               ('ok', 'System removed', '9 paths — runtime, index, model caches, config/registry, backups'),
               ('ok', 'Memory bundle', rf'preserved — 1,204 records at {home}\projects'),
               ('ok', 'Keychain', 'preserved — bundle stays decryptable'),
               ('ok', 'Uninstall result', 'uninstalled')]
    with command._uninstall_flow(home, dry_run=False, purge=False) as flow:
        flow.stage('resolved', 'Planning the removal')
        flow.stage('preflight', 'Checking what is safe to remove')
        command._review_uninstall(files, purge=False, record_count=1204, key_plan=None, moves_left=())
        command._confirm_uninstall(flow, purge=False, home_path=home, assume_yes=False, confirm_purge=None,
                                   input_fn=_answer_yes)
        flow.stage('apply', 'Removing Daecore', detail='Daecore stays stopped until this finishes')
        for level, label, detail in notices:
            command._render_uninstall_notice(UninstallNotice(level, label, detail))
        command._render_uninstall_notice(UninstallNotice(
            'info', 'Memory kept', 'a later `daecore setup` adopts it; other workspaces were de-registered',
            persistent=True))
        command._render_uninstall_notice(UninstallNotice(
            'info', 'Daecore command', 'removed once this command exits; if it stays, run `pipx uninstall daecore`',
            persistent=True))
        flow.stage('verify', 'Checking nothing was left behind')
        flow.finish('complete', detail='only your encrypted memory remains in this folder once this command exits')
