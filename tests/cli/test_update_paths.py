"""Each way through `daecore update`, from the handover's plan to the verdict.

The plan, the update record and the runtime pointer are real files. The child commands, the activation and the
machine's device are replaced, so a test can say what the installation answers and read what the update asked for.
"""
from __future__ import annotations

import contextlib
import json
import re
import subprocess
from argparse import Namespace
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore import (
    decoder_activation,
    exit_codes,
    package_build,
    package_install,
    paths,
    runtime_use,
    source_build,
)
from daecore.cli.commands.update import command, installed_runtime, stored_data
from daecore.cli.commands.update import hardware as update_hardware
from daecore.cli.commands.update.packages import LocalTree
from daecore.cli.commands.update.plan import UpdatePlan
from daecore.daemon import (
    activation,
    candidate_checks,
    release_notices,
    runtime,
    runtime_change,
    runtime_switch,
    uninstall_transaction,
)
from daecore.daemon.maintenance import events
from daecore.daemon.update import dispatch, journal
from daecore.daemon.update import state as update_state
from daecore.inference import accelerator, hardware, profile
from tests._helpers.execution_profile import write_execution_profile
from tests._helpers.gpu_timing import gpu_timing, simulate_timing_device
from tests._helpers.runtime_targets import make_runtime_target

pytestmark = pytest.mark.usefixtures('runtime_replacement_authority')
_RELEASE = '1.2.0'
_IN_STEP = runtime.ArtifactState(True, True, 'current')
_BEHIND = runtime.ArtifactState(True, False, 'behind')
_UPDATED_DATA = {'name': 'schema', 'command': ['refresh', '--all']}


class Installation:
    """One machine with Daecore on it, and what its child commands and its next activation answer."""

    def __init__(self, tmp_path, monkeypatch):
        self.tmp_path, self.monkeypatch = tmp_path, monkeypatch
        self.versions: dict[Path, str | None] = {}
        self.connections_current, self.setup_code, self.data_steps = True, exit_codes.OK, []
        self.requests, self.ran, self.events, self.moved_data, self.enrolled = [], [], [], [], []
        self.checked: list[Path] = []
        self.outcome = {'status': 'committed', 'daemon_restarted': True}
        self.after_commit = lambda state: state
        self.serving = self.installed('daecore-1.1.0', '1.1.0')
        runtime.flip_to(self.serving)
        write_execution_profile(runtime_target=self.serving)

    def installed(self, name: str, version: str | None) -> Path:
        target = make_runtime_target(paths.home(), name)
        self.versions[target] = version
        return target

    def serve(self, name: str, version: str | None = _RELEASE, **record) -> Path:
        """Select this runtime, with the update record its own update left."""
        self.serving = self.installed(name, version)
        runtime.flip_to(self.serving)
        write_execution_profile(runtime_target=self.serving)
        update_state.write_update_state(update_state.UpdateState(
            **{'source_kind': 'published', 'installed_version': _RELEASE, 'runtime_target': str(self.serving), **record}))
        return self.serving

    def answer(self, program: list[str], **_options):
        """The installed runtimes' child commands."""
        self.ran.append(program[1:])
        target = Path(program[0]).parent.parent
        if '-c' in program:
            version = self.versions.get(target, _RELEASE)
            return SimpleNamespace(returncode=0 if version else 1, stdout=f'{version}\n')
        if program[1:] == ['setup', '--check']:
            return SimpleNamespace(returncode=0 if self.connections_current else 1)
        if program[1:] == ['_drift-plan']:
            plan = {'ok': True, 'schema_version': 2, 'runtime_version': self.versions[target], 'drift': bool(self.data_steps),
                    'planned': self.data_steps}
            return SimpleNamespace(returncode=3 if self.data_steps else 0, stdout=json.dumps(plan))
        assert program[1:] == ['setup', '--refresh-templates', '--yes']
        return SimpleNamespace(returncode=self.setup_code)

    def activate(self, request, *, notify, update_lock):
        assert update_lock.is_held
        self.requests.append(request)
        notify('install', 'Installing the updated runtime')
        notify('warn', 'Cleanup', 'an old folder stayed')
        target = request.runtime_root / f'daecore-{request.target_version}'
        if self.outcome['status'].startswith('committed'):
            state = self.after_commit(update_state.update_state_from_payload(request.new_update_state))
            if not target.exists():
                self.installed(target.name, self.versions.get(target, request.candidate_version))
            update_state.write_update_state(state)
            runtime.flip_to(target)
        return runtime_switch.ActivationOutcome(detail='it stopped', target_dir=target, **self.outcome)

    def update(self, *, source: Path | None = None, name: str = _RELEASE, **plan) -> int:
        handover = self.tmp_path / 'staging' / 'plan.json'
        handover.parent.mkdir(exist_ok=True)
        handover.write_text(json.dumps({
            'version': _RELEASE, 'runtime_name': name, 'source': str(source) if source else None, **plan}), encoding='utf-8')
        return command.cmd_update(Namespace(handover=str(handover)))

    @property
    def request(self):
        [request] = self.requests
        return request

    def data_moves(self, status: str) -> None:
        """Make the stored-data transaction end in ``status``."""
        self.data_steps = [_UPDATED_DATA]
        self.monkeypatch.setattr(dispatch, 'verify_protocol', self.checked.append)
        self.monkeypatch.setattr(journal, 'prepare_request', lambda *_args: 'journal')
        self.monkeypatch.setattr(dispatch, 'dispatch', lambda **options: self.moved_data.append(options) or (
            runtime_switch.ActivationOutcome(status, 'the index is busy')))


@pytest.fixture
def machine(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    profile.invalidate_cache()
    daecore = Installation(tmp_path, monkeypatch)
    monkeypatch.setattr(runtime_use, 'runtime_run', daecore.answer)
    monkeypatch.setattr(activation, 'run_update_transition', daecore.activate)
    monkeypatch.setattr(candidate_checks, 'validate_runtime_candidate', lambda _target: None)
    monkeypatch.setattr(hardware, 'detect_gpu_hardware', lambda: hardware.GpuHardware(False, None))
    monkeypatch.setattr(profile, 'probe_hardware', lambda: profile.HardwareSnapshot('win32', 'AMD64', False, None, None))
    monkeypatch.setattr(accelerator, 'verify_runtime_provider', lambda _plan, **_options: (True, ''))
    monkeypatch.setattr(runtime, 'artifact_currency',
                        lambda root: runtime.RuntimeArtifacts(runtime_root=root, relay=_IN_STEP, launcher=_IN_STEP))
    monkeypatch.setattr(runtime, 'publish_seed_launcher', lambda _target: None)
    monkeypatch.setattr(runtime_change, 'assurance_intent_pending', lambda: False)
    monkeypatch.setattr(runtime_change, 'reconcile_assurance_intents', lambda: None)
    monkeypatch.setattr(events, 'emit_maintenance_event', lambda **event: daecore.events.append(event))
    monkeypatch.setattr(decoder_activation, 'enroll_reader',
                        lambda target: daecore.enrolled.append(target) or contextlib.nullcontext())
    yield daecore
    profile.invalidate_cache()


def _tree(machine, *, hashed='a' * 64) -> Path:
    tree = machine.tmp_path / 'tree'
    tree.mkdir(exist_ok=True)
    machine.monkeypatch.setattr(package_build, 'source_tree_hash', lambda _path: hashed)
    machine.monkeypatch.setattr(release_notices, 'committed_revision', lambda _path: None)
    return tree


def _block_startup(machine) -> None:
    recovery = SimpleNamespace(status=uninstall_transaction.RecoveryStatus.FAILED, spawn_allowed=False, as_dict=dict)
    machine.monkeypatch.setattr(uninstall_transaction, 'inspect_uninstall_transaction', lambda: recovery)


def test_a_failed_version_check_is_not_read_as_a_version(monkeypatch, tmp_path):
    def answer(code):
        return lambda *_args, **_options: subprocess.CompletedProcess([], code, stdout=' 1.2.0\n')

    monkeypatch.setattr(runtime_use, 'runtime_run', answer(0))
    assert installed_runtime.installed_version(tmp_path) == '1.2.0'
    monkeypatch.setattr(runtime_use, 'runtime_run', answer(1))
    assert installed_runtime.installed_version(tmp_path) is None


def test_a_newer_release_is_installed_and_its_agent_files_follow(machine, capsys):
    assert machine.update() == exit_codes.OK
    shown = capsys.readouterr()
    assert machine.request.requirement_version == _RELEASE and machine.request.wheels == ()
    assert machine.ran[-1] == ['setup', '--refresh-templates', '--yes']
    checked, version, warned, updated, _service, _notes = [
        row for row in shown.out.splitlines()[1:] if row.strip()]
    assert re.fullmatch(r'    Installation checked · [\d.]+s', checked) and version == '  v1.1.0 → v1.2.0'
    assert warned == '  ▲ Cleanup — an old folder stayed' and updated.startswith('✓ Updated ·') and not shown.err


@pytest.mark.parametrize(('change', 'said'), [
    ({'runtime_target': 'elsewhere'}, 'does not match the active runtime'),
    ({'installed_version': '1.1.9'}, 'does not match the active runtime'),
], ids=['another-runtime', 'another-version'])
def test_a_record_that_does_not_name_the_new_runtime_fails_the_update(machine, capsys, change, said):
    machine.after_commit = lambda state: replace(state, **change)
    assert machine.update() == exit_codes.FAILED
    shown = capsys.readouterr()
    assert 'The installed version was not recorded' in shown.err and said in shown.err and '✓' not in shown.out


@pytest.mark.parametrize(('reports', 'said'), [
    (None, 'runtime identity could not be read'), ('1.1.9', 'does not match the active runtime'),
], ids=['silent', 'another-version'])
def test_a_new_runtime_that_does_not_report_its_release_fails_the_update(machine, capsys, reports, said):
    machine.versions[paths.home() / 'runtime' / f'daecore-{_RELEASE}'] = reports
    assert machine.update() == exit_codes.FAILED
    assert said in capsys.readouterr().err


def test_failed_agent_files_are_reported_before_a_startup_block(machine, capsys):
    _block_startup(machine)
    machine.setup_code = 9
    assert machine.update() == exit_codes.FAILED
    shown = capsys.readouterr()
    assert 'setup exited with code 9' in shown.out and 'startup blocked' not in shown.out


@pytest.mark.parametrize('restarted', [True, False])
def test_the_index_rebuild_is_announced_only_by_a_service_that_runs(machine, capsys, restarted):
    from daecore.daemon import status

    machine.outcome['daemon_restarted'] = restarted
    machine.monkeypatch.setattr(status, 'build_snapshot', dict)
    machine.monkeypatch.setattr(status, 'rebuild_outlook', lambda _snapshot: ('background', None))
    assert machine.update() == exit_codes.OK
    assert ('Daecore updates them in the background' in capsys.readouterr().out) is restarted


@pytest.mark.parametrize('damaged', [False, True])
def test_a_repair_goes_to_a_sibling_and_an_ordinary_update_does_not(machine, damaged):
    if damaged:
        machine.serve(f'daecore-{_RELEASE}')
        machine.monkeypatch.setattr(candidate_checks, 'validate_runtime_candidate', _refuse('a file is missing'))
    assert machine.update() == exit_codes.OK
    assert (machine.request.target_version != _RELEASE) is damaged


def _refuse(why: str):
    def refuse(*_args, **_options):
        raise RuntimeError(why)
    return refuse


def test_a_runtime_that_cannot_be_named_stops_the_update(machine, capsys):
    machine.serve(f'daecore-{_RELEASE}')
    machine.monkeypatch.setattr(candidate_checks, 'validate_runtime_candidate', _refuse('a file is missing'))
    machine.monkeypatch.setattr(runtime_change, 'flavored_candidate', _refuse('every sibling is in use'))
    assert machine.update() == exit_codes.FAILED
    shown = capsys.readouterr()
    assert not machine.requests and 'Could not prepare the installation — every sibling is in use' in shown.err


def test_an_unresolved_recovery_refuses_every_update(machine, capsys):
    machine.monkeypatch.setattr(dispatch, 'unresolved_recovery', lambda _lock: 'an earlier update is unfinished')
    assert machine.update() == exit_codes.FAILED
    assert not machine.ran
    assert 'The interrupted update is still unfinished — an earlier update is unfinished' in capsys.readouterr().err


def test_a_plan_that_cannot_be_read_is_refused_with_the_way_to_start(machine, capsys):
    assert command.cmd_update(Namespace(handover=str(machine.tmp_path / 'gone.json'))) == exit_codes.USAGE
    said = capsys.readouterr().err
    assert 'Update source could not be resolved' in said and 'the update plan could not be read' in said
    assert 'daecore update --help' in said and 'Update request refused' in said


def test_a_current_installation_enrolls_its_document_reader_and_says_so_in_one_line(machine, capsys):
    machine.serve(f'daecore-{_RELEASE}')
    assert machine.update() == exit_codes.OK
    assert machine.enrolled == [machine.serving] and not machine.requests
    assert len(capsys.readouterr().out.strip().splitlines()) == 1
    # A data update enrolls the reader in its own transaction.
    machine.data_moves('committed')
    assert machine.update() == exit_codes.OK
    assert machine.enrolled == [machine.serving]


@pytest.mark.parametrize(('status', 'code'), [('committed', exit_codes.OK), ('failed', exit_codes.FAILED)])
def test_stored_data_moves_in_its_own_transaction_without_an_installation(machine, capsys, status, code):
    machine.serve(f'daecore-{_RELEASE}')
    machine.data_moves(status)
    assert machine.update() == code
    shown = capsys.readouterr()
    assert not machine.requests and [options['journal_id'] for options in machine.moved_data] == ['journal']
    assert machine.checked == [machine.serving]
    assert ('Stored data updated' in shown.out) is (code == exit_codes.OK)
    assert ('Checking the installation' in shown.err and '— the index is busy' in shown.err) is (code != exit_codes.OK)


@pytest.mark.parametrize(('status', 'told', 'left'), [
    ('failed-restored', False, 'stored data'), ('failed', True, 'stored data'),
    ('committed-incomplete', True, 'cleaning up and starting Daecore'),
])
def test_an_unfinished_data_update_is_told_once_and_says_what_is_left(machine, capsys, status, told, left):
    machine.serve(f'daecore-{_RELEASE}')
    machine.data_moves(status)
    assert machine.update() == exit_codes.FAILED
    shown = capsys.readouterr()
    # The worker of a restored update tells the failure itself.
    assert ('the index is busy' in shown.err) is told and 'the index is busy' not in shown.out
    assert 'Update not finished' in shown.out and f'Still to do: {left}' in shown.out


def test_stored_data_does_not_move_without_a_record_of_what_is_installed(machine, capsys):
    machine.serve(f'daecore-{_RELEASE}')
    update_state.update_state_path().unlink()
    machine.data_moves('committed')
    assert machine.update() == exit_codes.FAILED
    assert not machine.moved_data and 'provenance is required' in capsys.readouterr().err


@pytest.mark.parametrize('change', [{'ok': False}, {'schema_version': 1}, {'drift': False}, {'runtime_version': '9.9.9'}],
                         ids=lambda change: next(iter(change)))
def test_a_data_plan_that_does_not_add_up_is_not_followed(monkeypatch, change):
    plan = {'ok': True, 'schema_version': 2, 'runtime_version': _RELEASE, 'drift': True, 'planned': [_UPDATED_DATA]}

    def asked(payload):
        monkeypatch.setattr(runtime_use, 'runtime_run', lambda *_args, **_options: SimpleNamespace(
            returncode=3, stdout=json.dumps(payload)))
        return stored_data.remaining_reconcile_rules('daecore', '.', expected_version=_RELEASE)

    assert [rule.name for rule in asked(plan)] == ['schema']
    assert asked({**plan, **change}) is None


@pytest.mark.parametrize('setup_code', [0, 9])
def test_stale_agent_files_are_rewritten_without_an_installation(machine, capsys, setup_code):
    machine.serve(f'daecore-{_RELEASE}')
    machine.connections_current, machine.setup_code = False, setup_code
    assert machine.update() == (exit_codes.FAILED if setup_code else exit_codes.OK)
    shown = capsys.readouterr()
    assert not machine.requests and machine.ran[-1] == ['setup', '--refresh-templates', '--yes']
    assert ('✓ Agent connections updated' in shown.out and '\n  v1.2.0\n' in shown.out) is (setup_code == 0)
    assert ('Agent connections not updated — setup exited with code 9' in shown.out) is (setup_code == 9)


@pytest.mark.parametrize('refused', [None, 'the saved request is unreadable'])
def test_waiting_health_check_settings_alone_are_applied(machine, capsys, refused):
    applied = []
    machine.serve(f'daecore-{_RELEASE}')
    machine.monkeypatch.setattr(runtime_change, 'assurance_intent_pending', lambda: True)
    machine.monkeypatch.setattr(runtime_change, 'reconcile_assurance_intents', lambda: applied.append(1) or refused)
    assert machine.update() == (exit_codes.FAILED if refused else exit_codes.OK)
    assert applied == [1] and not machine.requests
    shown = capsys.readouterr()
    assert (f'Health-check settings not saved — {refused}' in shown.err) is bool(refused)
    assert ('✓ Installation repaired' in shown.out) is not bool(refused)


def test_health_check_settings_are_left_alone_when_none_wait(machine):
    machine.serve(f'daecore-{_RELEASE}')
    machine.connections_current = False
    machine.monkeypatch.setattr(runtime_change, 'reconcile_assurance_intents', _refuse('nothing waits'))
    assert machine.update() == exit_codes.OK


def _built(machine, **fields):
    """What building the tree now gives."""
    made = source_build.SourceWheels(**{'wheels': ('daecore.whl',), 'version': _RELEASE, 'core_identity': None,
                                        'core_built': None, 'events': ({'kind': 'update.core_reuse'},), **fields})
    machine.monkeypatch.setattr(package_install, 'require_uv', lambda _python: 'uv')
    return made


def test_a_tree_that_must_be_built_here_is_built_once_in_the_staging_folder(machine):
    tree, built = _tree(machine), []

    def build(source, folder, **_options):
        assert folder.is_dir()
        built.append((source, folder.name))
        return _built(machine)

    _built(machine)
    machine.monkeypatch.setattr(source_build, 'build_wheels', build)
    assert machine.update(source=tree, name='1.2.0+srcabc') == exit_codes.OK
    assert built == [(tree, 'wheels')] and machine.request.wheels == ('daecore.whl',)
    assert machine.events == [{'kind': 'update.core_reuse'}]
    assert update_state.read_update_state().source_hash == 'a' * 64


def test_a_tree_that_cannot_be_built_installs_nothing(machine, capsys):
    tree = _tree(machine)
    _built(machine)
    machine.monkeypatch.setattr(source_build, 'build_wheels', _refuse('cargo is missing'))
    assert machine.update(source=tree) == exit_codes.FAILED
    shown = capsys.readouterr()
    assert not machine.requests and 'Could not build the source tree — cargo is missing' in shown.err
    assert '✗ Update failed' in shown.out


def test_a_tree_edited_during_its_build_installs_nothing(machine, capsys):
    tree = _tree(machine)

    def build(*_args, **_options):
        _tree(machine, hashed='b' * 64)
        return _built(machine)

    _built(machine)
    machine.monkeypatch.setattr(source_build, 'build_wheels', build)
    assert machine.update(source=tree) == exit_codes.FAILED
    assert not machine.requests and 'Source files changed during the build' in capsys.readouterr().err


@pytest.mark.parametrize(('failure', 'code', 'said'), [
    (profile.ProfileNotSupported('cuda', 'this machine has no NVIDIA GPU', ('auto', 'cpu')), exit_codes.USAGE,
     ('Accelerator override is not supported on this machine', 'daecore setup --accelerator <auto|cpu>')),
    (RuntimeError('the provider cannot be loaded'), exit_codes.FAILED,
     ('Current accelerator could not be verified', 'the active runtime is unchanged')),
], ids=['unsupported', 'unverified'])
def test_a_recorded_device_that_cannot_be_used_installs_nothing(machine, capsys, failure, code, said):
    def select(*_args):
        raise failure

    machine.monkeypatch.setattr(profile, 'select_update_target', select)
    assert machine.update() == code
    shown = capsys.readouterr().err
    assert not machine.requests and all(part in shown for part in said)


def test_a_pinned_device_the_serving_runtime_lost_gets_its_own_sibling_of_a_new_release(machine):
    machine.monkeypatch.setattr(accelerator, 'verify_runtime_provider', lambda _plan, *, python_executable: (
        Path(python_executable).parent.parent != machine.serving, 'the provider is damaged'))
    assert machine.update() == exit_codes.OK
    assert machine.request.requested_mode == 'cpu' and machine.request.target_version != _RELEASE


def test_a_newer_release_over_an_unproven_installation_is_an_update_not_a_repair(machine, capsys):
    machine.monkeypatch.setattr(profile, 'activation_proven', lambda: False)
    assert machine.update() == exit_codes.OK
    assert machine.request.target_version == _RELEASE
    assert 'Repair' not in capsys.readouterr().out


def test_an_unproven_installation_of_this_release_is_repaired(machine, capsys):
    machine.serve(f'daecore-{_RELEASE}')
    machine.monkeypatch.setattr(profile, 'activation_proven', lambda: False)
    assert machine.update() == exit_codes.OK
    assert machine.request.target_version != _RELEASE and 'Repaired' in capsys.readouterr().out


def test_a_tree_installed_beside_the_handover_keeps_the_relay_it_was_built_with(machine, tmp_path):
    inherited, installs = [], []
    machine.monkeypatch.setattr(package_install, 'install_runtime', lambda *args, **options: installs.append((args, options)))
    machine.monkeypatch.setattr(source_build, 'inherit_relay_receipt', lambda *runtimes: inherited.append(runtimes))
    tree = LocalTree(UpdatePlan(tmp_path / 'built', str(_tree(machine)), _RELEASE, _RELEASE, _RELEASE, wheels=('a.whl',)))
    tree.install(tmp_path / 'built', _RELEASE)
    assert len(installs) == 1 and inherited == []
    tree.install(tmp_path / 'sibling', _RELEASE)
    assert len(installs) == 2 and inherited == [(tmp_path / 'built', tmp_path / 'sibling')]


def test_a_core_that_cannot_be_kept_is_a_warning(machine, tmp_path, capsys):
    tree = LocalTree(UpdatePlan(tmp_path / 'built', str(_tree(machine)), _RELEASE, _RELEASE, _RELEASE,
                                core_identity='c' * 64, core_built='core.whl'))
    machine.monkeypatch.setattr(package_build, 'installed_core_identity', lambda _runtime: 'c' * 64)
    for failure in (None, 'the disk is full'):
        machine.monkeypatch.setattr(package_build, 'store_core_wheel', lambda *_args, why=failure: why)
        tree.keep_core(tmp_path / 'built')
        assert ('Compiled core not kept for reuse — the disk is full' in capsys.readouterr().out) is bool(failure)


def test_an_installation_without_a_recorded_device_is_adopted_before_any_gpu_comparison(machine):
    machine.serve(f'daecore-{_RELEASE}')
    profile.remove_state()
    machine.monkeypatch.setattr(hardware, 'inspect_runtime_identity', lambda _python: ('cpu', hardware.ONNX_RUNTIME_VERSION))
    machine.monkeypatch.setattr(profile, 'probe_hardware', _refuse('no device is compared yet'))
    assert machine.update() == exit_codes.OK
    assert (machine.request.requested_mode, machine.request.before_journal) == ('auto', None)


def _measured(machine, outcome: str, kept: str) -> None:
    """A laptop whose automatic choice already compared its GPU with the CPU."""
    device = profile.HardwareSnapshot('win32', 'AMD64', True, 'Intel Iris Xe', 'intel', '32.1')
    simulate_timing_device(machine.monkeypatch, lambda: device)
    profile.write_speed_check(gpu_timing(outcome, kept, adapter=device.gpu_detail, driver=device.gpu_driver))
    profile.write_activation(
        requested_mode='auto', requested_source='auto', profile=profile.profile_for_mode('vulkan' if kept == 'gpu' else 'cpu'),
        runtime_target=str(machine.serving), onnx_runtime_version=hardware.ONNX_RUNTIME_VERSION,
        selection_reason='measured', verification_detail='tested')


def test_a_device_change_never_installs_into_the_tree_that_is_running(machine):
    """The packages are right and only the device is not, so the same tree goes into a folder of its own."""
    tree = _tree(machine)
    machine.serve(f'daecore-{_RELEASE}', source_kind='local', source_path=str(tree), source_hash='a' * 64)
    _measured(machine, 'cpu', 'cpu')
    machine.monkeypatch.setattr(accelerator, 'verify_runtime_provider', lambda _plan, *, python_executable: (
        Path(python_executable).parent.parent != machine.serving, 'the provider is damaged'))

    assert machine.update(source=tree, wheels=['daecore.whl']) == exit_codes.OK

    assert machine.request.target_version != _RELEASE and machine.request.requirement_version == _RELEASE
    assert update_state.read_update_state().source_hash == 'a' * 64


@pytest.mark.parametrize(('outcome', 'proven'), [('gpu', True), ('unstable', False)])
def test_a_new_runtime_proves_again_only_a_gpu_that_won_its_timing(machine, outcome, proven):
    _measured(machine, outcome, 'gpu')
    execution = update_hardware.inspect_execution('python', machine.serving, replacing=True)
    assert execution.accelerator_mode == 'vulkan' and bool(execution.timing and execution.timing.cached) is proven


def test_the_memory_kept_free_on_the_gpu_is_the_configured_one(machine):
    from daecore.inference import memory_budget

    paths.home().mkdir(exist_ok=True)
    (paths.home() / 'daecore.toml').write_text('schema_version = 2\n[resources]\ngpu_reserve_mb = 64\n', encoding='utf-8')
    memory_budget.pin_gpu_reserve_mb(None)
    try:
        assert machine.update() == exit_codes.OK
        assert memory_budget.gpu_reserve_mb() == 64
    finally:
        memory_budget.pin_gpu_reserve_mb(None)
