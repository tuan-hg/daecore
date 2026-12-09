"""Profile configuration keeps release identity and uses the recovery owner."""
from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.daemon import profile_setup as setup
from daecore.daemon import release_notices, runtime_change, runtime_retirement
from daecore.daemon.update import dispatch as update_dispatch
from daecore.daemon.update import state as update_state
from daecore.inference import profile
from daecore.operations.registry import descriptor_for, operation_type_for_cli
from daecore.setup.cli import parse_args


def test_accelerator_mode_is_advanced_and_has_runtime_authority():
    from daecore.operations.contract import Authority, Effect
    from daecore.setup.cli import build_parser

    plain, full = io.StringIO(), io.StringIO()
    build_parser().print_help(plain)
    parser = build_parser()
    parser.help_all = True
    parser.print_help(full)
    assert '--accelerator' not in plain.getvalue() and '--accelerator MODE' in full.getvalue()
    args = parse_args(['--accelerator', 'cpu'])
    args.cmd = 'setup'
    operation = operation_type_for_cli(args)
    assert operation == 'daecore.cli.setup.accelerator'
    assert descriptor_for(operation).permits(Authority.RUNTIME, Effect.REPLACE)


def test_accelerator_hints_name_every_accepted_mode():
    """Only `--help --all` lists the flag, so its hints are where most people learn the modes."""
    from daecore.doctor.guidance import action_for_reason

    listed = profile.PROFILE_STATE_REPAIR.removeprefix('daecore setup --accelerator <')
    listed = listed.removesuffix('>').split('|')
    assert sorted(listed) == sorted(profile.SUPPORTED_MODES)
    for mode in listed:
        assert parse_args(['--accelerator', mode]).accelerator == mode
    assert action_for_reason('acceleration_not_active') == f'Run `{profile.PROFILE_STATE_REPAIR}`.'


@pytest.mark.parametrize('options', [
    ['--host', 'codex'], ['--plan', 'plan.yaml'], ['--yes'], ['--check'],
    ['--force'], ['--refresh-templates'],
])
def test_accelerator_mode_refuses_mixed_host_actions(options):
    with pytest.raises(SystemExit) as error:
        parse_args(['--accelerator', 'cpu', *options])
    assert error.value.code == 2


def test_retired_update_override_is_not_an_alias():
    from daecore.cli.parser.builder import build_parser
    with pytest.raises(SystemExit) as error:
        build_parser().parse_args(['update', '--accelerator', 'cpu'])
    assert error.value.code == 2


@pytest.fixture
def environment(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    predecessor = tmp_path / 'installed'
    predecessor.mkdir()
    current = [predecessor]
    prior = update_state.UpdateState(source_kind='local', installed_version='1.0',
                                    runtime_target=str(predecessor), source_path=str(tmp_path / 'changed-checkout'),
                                    source_hash='approved-source', source_revision='original-revision')
    receipt = [prior]
    monkeypatch.setattr(setup.runtime, 'current_target', lambda: current[0])
    monkeypatch.setattr(setup.update_state, 'read_update_state', lambda: receipt[0])
    monkeypatch.setattr(setup.update_state, 'read_pending_update_state', lambda: None)
    monkeypatch.setattr(update_dispatch, 'recover_pending', lambda **kw: None)
    monkeypatch.setattr(runtime_retirement, 'durable_pending_target', lambda: None)
    monkeypatch.setattr(profile, 'load_state_strict', lambda: None)
    monkeypatch.setattr(profile, 'resolve_requested', lambda mode: SimpleNamespace(profile=profile.FLOOR_PROFILE))
    monkeypatch.setattr('daecore.inference.accelerator.verify_runtime_provider', lambda *a, **kw: (False, 'needs change'))
    monkeypatch.setattr(setup, 'capture_packages', lambda *a: SimpleNamespace(
        version='1.0', origins={'daecore': None}, wheels=('daecore-1.0-py3-none-any.whl',)))
    monkeypatch.setattr(setup.runtime, 'publish_seed_launcher', lambda *a: None)
    def reconcile(*, source):
        assert source == 'setup'
    monkeypatch.setattr(runtime_change, 'reconcile_assurance_intents', reconcile)
    def forbidden(*a, **kw):
        pytest.fail('same-release setup must not resolve a release or checkout')
    monkeypatch.setattr(release_notices, 'poll_pypi_latest', forbidden)
    monkeypatch.setattr('daecore.package_build.source_tree_hash', forbidden)
    return prior, current, receipt


@pytest.mark.parametrize('outcome', ['committed', 'failed-restored', 'restoration-failed', 'committed-incomplete'])
def test_same_release_uses_transaction_and_reports_recovery(environment, monkeypatch, capsys, outcome):
    from tests.term.shape import closing_verdicts

    prior, current, receipt = environment
    requests = []
    def transition(request, **kwargs):
        requests.append(request)
        assert request.candidate_version == prior.installed_version
        assert request.explicit_accelerator is True
        assert request.pip_install is not None
        # The recovery kit rebuilds a lost candidate from exactly these packages.
        assert request.wheels == ('daecore-1.0-py3-none-any.whl',)
        selected = update_state.update_state_from_payload(request.new_update_state)
        assert (selected.source_path, selected.source_hash, selected.source_revision) == (
            prior.source_path, prior.source_hash, prior.source_revision)
        target = Path(selected.runtime_target)
        if outcome == 'committed':
            current[0], receipt[0] = target, selected
        return SimpleNamespace(status=outcome, target_dir=target, detail='transaction evidence')
    monkeypatch.setattr(setup.activation, 'run_update_transition', transition)
    result = setup.configure_accelerator('cpu')
    assert len(requests) == 1
    assert result == (0 if outcome == 'committed' else 1)
    if outcome != 'committed':
        assert receipt[0] == prior
    # The verdict names the change; a failure is told on its row and the verdict says what remains.
    captured = capsys.readouterr()
    verdict = closing_verdicts(captured.out)
    if outcome == 'committed':
        assert len(verdict) == 1 and verdict[0].startswith('Acceleration changed — ')
    else:
        assert '✗ The runtime change failed — transaction evidence' in captured.err
        assert verdict == ['Acceleration change did not finish — ' + (
            'Previous runtime restored' if outcome == 'failed-restored'
            else 'The recovery result above describes what remains')]


def test_pending_recovery_failure_prevents_a_fresh_candidate(environment, monkeypatch, capsys):
    from daecore.daemon.update import journal as update_journal

    # A recovery that could not finish keeps its update pending.
    update_journal.active_path().parent.mkdir(parents=True, exist_ok=True)
    update_journal.active_path().write_text('{}', encoding='utf-8')
    monkeypatch.setattr(update_dispatch, 'recover_pending',
                        lambda **kw: SimpleNamespace(status='restoration-failed', detail='still fenced'))
    monkeypatch.setattr(setup, 'capture_packages', lambda *a: pytest.fail('must finish recovery first'))
    assert setup.configure_accelerator('cpu') == 1
    assert 'still requires recovery' in capsys.readouterr().err


@pytest.mark.parametrize('managed', [True, False])
def test_cpu_seed_builds_and_managed_retry_finishes_publication(environment, monkeypatch, managed):
    prior, current, receipt = environment
    if not managed:
        current[0] = None
        monkeypatch.setattr(setup.sys, 'prefix', prior.runtime_target)
    state = SimpleNamespace(active_profile='cpu.r4', requested_mode='cpu', requested_source='explicit',
                            pending=None, acceleration_unfinished=None, verification={'result': 'pass'})
    monkeypatch.setattr(profile, 'load_state_strict', lambda: state)
    monkeypatch.setattr(profile, 'active_profile', lambda: object())
    monkeypatch.setattr(profile, 'effective_suspect', lambda _: None)
    probes, transitions, reconciled, publications = [], [], [], []
    monkeypatch.setattr('daecore.inference.accelerator.verify_runtime_provider',
                        lambda *a, **kw: probes.append(kw['python_executable']) or (True, 'verified'))
    monkeypatch.setattr(runtime_change, 'reconcile_assurance_intents', lambda **kw: reconciled.append(kw))
    def publish(target):
        publications.append(target)
        if managed and len(publications) == 1:
            raise OSError('launcher publication interrupted')
    monkeypatch.setattr(setup.runtime, 'publish_seed_launcher', publish)

    def transition(request, **kwargs):
        transitions.append(request)
        receipt[0] = update_state.update_state_from_payload(request.new_update_state)
        current[0] = Path(receipt[0].runtime_target)
        return SimpleNamespace(status='committed', target_dir=current[0], detail='verified')
    monkeypatch.setattr(setup.activation, 'run_update_transition', transition)
    if managed:
        assert setup.configure_accelerator('cpu') == 1
        assert not transitions and not reconciled
    assert setup.configure_accelerator('cpu') == 0
    assert len(transitions) == (0 if managed else 1)
    assert len(probes) == (2 if managed else 0)
    assert publications == [current[0]] * (2 if managed else 1)
    assert reconciled == [{'source': 'setup'}]


def test_artifact_receipt_round_trip_has_no_passive_release_poll(tmp_path, monkeypatch):
    state = update_state.UpdateState(source_kind='artifact', installed_version='1.0',
                                    runtime_target=str(tmp_path / 'runtime'), source_path='file:///exact.whl',
                                    source_hash='artifact-identity')
    restored = update_state.update_state_from_payload(update_state.update_state_payload(state))
    assert restored == state
    monkeypatch.setattr(update_state, 'read_update_state', lambda: restored)
    monkeypatch.setattr(release_notices, 'poll_pypi_latest', lambda **kw: pytest.fail('an artifact has no moving release source'))
    assert release_notices.refresh_release_notice() is False
