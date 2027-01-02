"""Normal-update data/maintenance boundary tests; model inference is isolated."""

from __future__ import annotations

import json
import os
import socket
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore import reconcile
from daecore.daemon import runtime
from daecore.daemon.maintenance.status import read_maintenance_status
from daecore.daemon.update import artifacts as update_artifacts
from daecore.daemon.update import convergence as update_convergence
from daecore.daemon.update import dispatch as update_dispatch
from daecore.daemon.update import journal as update_journal
from daecore.daemon.update import model_evidence, transaction
from daecore.daemon.update import preimage as update_preimage
from daecore.daemon.update import protocol as update_protocol
from daecore.daemon.update import rollback as update_rollback
from daecore.daemon.update import state as update_state
from daecore.inference import profile
from daecore.inference.accelerator import runtime_install_plan
from daecore.operations.contract import Initiator
from daecore.operations.runtime import operation_scope
from daecore.relay_support.runtime_selection import installed_package_root
from daecore.retrieval import rebuild
from tests._helpers.scanner import only_windows_refuses


@pytest.mark.skipif(os.name != 'nt', reason='Windows legacy console encoding')
@pytest.mark.parametrize('encoding', ['utf-8', 'cp1252'])
def test_worker_keeps_the_forwarded_terminal_encoding(installation, monkeypatch, encoding):
    import io
    import subprocess
    import sys

    from daecore.daemon.update.ownership import update_lock_path
    from daecore.held_lock import acquire_held_lock
    from tests._helpers.update_worker import EndedWorker

    start = subprocess.Popen
    samples = []

    def child(command, **kwargs):
        prefix = command[1:command.index('-m')]
        assert '-I' in prefix
        with start([sys.executable, *prefix, '-c', 'print("verified · café")'], env=kwargs['env'],
                   stdout=subprocess.PIPE) as sample:
            samples.append(sample.stdout.read())
        return EndedWorker(1)  # only exercise the actual launch boundary

    monkeypatch.setattr(subprocess, 'Popen', child)
    output = io.TextIOWrapper(io.BytesIO(), encoding=encoding)
    monkeypatch.setattr(sys, 'stdout', output)
    with acquire_held_lock(update_lock_path(installation.home)) as lock:
        result = update_dispatch.dispatch(update_lock=lock, journal_id=installation.payload['id'])
    assert result.status == 'restoration-failed'
    assert samples == [('verified · café' + os.linesep).encode(encoding)]


def _scans(path, directory) -> bool:
    """Whether a scan reads this directory; POSIX copies scan held descriptors, which are never paths."""
    return not isinstance(path, int) and Path(path) == directory


def _both_models_ready(_config, **_kwargs):
    from daecore.inference.model_preparation import PrepareResult, RolePrepareOutcome

    return PrepareResult(tuple(RolePrepareOutcome(name, 'ready', name + ' proof')
                               for name in ('embedder', 'reranker')))


@pytest.fixture
def installation(tmp_path, monkeypatch, request):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("DAECORE_HOME", str(home))
    from tests._authority_fixtures import write_authority
    from tests._helpers.runtime_targets import write_installed_package

    write_authority(home)
    endpoint = socket.socket()
    endpoint.bind(("127.0.0.1", 0))
    monkeypatch.setenv("DAECORE_DAEMON_PORT", str(endpoint.getsockname()[1]))
    candidate = home / "runtime" / "daecore-0.2.0-candidate"
    old = home / "runtime" / "daecore-0.2.0-old"
    candidate.mkdir(parents=True)
    old.mkdir()
    write_installed_package(candidate)
    from daecore.daemon.runtime import enroll_runtime, record_runtime_outcome

    enroll_runtime(candidate)
    enroll_runtime(old)
    record_runtime_outcome(old, verified=True)
    monkeypatch.setattr("daecore.daemon.identity.installed_payload_sha256", lambda _: "a" * 64)
    monkeypatch.setattr(
        "daecore.daemon.identity.runtime_fingerprint_for_install", lambda _: "b" * 32
    )
    monkeypatch.setattr(
        "daecore.inference.accelerator.ensure_runtime_provider", lambda *a, **kw: None
    )
    monkeypatch.setattr("daecore.inference.model_preparation.prepare_models", _both_models_ready)
    bundled = getattr(request, 'param', None) == 'bundled'
    if bundled:
        from tests._helpers.relay_install import bundled_runtime

        for target, version in ((old, b'old'), (candidate, b'new')):
            bundled_runtime(target, program=version, helper=version, notices=version)
    else:
        monkeypatch.setattr(runtime, "publish_relay", lambda _: None)
    selected = profile.profile_for_mode('cpu')
    with operation_scope(
        'daecore.cli.update', initiator=Initiator.CLI
    ):
        if bundled:
            runtime.publish_relay(old)
        runtime.flip_to(old)
        record = profile.write_activation(
            requested_mode="cpu",
            requested_source="explicit",
            profile=selected,
            runtime_target=str(old),
            onnx_runtime_version=runtime_install_plan("cpu").runtime_version,
            selection_reason="test predecessor",
            verification_detail="test native boundary",
        )
        receipt = update_state.UpdateState("published", "0.2.0", str(old), checked_at=1.0)
        update_state.write_update_state(receipt)
    requested = SimpleNamespace(
        candidate_version="0.2.0",
        predecessor_exe=str(old / "Scripts" / "daecore.exe"),
        requested_mode='cpu',
        requested_source="explicit",
        restart_daemon=False,
        new_update_state=update_state.update_state_payload(
            update_state.UpdateState("published", "0.2.0", str(candidate), checked_at=2.0)
        ),
    )
    journal_id = update_journal.prepare_request(requested, candidate, explicit_accelerator=False)
    payload, directory = update_journal.read_request(journal_id)
    yield SimpleNamespace(
        home=home,
        old=old,
        candidate=candidate,
        record=record,
        receipt=receipt,
        payload=payload,
        directory=directory,
    )
    endpoint.close()


@pytest.mark.parametrize('installation', ['bundled'], indirect=True)
@pytest.mark.parametrize('fail_after_switch', [True, False])
def test_bundled_relay_follows_the_transaction_decision(installation, monkeypatch, fail_after_switch):
    item = installation
    command = runtime.native_relay_command()
    program = Path(command[0])
    assert program.read_bytes() == b'old'
    observed = []
    verify = update_convergence.verify_candidate

    def check(*args, **kwargs):
        observed.append((runtime.current_target(), program.read_bytes()))
        if fail_after_switch:
            raise RuntimeError('injected failure after the switch')
        return verify(*args, **kwargs)

    monkeypatch.setattr(update_convergence, 'verify_candidate', check)
    transaction._execute(item.payload, item.directory)
    assert (item.candidate, b'new') in observed
    target, data, status = ((item.old, b'old', 'failed-restored') if fail_after_switch
                            else (item.candidate, b'new', 'committed'))
    assert json.loads((item.directory / 'result.json').read_text())['status'] == status
    assert runtime.current_target() == target and runtime.native_relay_command() == command
    assert runtime.artifact_currency(target).relay.current
    assert program.read_bytes() == program.with_name('mcp_relay.py').read_bytes() == data


def test_a_directml_request_is_refused(installation):
    request = SimpleNamespace(**{name: installation.payload[name] for name in (
        'candidate_version', 'predecessor_exe', 'requested_source',
        'restart_daemon', 'new_update_state',
    )}, requested_mode='dml')
    update_journal.active_path().unlink()
    with pytest.raises(RuntimeError, match='accelerator mode is invalid'):
        update_journal.prepare_request(request, installation.candidate)
    assert not update_journal.active_path().exists()


def test_empty_installation_update_checkpoints_before_selecting_and_reopens(installation):
    from daecore.artifact_observation import ObservationBudget

    item = installation
    transaction._execute(item.payload, item.directory)
    state = update_journal.read_state(item.directory)
    assert state["checkpoint"]["empty"]
    assert Path(state["checkpoint"]["path"]).is_dir()
    assert state["data_verified"] and state["decided"]
    assert state["projection"]["memory_records"] == 0
    assert runtime.current_target() == item.candidate
    assert profile.load_state_strict().active_runtime["runtime_target"] == str(item.candidate)
    assert not read_maintenance_status().active
    assert not update_journal.active_path().exists()
    assert json.loads((item.directory / "result.json").read_text())["status"] == "committed"
    before = {path.name: path.read_bytes() for path in item.directory.iterdir() if path.is_file()}
    census = update_artifacts.observe_update_artifacts(item.home, ObservationBudget())
    artifact, = census.artifacts
    assert artifact.role == 'completed_update' and artifact.verification.state == 'metadata'
    assert artifact.cleanup == 'retained' and artifact.size.reclaimable is None
    assert dict(census.runtime_roles)[str(item.old)] == 'predecessor_runtime'
    assert before == {path.name: path.read_bytes() for path in item.directory.iterdir() if path.is_file()}


@pytest.mark.parametrize('roll_back', [False, True])
def test_update_reader_failure_keeps_the_data_decision_and_checks_the_restored_runtime(
    installation, monkeypatch, capsys, roll_back,
):
    from daecore.document_extraction import binding, level
    from tests._helpers.decoder_program import Program, supply_program

    item = installation
    selected = []

    def prepare(target, first, repair):
        selected.append((target, runtime.current_target()))
        if target == item.candidate:
            raise OSError('candidate reader unavailable')
        return Program(level.RuntimeLevel(item.home, target))

    supply_program(monkeypatch, prepare)
    if roll_back:
        def reject_candidate(*args, **kwargs):
            raise RuntimeError('independent recall proof failure')
        monkeypatch.setattr('daecore.daemon.update.proof.prove', reject_candidate)
    transaction._execute(item.payload, item.directory)
    result = json.loads((item.directory / 'result.json').read_bytes())
    assert 'candidate reader unavailable' in capsys.readouterr().out
    assert result['status'] == ('failed-restored' if roll_back else 'committed')
    assert selected == [(item.candidate, item.old)] + ([(item.old, item.old)] if roll_back else [])
    if roll_back:
        assert binding.installation_observation(item.home, item.old).state == 'held'
    else:
        assert runtime.current_target() == item.candidate
        assert binding.installation_observation(item.home, item.candidate).state == 'moment'


def test_update_without_initialized_key_refuses_before_cutover(installation, monkeypatch):
    item = installation
    monkeypatch.delenv('DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK')
    transaction._execute(item.payload, item.directory)
    result = json.loads((item.directory / 'result.json').read_text())
    assert result['status'] == 'failed-restored'
    assert 'no key material' in result['detail']
    assert runtime.current_target() == item.old
    assert not (item.home / 'keys').exists()


@pytest.mark.parametrize('fault', [None, 'unfinished', 'receipt_changed', 'child_failed', 'missing_phase',
                                   'unknown_phase', 'events_only'])
def test_read_window_measurement_requires_the_matching_successful_local_receipt(installation, fault, monkeypatch):
    from daecore.daemon import fence

    item = installation
    transaction._execute(item.payload, item.directory)
    result_path = item.directory / 'result.json'
    receipt = json.loads(result_path.read_bytes())
    # Feed the real reader a completed restart receipt. Process restart itself
    # is exercised by the update/restart boundary tests, not this timing test.
    receipt['daemon_restarted'] = True
    phases = ['fence_entry', 'fence_to_checkpoint_manifest', 'manifest_to_cutover',
              'cutover_to_reopen', 'restart']
    # The receipt keeps its own timings, so a busy event log can never push
    # them out of reach; the log alone supplies nothing.
    receipt['phase_durations_ms'] = dict.fromkeys(phases, 1000)
    if fault == 'missing_phase':
        del receipt['phase_durations_ms']['restart']
    elif fault == 'unknown_phase':
        receipt['phase_durations_ms']['recovery_convergence'] = 1000
    elif fault == 'events_only':
        del receipt['phase_durations_ms']
    update_protocol.write_record(result_path, receipt)
    rows = [dict(kind='update.phase_duration', phase=phase, update_id=item.payload['id'], duration_ms=1000)
            for phase in phases]
    if fault == 'unfinished':
        state = update_journal.read_state(item.directory)
        state['data_verified'] = False
        update_protocol.write_record(item.directory / 'state.json', state)
    elif fault == 'receipt_changed':
        update_protocol.write_record(result_path, dict(receipt, request_sha256='0' * 64))
    elif fault == 'child_failed':
        update_protocol.write_record(item.directory / 'child-exit.json', {
            'id': item.payload['id'], 'request_sha256': update_protocol.digest(item.payload), 'returncode': 1})
    logged = rows if fault == 'events_only' else []
    (item.home / 'daemon_events.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in logged), encoding='utf-8')
    request = SimpleNamespace(**{name: item.payload[name] for name in (
        'candidate_version', 'predecessor_exe', 'requested_mode', 'requested_source',
        'restart_daemon', 'new_update_state',
    )})
    request.predecessor_exe = str(item.candidate / 'Scripts' / 'daecore.exe')
    journal_id = update_journal.prepare_request(request, item.candidate)
    payload, directory = update_journal.read_request(journal_id)
    measurements = []

    def observe_entry(*_args, **kwargs):
        measurements.append(kwargs['update_read_measurement'])
        raise RuntimeError('stop before the next maintenance entry')

    monkeypatch.setattr(fence, 'enter_offline_maintenance', observe_entry)
    # A maintenance entry refused before any change ends the update as not applied.
    transaction._execute(payload, directory)
    result = json.loads((directory / 'result.json').read_text(encoding='utf-8'))
    assert (result['status'], result['repair']) == ('failed', 'daecore disable, then daecore update')
    measured, = measurements
    if fault is None:
        events, previous = measured
        assert previous == receipt
        # Only the completed receipt supplies the timing sample, whatever the log holds.
        assert sorted(events, key=lambda row: row['phase']) == sorted(rows, key=lambda row: row['phase'])
    else:
        assert measured is None


def test_the_read_window_trusts_only_the_newest_successful_receipt(installation, monkeypatch):
    from daecore import _atomic_file
    from daecore.daemon import fence

    item = installation
    request = SimpleNamespace(**{name: item.payload[name] for name in (
        'candidate_version', 'requested_mode', 'requested_source', 'restart_daemon',
        'new_update_state',
    )}, predecessor_exe=str(item.candidate / 'Scripts' / 'daecore.exe'))
    write = update_protocol.write_record
    atomic_write = _atomic_file.atomic_write_bytes

    def restarted(directory):
        receipt = json.loads((directory / 'result.json').read_bytes())
        if receipt['status'] == 'committed':
            # Record complete restart timings, as a real restart does.
            receipt['daemon_restarted'] = True
            receipt['phase_durations_ms'] = dict.fromkeys(
                ['fence_entry', 'fence_to_checkpoint_manifest', 'manifest_to_cutover', 'cutover_to_reopen',
                 'restart'], 1000)
            write(directory / 'result.json', receipt)
        return receipt['status']

    def update(refused=None):
        def guarded(path, payload, *args, **kwargs):
            if Path(path).name == refused:
                raise OSError(f'{refused} is locked')
            return atomic_write(path, payload, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(_atomic_file, 'atomic_write_bytes', guarded)
            payload, directory = update_journal.read_request(update_journal.prepare_request(request, item.candidate))
            transaction._execute(payload, directory)
        return restarted(directory)

    def measured():
        seen = []

        def observe_entry(*_args, **kwargs):
            seen.append(kwargs['update_read_measurement'])
            raise RuntimeError('stop before the next maintenance entry')

        with monkeypatch.context() as patch:
            patch.setattr(fence, 'enter_offline_maintenance', observe_entry)
            transaction._execute(*update_journal.read_request(update_journal.prepare_request(request, item.candidate)))
        return seen[0]

    transaction._execute(item.payload, item.directory)
    assert update() == 'committed'
    assert measured() is not None
    # A later success that could not replace the record leaves it naming
    # older evidence, which the newer completion order rules out.
    assert update(refused='.last-committed') == 'committed'
    assert measured() is None
    assert update() == 'committed'
    assert measured() is not None
    # A success that could not record its order cannot prove it is the
    # newest, so it removes the record.
    assert update(refused='.completed-order') == 'committed'
    assert not (item.directory.parent / '.last-committed').exists()
    assert measured() is None
    # When the record cannot be removed either, recovery stays open, so no
    # new update can read it until the next attempt finishes the job.
    assert update() == 'committed'
    unlink = Path.unlink

    def in_use(path, *args, **kwargs):
        if path.name == '.last-committed':
            raise PermissionError('the record is in use')
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, 'unlink', in_use)
        assert update(refused='.completed-order') == 'committed-incomplete'
    with pytest.raises(RuntimeError, match='still needs recovery'):
        update_journal.prepare_request(request, item.candidate)
    payload, directory = update_journal.read_request()
    transaction._execute(payload, directory)
    assert restarted(directory) == 'committed'
    assert measured() is not None


def test_receipts_in_another_request_format_are_retired_once_no_update_is_pending(installation):
    """A receipt from another update request format is neither readable nor recoverable here.

    Kept, it warned in status and held back checkpoint pruning forever. Routine cleanup now
    retires it once no update is pending. A receipt in this format whose records disagree
    stays evidence for its owner.
    """
    from daecore.artifact_observation import ObservationBudget
    from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES
    from daecore.resources.artifacts import needs_attention

    item = installation
    transaction._execute(item.payload, item.directory)
    root = item.directory.parent

    def copy_receipt(name, change):
        directory = root / name
        directory.mkdir()
        for path in item.directory.iterdir():
            if path.is_file():
                (directory / path.name).write_bytes(path.read_bytes())
        request = json.loads((directory / 'request.json').read_bytes())
        change(request)
        request['id'] = name
        (directory / 'request.json').write_bytes(json.dumps(request).encode())
        return directory

    older = copy_receipt('1' * 32, lambda request: request.update(skip_models=False))
    (older / 'erasure-before.enc').write_bytes(b'a file only the older release knew')
    disagreeing = copy_receipt('2' * 32, lambda request: None)

    def collect():
        with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['artifact-prune'], initiator=Initiator.SCHEDULER):
            return update_artifacts.collect_update_artifacts(item.home)

    census = {Path(entry.path).name: entry for entry in update_artifacts.observe_update_artifacts(
        item.home, ObservationBudget(seconds=float('inf'))).artifacts}
    assert (census[older.name].role, census[older.name].cleanup) == ('superseded_update', 'eligible')
    assert not needs_attention(census[older.name])
    assert census[disagreeing.name].cleanup == 'protected'
    assert [Path(result.path).name for result in update_artifacts.checkpoint_retention_blockers(item.home)] == [
        disagreeing.name]

    # A pending update may still need anything under its folder, so nothing goes.
    (item.home / 'runtime-update.json').write_text('{}', encoding='utf-8')
    collect()
    assert older.is_dir()
    (item.home / 'runtime-update.json').unlink()
    results = collect()
    assert {Path(result.path).name for result in results if result.status == 'failed'} == {disagreeing.name}
    assert not older.exists()
    assert disagreeing.is_dir() and item.directory.is_dir()


@pytest.mark.parametrize('unowned_receipt', [False, True])
def test_completed_results_keep_the_last_five_and_exclude_active_readers(installation, monkeypatch, unowned_receipt):
    from daecore.daemon.update.ownership import update_lock_path
    from daecore.held_lock import acquire_held_lock
    from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES

    item = installation
    transaction._execute(item.payload, item.directory)
    completed = [item.directory]
    orders = [json.loads((item.directory / 'result.json').read_bytes())['completed_order']]
    request = SimpleNamespace(**{name: item.payload[name] for name in (
        'candidate_version', 'predecessor_exe', 'requested_mode', 'requested_source',
        'restart_daemon', 'new_update_state',
    )})
    # Deliberately move the clock backwards. Each completed publication still
    # receives a later order than the verified receipts already on disk.
    monkeypatch.setattr(time, 'time_ns', lambda: 1)
    scandir = os.scandir

    def no_rescan(path):
        if _scans(path, item.directory.parent):
            pytest.fail('ordinary completion must not rescan all old update receipts')
        return scandir(path)

    with monkeypatch.context() as steady:
        steady.setattr(os, 'scandir', no_rescan)
        for index in range(6):
            journal_id = update_journal.prepare_request(request, item.candidate)
            payload, directory = update_journal.read_request(journal_id)
            rollback = index % 2 == 0
            with monkeypatch.context() as attempt:
                if rollback:
                    def refuse(*_args, **_kwargs):
                        raise RuntimeError('migration refused before reopening')

                    attempt.setattr(update_convergence, '_converge_data', refuse)
                transaction._execute(payload, directory)
            result = json.loads((directory / 'result.json').read_bytes())
            assert result['status'] == ('failed-restored' if rollback else 'committed')
            completed.append(directory)
            orders.append(result['completed_order'])
    assert all(before < after for before, after in zip(orders, orders[1:], strict=False))
    if unowned_receipt:
        (completed[0] / 'unowned.txt').write_bytes(b'preserve unknown evidence')
    assert update_artifacts.checkpoint_retention_blockers(item.home) == ()
    protected = {path.name: path.read_bytes() for path in completed[0].iterdir() if path.is_file()}
    kept_bytes = {directory: {path.name: path.read_bytes() for path in directory.iterdir() if path.is_file()}
                  for directory in completed[-5:]}
    for index in range(4100):
        (item.directory.parent / f'unrecognized-{index}').touch()

    def collect():
        with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['artifact-prune'], initiator=Initiator.SCHEDULER):
            return update_artifacts.collect_update_artifacts(item.home)

    with acquire_held_lock(update_lock_path(item.home)):
        assert [result.status for result in collect()] == ['deferred']
        assert all(path.is_dir() for path in completed)
    results = collect()
    assert not any(result.status == 'failed' for result in results)
    assert all(not path.exists() for path in completed[int(unowned_receipt):-5])
    if unowned_receipt:
        assert any(result.path == completed[0] and result.status == 'retained' for result in results)
        assert protected == {path.name: path.read_bytes() for path in completed[0].iterdir() if path.is_file()}
    assert kept_bytes == {directory: {path.name: path.read_bytes() for path in directory.iterdir() if path.is_file()}
                          for directory in completed[-5:]}
    assert len(tuple(item.directory.parent.glob('unrecognized-*'))) == 4100


def test_actual_allocation_contention_cannot_revoke_update_completion(installation, monkeypatch):
    import contextlib
    import time

    from daecore.operation_files.work_area import WorkArea
    from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES

    item = installation
    verify = update_convergence.verify_candidate
    started = []

    with contextlib.ExitStack() as held, monkeypatch.context() as fault:
        def contended(config, journal, **kwargs):
            result = verify(config, journal, **kwargs)
            if kwargs.get('check_data') is False:
                held.enter_context(WorkArea(item.home).folder.allocating())
                started.append(time.monotonic())
            return result

        fault.setattr(update_convergence, 'verify_candidate', contended)
        transaction._execute(item.payload, item.directory)
        elapsed = time.monotonic() - started[0]
    result = json.loads((item.directory / 'result.json').read_bytes())
    assert result['status'] == 'committed'
    assert result['detail'].endswith(
        '; cleanup is pending; automatic maintenance or a later update can retry eligible removals')
    assert elapsed < 1.0, 'housekeeping must not wait on a busy allocation lock'
    assert update_journal.read_state(item.directory)['completion_reported'] is True
    assert (item.directory / 'preimage').exists()
    assert not update_journal.active_path().exists()
    assert not read_maintenance_status().active
    with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['artifact-prune'], initiator=Initiator.SCHEDULER):
        assert not any(outcome.status == 'failed' for outcome in update_artifacts.collect_update_artifacts(item.home))
    assert not (item.directory / 'preimage').exists()


def test_failed_order_bootstrap_still_publishes_a_protected_success(installation, monkeypatch):
    from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES

    item = installation
    scandir = os.scandir

    def unavailable(path):
        if _scans(path, item.directory.parent):
            raise PermissionError('receipt inventory is temporarily unreadable')
        return scandir(path)

    with monkeypatch.context() as fault:
        fault.setattr(os, 'scandir', unavailable)
        transaction._execute(item.payload, item.directory)
    result = json.loads((item.directory / 'result.json').read_bytes())
    assert result['status'] == 'committed'
    assert result['completed_order'] is None
    assert 'receipt is retained' in result['detail']
    assert not update_journal.active_path().exists()
    with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['artifact-prune'], initiator=Initiator.SCHEDULER):
        observations = update_artifacts.collect_update_artifacts(item.home)
    assert any(item.status == 'retained' and 'order' in item.reason for item in observations)
    assert update_artifacts.checkpoint_retention_blockers(item.home) == ()


def test_update_inventory_reports_root_inspection_failure(installation, monkeypatch):
    from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES

    transaction._execute(installation.payload, installation.directory)
    root = installation.directory.parent
    lstat = Path.lstat

    def denied(path, *args, **kwargs):
        if path == root:
            raise PermissionError('update root cannot be inspected')
        return lstat(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'lstat', denied)
    with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['artifact-prune'], initiator=Initiator.SCHEDULER):
        outcomes = update_artifacts.collect_update_artifacts(installation.home)
    assert [item.status for item in outcomes] == ['failed']
    assert 'cannot be inspected' in outcomes[0].reason


def test_receipt_replacement_after_inspection_is_preserved(installation, monkeypatch):
    import contextlib

    from daecore.operation_files.work_area import WorkArea
    from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES

    item = installation
    transaction._execute(item.payload, item.directory)
    preserved = item.directory.with_name('preserved-original')
    # Copy the verified protocol records, binding each newer receipt to its id.
    request = json.loads((item.directory / 'request.json').read_bytes())
    result = json.loads((item.directory / 'result.json').read_bytes())
    for index in range(5):
        other = item.directory.with_name(f'{index:032x}')
        other.mkdir()
        copied = {**request, 'id': other.name}
        update_protocol.write_record(other / 'request.json', copied)
        update_protocol.write_record(other / 'state.json', update_journal.read_state(item.directory))
        update_protocol.write_record(other / 'result.json', {
            **result, 'id': other.name, 'request_sha256': update_protocol.digest(copied),
            'completed_order': result['completed_order'] + index + 1,
        })
    allocate = WorkArea.allocate

    @contextlib.contextmanager
    def replaced(area, kind, **kwargs):
        assert kind == 'update-result'
        item.directory.rename(preserved)
        item.directory.mkdir()
        (item.directory / 'unowned.txt').write_bytes(b'preserve replacement')
        with allocate(area, kind, **kwargs) as work:
            yield work

    monkeypatch.setattr(WorkArea, 'allocate', replaced)
    with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['artifact-prune'], initiator=Initiator.SCHEDULER):
        outcomes = update_artifacts.collect_update_artifacts(item.home)
    assert any(outcome.status == 'failed' and outcome.path == item.directory for outcome in outcomes)
    assert (item.directory / 'unowned.txt').read_bytes() == b'preserve replacement'
    assert (preserved / 'result.json').is_file()


@pytest.mark.parametrize('rollback', [False, True], ids=['forward', 'restored'])
@pytest.mark.parametrize('diagnostic', [False, True], ids=['receipt', 'extra-diagnostic'])
def test_preimage_cleanup_failure_keeps_a_verified_outcome_and_retries(installation, monkeypatch, rollback, diagnostic):
    import os
    import subprocess
    import sys

    from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES

    item = installation
    rename = Path.rename
    if rollback:
        converge = update_convergence.converge

        def fail_after_changes(*args, **kwargs):
            converge(*args, **kwargs)
            raise RuntimeError('candidate validation failed')

        monkeypatch.setattr(update_convergence, 'converge', fail_after_changes)

    def busy(path, target):
        if path == item.directory / 'preimage':
            raise PermissionError('predecessor copy is still open')
        return rename(path, target)

    with monkeypatch.context() as fault:
        fault.setattr(Path, 'rename', busy)
        transaction._execute(item.payload, item.directory)
    result = json.loads((item.directory / 'result.json').read_bytes())
    assert result['status'] == ('failed-restored' if rollback else 'committed')
    assert 'cleanup is pending' in result['detail']
    assert (item.directory / 'preimage').exists()
    assert not update_journal.active_path().exists()
    assert not read_maintenance_status().active
    if diagnostic:
        (item.directory / 'diagnostic.txt').write_text('kept for inspection')
    update_protocol.write_record(item.directory / 'child-exit.json', {
        'id': item.payload['id'], 'request_sha256': update_protocol.digest(item.payload),
        'returncode': 1 if rollback else 0,
    })
    child = subprocess.Popen([sys.executable, '-c', '''
import os, sys
from pathlib import Path
from daecore.held_lock import acquire_held_lock
with acquire_held_lock(Path(sys.argv[1]) / 'runtime-update.lock'):
    assert (Path(sys.argv[2]) / 'result.json').read_bytes()
    print('reading', flush=True)
    sys.stdin.readline()
    os._exit(79)
''', str(item.home), str(item.directory)], env=os.environ.copy(),
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert child.stdout.readline().strip() == 'reading'
        with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['artifact-prune'], initiator=Initiator.SCHEDULER):
            assert [outcome.status for outcome in update_artifacts.collect_update_artifacts(item.home)] == ['deferred']
        assert (item.directory / 'preimage').exists()
        child.communicate('finished\n', timeout=10)
        assert child.returncode == 79
    finally:
        if child.poll() is None:
            child.kill()
            child.communicate(timeout=10)
    with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['artifact-prune'], initiator=Initiator.SCHEDULER):
        results = update_artifacts.collect_update_artifacts(item.home)
    assert not any(result.status == 'failed' for result in results)
    assert not (item.directory / 'preimage').exists()
    assert json.loads((item.directory / 'result.json').read_bytes()) == result
    assert runtime.current_target() == (item.old if rollback else item.candidate)
    if diagnostic:
        assert (item.directory / 'diagnostic.txt').read_text() == 'kept for inspection'


@pytest.mark.parametrize('fault', ['none', 'nonzero', 'request', 'boolean', 'extra-field', 'null'])
def test_cleanup_respects_the_bound_update_child_exit(installation, fault):
    from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES

    item = installation
    transaction._execute(item.payload, item.directory)
    result = json.loads((item.directory / 'result.json').read_bytes())
    exit_record = {'id': item.payload['id'], 'request_sha256': result['request_sha256'], 'returncode': 0}
    if fault == 'nonzero':
        exit_record['returncode'] = 1
    elif fault == 'request':
        exit_record['request_sha256'] = '0' * 64
    elif fault == 'boolean':
        exit_record['returncode'] = False
    elif fault == 'extra-field':
        exit_record['unexpected'] = True
    elif fault == 'null':
        exit_record = None
    (item.directory / 'child-exit.json').write_text(json.dumps(exit_record))
    before = {path.name: path.read_bytes() for path in item.directory.iterdir() if path.is_file()}
    with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['artifact-prune'], initiator=Initiator.SCHEDULER):
        outcomes = update_artifacts.collect_update_artifacts(item.home)
    if fault == 'none':
        assert not any(outcome.status in {'failed', 'retained'} for outcome in outcomes), outcomes
    else:
        [outcome] = [item for item in outcomes if item.path == installation.directory]
        assert outcome.status == ('retained' if fault == 'nonzero' else 'failed')
    assert before == {path.name: path.read_bytes() for path in item.directory.iterdir() if path.is_file()}


@pytest.mark.parametrize('same_runtime', [False, True])
def test_provider_preparation_is_announced_before_any_install(installation, monkeypatch, capsys, same_runtime):
    class ReachedInstaller(BaseException):
        pass

    output = []

    def install(*args, **kwargs):
        assert kwargs['allow_install'] is not same_runtime
        output.append(capsys.readouterr().out)
        raise ReachedInstaller

    monkeypatch.setattr('daecore.inference.accelerator.ensure_runtime_provider', install)
    request = dict(installation.payload)
    if same_runtime:
        request['candidate'] = request['old_runtime']
    with pytest.raises(ReachedInstaller):
        transaction._execute(request, installation.directory)
    assert 'Checking the installation — the device for searches' in output[0]
    assert not read_maintenance_status().active


def test_save_between_preparation_and_fence_cannot_commit_a_different_index(installation, monkeypatch):
    import tomlkit

    from daecore.daemon import fence as fence_module

    item = installation
    active = item.home / 'daecore.toml'
    enter = fence_module.enter_offline_maintenance
    authored = []

    def save_before_fence(config, **kwargs):
        document = tomlkit.parse(active.read_text(encoding='utf-8'))
        document['index'] = {'path': str(item.home / 'operator-index.db')}
        authored.append(tomlkit.dumps(document).encode())
        active.write_bytes(authored[-1])
        return enter(config, **kwargs)

    monkeypatch.setattr(fence_module, 'enter_offline_maintenance', save_before_fence)
    transaction._execute(item.payload, item.directory)
    result = json.loads((item.directory / 'result.json').read_text())
    assert result['status'] == 'failed-restored'
    assert 'configuration changed during update preparation' in result['detail']
    assert runtime.current_target() == item.old
    assert not update_journal.read_state(item.directory).get('preimage_sha256')
    assert active.read_bytes() == authored[0]
    assert not read_maintenance_status().active
    assert not update_journal.active_path().exists()


def test_a_refused_pause_names_daecore_once_and_leaves_no_pending_update(installation, monkeypatch):
    from daecore.daemon import fence as fence_module

    def refuse(config, **kwargs):
        raise RuntimeError('Daecore did not confirm the pause and is accepting work again')

    monkeypatch.setattr(fence_module, 'enter_offline_maintenance', refuse)
    transaction._execute(installation.payload, installation.directory)
    result = json.loads((installation.directory / 'result.json').read_text())
    assert result['status'] == 'failed'
    assert result['detail'] == (
        'Daecore could not be paused safely: it did not confirm the pause and is accepting work again'
    )
    assert result['repair'] == 'daecore disable, then daecore update'
    assert runtime.current_target() == installation.old
    assert not read_maintenance_status().active
    assert not update_journal.active_path().exists()


def test_a_refused_folder_stops_the_update_with_its_path_and_fix(installation, monkeypatch, capsys):
    from daecore.paths import models_home
    from daecore.private_files import ControlCustodyError

    managed = models_home() / 'managed'

    def refuse(*_args, **_kwargs):
        raise ControlCustodyError('control path has untrusted write access', managed, 'write')

    monkeypatch.setattr(update_convergence, 'converge', refuse)
    transaction._execute(installation.payload, installation.directory)
    lines = [line.strip() for line in capsys.readouterr().out.splitlines()]
    assert any(line.endswith("Another account can change files in Daecore's model folder") for line in lines)
    assert str(managed) in lines
    assert "fix: remove other accounts' write access to that folder, then run daecore update" in lines
    assert json.loads((installation.directory / 'result.json').read_text())['status'] == 'failed-restored'


def test_a_worker_failure_keeps_its_traceback_in_the_crash_log(installation, monkeypatch):
    def fail(*_args, **_kwargs):
        raise RuntimeError('convergence broke')

    monkeypatch.setattr(update_convergence, 'converge', fail)
    transaction._execute(installation.payload, installation.directory)
    log = (installation.home / 'cli-crash.log').read_text(encoding='utf-8')
    assert 'RuntimeError: convergence broke | command: update' in log
    assert 'Traceback' in log


def test_update_keeps_current_configuration_and_a_lagging_recovery_copy(installation):
    item = installation
    active = item.home / 'daecore.toml'
    recovery = item.home / 'daecore.toml.last-valid'
    previous = active.read_bytes()
    authored = previous + b'\n# A valid operator save\n'
    recovery.write_bytes(previous)
    active.write_bytes(authored)
    transaction._execute(item.payload, item.directory)
    result = json.loads((item.directory / 'result.json').read_text())
    assert result['status'] == 'committed'
    assert active.read_bytes() == authored
    assert recovery.read_bytes() == previous


def test_an_update_behind_a_finished_uninstall_commits_and_leaves_daecore_stopped(installation):
    """After a keep-memory uninstall, `daecore update` is the way to a release that can lift the block, so the
    update commits; Daecore starts again only from full setup."""
    from daecore.daemon import runtime_change
    from daecore.daemon.uninstall_barrier import uninstall_blocks_startup
    from tests.setup.test_install_liveness import finished_uninstall

    finished_uninstall()

    transaction._execute(installation.payload, installation.directory)

    result = json.loads((installation.directory / 'result.json').read_text())
    assert result['status'] == 'committed'
    assert runtime_change.reconcile_assurance_intents() is None
    assert uninstall_blocks_startup()


def test_update_refuses_an_invalid_settings_file_before_maintenance(installation):
    # Commands may run on the last accepted copy; update certifies the file itself.
    item = installation
    active = item.home / 'daecore.toml'
    (item.home / 'daecore.toml.last-valid').write_bytes(active.read_bytes())
    active.write_bytes(b'schema_version = 2\nthis is [not toml')
    transaction._execute(item.payload, item.directory)
    result = json.loads((item.directory / 'result.json').read_text())
    assert result['status'] == 'failed'
    assert 'update preparation failed before maintenance' in result['detail']
    assert 'invalid TOML' in result['detail']
    assert runtime.current_target() == item.old
    assert not read_maintenance_status().active


def test_a_normal_update_plans_its_data_once_and_reads_the_plan_back_once(installation, monkeypatch):
    from daecore import reconcile

    item = installation
    paused = []
    real = reconcile.plan_current
    monkeypatch.setattr(reconcile, 'plan_current',
                        lambda config: paused.append(read_maintenance_status().active) or real(config))
    transaction._execute(item.payload, item.directory)
    assert json.loads((item.directory / 'result.json').read_text())['status'] == 'committed'
    # While Daecore still serves, one plan shows whether a rebuild it owes could run. During the pause there is
    # one plan before convergence and one read-back after it. Activation changes no stored data, so candidate
    # verification reuses the read-back.
    assert paused == [False, True, True]


def test_candidate_verification_rejects_a_later_configuration_save(installation, monkeypatch):
    item = installation
    active = item.home / 'daecore.toml'
    verify = update_convergence.verify_candidate
    checked = []

    def inspect(config, journal, *, check_data=True, **kwargs):
        if check_data:
            original = active.read_bytes()
            authored = original + b'\n# Changed after candidate preparation\n'
            active.write_bytes(authored)
            try:
                with pytest.raises(RuntimeError, match='configuration changed during update'):
                    verify(config, journal, **kwargs)
                assert active.read_bytes() == authored
                checked.append(True)
            finally:
                active.write_bytes(original)
        return verify(config, journal, check_data=check_data, **kwargs)

    monkeypatch.setattr(update_convergence, 'verify_candidate', inspect)
    transaction._execute(item.payload, item.directory)
    assert checked == [True]


def test_current_package_data_convergence_probes_before_handoff(installation, monkeypatch):
    from daecore.cli.commands.update import stored_data as update_reconcile
    from daecore.daemon.runtime_switch import ActivationOutcome, candidate_exe

    item = installation
    order, requests = [], []
    monkeypatch.setattr(update_dispatch, 'verify_protocol', lambda candidate: order.append('protocol'))

    def prepare(request, candidate):
        order.append('request')
        requests.append(request)
        assert candidate == item.old
        return 'a' * 32

    def dispatch(**kwargs):
        order.append('dispatch')
        assert kwargs['journal_id'] == 'a' * 32
        return ActivationOutcome('committed', 'verified')

    monkeypatch.setattr(update_journal, 'prepare_request', prepare)
    monkeypatch.setattr(update_dispatch, 'dispatch', dispatch)
    result = update_reconcile.converge_data_migrations(
        candidate_exe(item.old),
        [update_reconcile.ReconcileAction('schema', ('refresh', '--all'))],
        expected_version='0.2.0', update_lock=object(),
    )
    assert result.status == 'committed'
    assert order == ['protocol', 'request', 'dispatch']
    assert requests[0].restart_daemon is True


def test_clean_failure_restores_predecessor_and_never_reports_success(installation, monkeypatch):
    item = installation

    def fail(*args):
        raise RuntimeError("injected projection failure")

    monkeypatch.setattr(update_convergence, "_converge_data", fail)
    transaction._execute(item.payload, item.directory)
    state = update_journal.read_state(item.directory)
    assert state["rolled_back"] and state["decided"]
    assert runtime.current_target() == item.old
    from daecore.daemon.runtime_change import profile_payload_matches

    assert profile_payload_matches(profile.load_state_strict().payload(), item.record.payload())
    assert update_state.read_update_state() == item.receipt
    assert not read_maintenance_status().active
    result = json.loads((item.directory / "result.json").read_text())
    assert result["status"] == "failed-restored"
    assert "injected projection failure" in result["detail"]
    assert update_artifacts.checkpoint_retention_blockers(item.home) == ()


def _golden(name: str) -> dict:
    return json.loads((Path(__file__).parents[1] / 'fixtures' / 'update_contract' / name).read_text(encoding='utf-8'))


def test_a_journal_the_first_release_wrote_still_finishes(installation):
    """An update can stop partway, and any newer release may be the one that finishes it."""
    item = installation
    request = _golden('journal-request.json')
    assert set(request) == update_protocol.REQUEST_KEYS
    filled = {key: item.payload[key] for key in request if isinstance(request[key], str) and request[key].startswith('<')}
    request.update(filled, new_update_state={**request['new_update_state'],
                                             'runtime_target': str(item.candidate)})
    update_protocol.write_record(item.directory / 'request.json', request)
    state = _golden('journal-state.json')
    update_protocol.write_record(item.directory / 'state.json', state)
    pending = _golden('runtime-update.json')
    pending.update(id=item.payload['id'], request_sha256=update_protocol.digest(request))
    update_protocol.write_record(update_journal.active_path(), pending)

    read, directory = update_journal.read_request(item.payload['id'])
    assert update_journal.read_state(directory) == state
    transaction._execute(read, directory)
    assert json.loads((directory / 'result.json').read_text())['status'] == 'committed'
    assert runtime.current_target() == item.candidate


def test_a_format_change_is_undone_and_the_old_version_reads_its_data(installation, monkeypatch):
    """A later release's conversion step, in the place such steps run, then a failure after it."""
    from tests._helpers.memory_state import read_installed_memory, seed_installed_memory

    item = installation
    record_id = seed_installed_memory('Record before the format change chose Postgres for the ledger.')
    before = read_installed_memory(record_id).to_dict()
    store = next((item.home / 'projects').rglob('store.enc'))
    marker = store.with_name('later-format.txt')
    converted = []
    owed = [SimpleNamespace(command=('refresh', '--all'))]

    def convert(_config, *, before_publish):
        owed.clear()
        store.write_bytes(b'a format only the new version can read')
        marker.write_text('converted', encoding='utf-8')
        converted.append(True)

    # The data plan owes one rebuild, and the rebuild is where the conversion happens.
    monkeypatch.setattr(reconcile, 'plan_current', lambda _config: list(owed))
    monkeypatch.setattr(rebuild, 'rebuild_in_maintenance', convert)
    transaction._execute(item.payload, item.directory)

    assert converted
    result = json.loads((item.directory / 'result.json').read_text())
    assert result['status'] == 'failed-restored'
    assert runtime.current_target() == item.old
    assert not marker.exists()
    assert not read_maintenance_status().active
    assert read_installed_memory(record_id).to_dict() == before


def test_a_failed_real_search_restores_the_old_version_and_its_data(installation, monkeypatch):
    from daecore.daemon.update import proof as update_proof

    item = installation

    def fail(*_args):
        raise update_proof.ProofFailed('the new version refused a recall')

    monkeypatch.setattr(update_proof, 'prove', fail)
    transaction._execute(item.payload, item.directory)
    state = update_journal.read_state(item.directory)
    assert state["rolled_back"] and state["decided"]
    assert runtime.current_target() == item.old
    assert update_state.read_update_state() == item.receipt
    assert not read_maintenance_status().active
    result = json.loads((item.directory / "result.json").read_text())
    assert result["status"] == "failed-restored"
    assert "the new version refused a recall" in result["detail"]


def test_the_search_runs_before_the_runtime_switches(installation, monkeypatch):
    from daecore.daemon.update import proof as update_proof

    item = installation
    selected = []
    monkeypatch.setattr(update_proof, 'prove', lambda *_args: selected.append(runtime.current_target()))
    transaction._execute(item.payload, item.directory)
    assert selected == [item.old]
    assert runtime.current_target() == item.candidate


def test_the_result_says_when_no_real_search_ran(installation):
    item = installation
    transaction._execute(item.payload, item.directory)
    assert update_journal.read_state(item.directory)["proof"] == {
        "searched": False, "reason": "nothing is indexed yet",
    }
    result = json.loads((item.directory / "result.json").read_text())
    assert result["status"] == "committed"
    assert "no real search (nothing is indexed yet)" in result["detail"]


def test_the_result_says_when_a_real_search_ran(installation, monkeypatch):
    from daecore.daemon.update import proof as update_proof

    item = installation
    monkeypatch.setattr(update_proof, 'prove', lambda _config, journal, _reads: journal.record(proof={"searched": True}))
    transaction._execute(item.payload, item.directory)
    result = json.loads((item.directory / "result.json").read_text())
    assert "verified with a real search" in result["detail"]


@pytest.mark.parametrize(('changed', 'search'), [(False, 'passes'), (True, 'passes'), (False, 'fails'), (True, 'fails')])
def test_a_pause_reads_the_store_in_full_once_unless_its_data_changed(installation, monkeypatch, changed, search):
    """The read at the start of the pause serves every later check of the same bytes. An update that is undone reads
    its restored data itself."""
    from daecore import sqlite_identity
    from daecore.daemon.fence import OfflineMaintenanceFence
    from daecore.daemon.maintenance.identity import capture_held_identity
    from daecore.daemon.update import proof as update_proof
    from tests._helpers.memory_state import seed_installed_memory

    seed_installed_memory('The ledger uses Postgres.')
    item, scans, seen, digests = installation, [], {}, sqlite_identity.semantic_database_digests
    verify, store = OfflineMaintenanceFence.begin_verification, item.home / 'projects' / 'default' / 'store.enc'

    def counted(conn, views):
        if len(views) == 3:  # A store read asks for three digests at once.
            scans.append(1)
        return digests(conn, views)

    def converge(*_arguments):
        if changed:
            seed_installed_memory('The queue uses Redis.')
        scans.clear()
        return {}

    def prove(config, _journal, held_reads):
        capture_held_identity(config, held=held_reads)
        seen['before the search'] = len(scans)
        if search == 'fails':
            raise update_proof.ProofFailed('the new version refused a recall')

    def reopening(fence, **options):
        scans.clear()
        manifest = verify(fence, **options)
        seen['reopening'] = len(scans)
        return manifest

    monkeypatch.setattr(OfflineMaintenanceFence, 'begin_verification', reopening)
    monkeypatch.setattr(sqlite_identity, 'semantic_database_digests', counted)
    monkeypatch.setattr(update_convergence, '_converge_data', converge)
    monkeypatch.setattr(update_proof, 'prove', prove)
    before = store.read_bytes()
    transaction._execute(item.payload, item.directory)

    assert runtime.current_target() == (item.candidate if search == 'passes' else item.old)
    assert not read_maintenance_status().active
    assert seen == {'before the search': int(changed), 'reopening': 0 if search == 'passes' else 1}
    assert search == 'passes' or store.read_bytes() == before


def test_candidate_mutation_refuses_before_entering_maintenance(installation, monkeypatch):
    monkeypatch.setattr("daecore.daemon.identity.installed_payload_sha256", lambda _: "c" * 64)
    with pytest.raises(RuntimeError, match="candidate bytes changed"):
        update_journal.read_request(installation.payload["id"])
    assert runtime.current_target() == installation.old
    assert not read_maintenance_status().active


@pytest.mark.parametrize("invalid", ["candidate", "requested_mode", "new_update_state"])
def test_invalid_request_never_publishes_a_blocking_handoff(installation, invalid):
    item = installation
    update_journal.active_path().unlink()
    request = SimpleNamespace(**item.payload)
    candidate = item.candidate
    if invalid == "candidate":
        candidate = item.home / "pipx" / "venvs" / "daecore"
    elif invalid == "new_update_state":
        request.new_update_state = {**request.new_update_state, "runtime_target": str(item.old)}
    else:
        setattr(request, invalid, "invalid")
    existing = set(item.directory.parent.iterdir())
    with pytest.raises((RuntimeError, ValueError)):
        update_journal.prepare_request(request, candidate)
    assert not update_journal.active_path().exists()
    assert set(item.directory.parent.iterdir()) == existing
    update_journal.prepare_request(SimpleNamespace(**item.payload), item.candidate)


@pytest.mark.parametrize("failure", ["checkpoint", "snapshot", "seal"])
def test_failed_preparation_reopens_unchanged_predecessor(installation, monkeypatch, failure):
    from daecore.backup import core
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine

    item = installation
    def fail(*a, **kw):
        raise OSError("snapshot storage unavailable")

    if failure == "checkpoint":
        monkeypatch.setattr(CanonicalCheckpointEngine, "ensure_pre_mutation", fail)
    elif failure == "snapshot":
        def partial_snapshot(config, staging, **kw):
            staging.mkdir()
            (staging / 'partial').write_bytes(b'incomplete snapshot')
            fail()
        monkeypatch.setattr(core, "snapshot_restore_targets", partial_snapshot)
    else:
        write = update_protocol.write_record
        def fail_seal(path, value):
            if path.name == "state.json" and value.get("preimage_sha256"):
                fail()
            write(path, value)
        monkeypatch.setattr(update_protocol, "write_record", fail_seal)

    transaction._execute(item.payload, item.directory)
    state = update_journal.read_state(item.directory)
    assert state["rolled_back"] and state["decided"]
    assert not state.get("preimage_sha256")
    assert runtime.current_target() == item.old
    assert update_state.read_update_state() == item.receipt
    assert not read_maintenance_status().active
    assert not update_journal.active_path().exists()
    assert not (item.directory / ".preimage-stage").exists()
    assert not (item.directory / "preimage").exists()
    result = json.loads((item.directory / "result.json").read_text())
    assert result["status"] == "failed-restored"
    assert "snapshot storage unavailable" in result["detail"]


def test_an_update_checkpoint_is_given_the_read_its_fence_took(installation, monkeypatch):
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
    from daecore.daemon import fence as fence_module
    from daecore.memory.canonical.store_schema import StoreRead

    held = StoreRead(installation.home / 'projects' / 'default' / 'store.enc', {})
    capture = fence_module.capture_held_identity
    monkeypatch.setattr(fence_module, 'capture_held_identity', lambda config, **reads: (capture(config, **reads)[0], held))
    ensure = CanonicalCheckpointEngine.ensure_pre_mutation
    given = []

    def observe(self, *, held_store=None):
        given.append(held_store)
        return ensure(self)

    monkeypatch.setattr(CanonicalCheckpointEngine, 'ensure_pre_mutation', observe)
    transaction._execute(installation.payload, installation.directory)
    assert given == [held]


def test_preparation_failure_cannot_reopen_changed_canonical_state(installation, monkeypatch):
    from dataclasses import replace

    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
    from daecore.daemon.maintenance.identity import capture_installation_identity

    capture = capture_installation_identity
    def corrupt(*a, **kw):
        monkeypatch.setattr(
            "daecore.daemon.maintenance.verification.capture_installation_identity",
            lambda config, **_: replace(capture(config), store_semantic_sha256="f" * 64),
        )
        raise OSError("preparation failed")

    monkeypatch.setattr(CanonicalCheckpointEngine, "ensure_pre_mutation", corrupt)
    with pytest.raises(RuntimeError, match="identity mismatch"):
        transaction._execute(installation.payload, installation.directory)
    assert read_maintenance_status().active
    assert update_journal.active_path().exists()


@pytest.mark.parametrize('failure', ['config', 'provider'])
def test_failure_before_maintenance_allows_a_fresh_update(installation, monkeypatch, failure):
    item = installation
    target = (
        'daecore.config.resolve_daemon_authority' if failure == 'config'
        else 'daecore.inference.accelerator.ensure_runtime_provider'
    )
    def fail(*a, **kw):
        raise RuntimeError('preflight unavailable')
    with monkeypatch.context() as patch:
        patch.setattr(target, fail)
        transaction._execute(item.payload, item.directory)
    assert not update_journal.active_path().exists()
    assert not read_maintenance_status().active
    assert runtime.current_target() == item.old
    assert json.loads((item.directory / 'result.json').read_text())['status'] == 'failed'
    assert update_artifacts.checkpoint_retention_blockers(item.home) == ()
    # Only the exact no-maintenance state may release a failed receipt.
    state = update_journal.read_state(item.directory)
    update_protocol.write_record(item.directory / 'state.json', {**state, 'checkpoint': {'path': 'partial'}})
    assert update_artifacts.checkpoint_retention_blockers(item.home)
    update_protocol.write_record(item.directory / 'state.json', state)
    update_journal.prepare_request(SimpleNamespace(**item.payload), item.candidate)
    assert update_artifacts.checkpoint_retention_blockers(item.home)


def _die_while_entering(item):
    """Leave what a coordinator leaves when it stops a running service, then dies before its pause is sealed."""
    from daecore.daemon.maintenance.intent import begin_maintenance_intent
    from daecore.daemon.maintenance.manifest import begin_maintenance_manifest
    from daecore.operations.registry import policy_binding_for
    from tests.daemon._recovery_support import maintenance_lease

    lease = maintenance_lease(update_protocol.OPERATION)
    intent = begin_maintenance_intent(lease=lease)
    begin_maintenance_manifest(
        lease=lease, intent=intent,
        operation_journal_kind=update_protocol.JOURNAL_KIND, operation_journal_id=item.payload['id'],
        daemon_was_running=True, operation_binding=policy_binding_for(update_protocol.OPERATION),
    )
    lease.release()


def _count_service_starts(monkeypatch):
    from daecore.daemon import fence as fence_module

    started = []
    monkeypatch.setattr(fence_module, 'restart_daemon', lambda: started.append(True) or True)
    return started


def _never_paused_again(monkeypatch):
    from daecore.daemon import fence as fence_module

    def pause(*_a, **_k):
        pytest.fail('recovery started the whole update again')

    monkeypatch.setattr(fence_module, 'enter_offline_maintenance', pause)


def _closed_unchanged(item, *, cause: str) -> None:
    """The update ends as one that never began: old version kept, nothing pending, and the next step named."""
    result = json.loads((item.directory / 'result.json').read_text())
    assert result['status'] == 'failed' and result['daemon_restarted'] is False
    assert result['detail'] == f'the interrupted update was undone before it changed anything: {cause}'
    assert result['repair'] == 'daecore update'
    assert update_journal.read_state(item.directory) == {'schema': update_protocol.PROTOCOL_VERSION, 'decision': 'forward'}
    assert runtime.current_target() == item.old
    assert not read_maintenance_status().active
    assert not update_journal.active_path().exists()
    assert update_artifacts.checkpoint_retention_blockers(item.home) == ()


@pytest.mark.parametrize('restart_service', [True, False])
def test_an_update_whose_entry_died_is_closed_and_its_service_restored(installation, monkeypatch, restart_service):
    """Recovery only undoes: running the whole update again takes minutes that a starting service cannot wait."""
    item = installation
    _die_while_entering(item)
    started = _count_service_starts(monkeypatch)
    _never_paused_again(monkeypatch)

    transaction._execute(item.payload, item.directory, restart_service=restart_service)

    # A caller that is itself the service starting up gets no second start.
    assert started == ([True] if restart_service else [])
    _closed_unchanged(item, cause='the update stopped before it changed anything')


def test_a_pause_left_for_recovery_keeps_its_cause_for_the_closed_update(installation, monkeypatch):
    """The cause outlives the failed run: recovery shows it instead of a generic interruption."""
    from daecore.daemon import fence as fence_module
    from daecore.daemon.fence import MaintenanceFenceError

    item = installation

    def unconfirmed_pause(*_a, **_k):
        _die_while_entering(item)
        raise MaintenanceFenceError('Daecore may still be pausing, and the pause could not be cancelled')

    with monkeypatch.context() as patch:
        patch.setattr(fence_module, 'enter_offline_maintenance', unconfirmed_pause)
        with pytest.raises(MaintenanceFenceError):
            transaction._execute(item.payload, item.directory)
    assert read_maintenance_status().active
    _count_service_starts(monkeypatch)
    _never_paused_again(monkeypatch)

    transaction._execute(item.payload, item.directory)

    _closed_unchanged(item, cause='Daecore may still be pausing, and the pause could not be cancelled')


def test_status_shows_a_closed_update_until_a_later_one_commits(installation, monkeypatch):
    """Status reads the update's own result, so the cause and fix stay visible after the run that hit them."""
    item = installation
    _die_while_entering(item)
    _count_service_starts(monkeypatch)
    with monkeypatch.context() as patch:
        _never_paused_again(patch)
        transaction._execute(item.payload, item.directory)

    assert update_artifacts.last_update_problem(item.home) == {
        'status': 'failed', 'repair': 'daecore update',
        'detail': 'the interrupted update was undone before it changed anything: '
                  'the update stopped before it changed anything',
    }
    payload, directory = update_journal.read_request(update_journal.prepare_request(
        SimpleNamespace(**{name: item.payload[name] for name in (
            'candidate_version', 'requested_mode', 'requested_source', 'restart_daemon', 'new_update_state')},
            predecessor_exe=str(item.candidate / 'Scripts' / 'daecore.exe')),
        item.candidate))
    transaction._execute(payload, directory)
    assert json.loads((directory / 'result.json').read_text())['status'] == 'committed'
    assert update_artifacts.last_update_problem(item.home) is None
    # A move preserves the old request's home. Only the sealed move can explain that difference.
    import shutil

    from daecore.daemon.relocation.state import publish_final_receipt
    from daecore.status.snapshot import build_status_snapshot

    moved = item.home.with_name('moved-home')
    shutil.copytree(item.directory.parent, moved / 'recovery' / 'updates')
    with monkeypatch.context() as patch:
        patch.setenv('DAECORE_HOME', str(moved))
        assert build_status_snapshot(requested_root=moved).last_update['status'] == 'unknown'
        publish_final_receipt(moved, source=item.home, target=moved, journal_id='a' * 32, payload_sha256='b' * 64)
        assert build_status_snapshot(requested_root=moved).last_update is None
    assert update_artifacts.verified_model_fingerprint(moved) is None
    prior = item.directory / 'result.json'
    intact = prior.read_bytes()
    prior.write_bytes(json.dumps({**json.loads(intact), 'completed_order': None}).encode())
    assert update_artifacts.last_update_problem(item.home)['status'] == 'unknown'
    prior.write_bytes(intact)
    # The last complete failure must not reappear as current if the newer receipt disappears.
    directory.rename(directory.with_name('moved'))
    assert update_artifacts.last_update_problem(item.home)['status'] == 'unknown'


@pytest.mark.parametrize(('command', 'exit_codes', 'shown'), [
    ('daecore.cli.setup.accelerator', (0,), False),
    ('daecore.cli.install', (0,), False),
    ('daecore.cli.update', (0,), False),
    ('daecore.cli.install', (0, 4), False),
    ('daecore.cli.setup.accelerator', (4,), True),
    ('daecore.cli.sync.manual', (0,), True),
])
def test_a_later_success_that_checked_the_runtime_settles_an_update_that_did_not_commit(
        installation, monkeypatch, command, exit_codes, shown):
    """A setup that found nothing to change writes no update, yet proved the runtime that serves, and a
    later failure of it does not undo that; an unrelated command, or one that did not succeed, leaves the
    older failure and its fix in status."""
    from daecore.daemon.relocation.state import copy_relocation_payload, publish_final_receipt
    from daecore.observability.event_log import append_daemon_event
    from daecore.observability.operation_status import read_operation_status, runtime_settled_at
    from daecore.private_files import create_private_directory
    from daecore.status.snapshot import build_status_snapshot

    item = installation
    _die_while_entering(item)
    _count_service_starts(monkeypatch)
    with monkeypatch.context() as patch:
        _never_paused_again(patch)
        transaction._execute(item.payload, item.directory)
    # The failure finished a minute before the later command.
    failed_at = time.time() - 60
    os.utime(item.directory / 'result.json', (failed_at, failed_at))
    for index, exit_code in enumerate(exit_codes):
        assert append_daemon_event('operation.completed', 'info', operation_type=command, operation_initiator='cli',
                                   operation_posture='live', operation_correlation_id=f'later-{index}',
                                   duration_ms=10, outcome='completed', exit_code=exit_code)

    problem = update_artifacts.last_update_problem(item.home, settled_at=runtime_settled_at(read_operation_status()))

    assert (problem is not None) is shown
    if shown:
        assert problem['repair'] == 'daecore update'

    # A move neither repairs an outstanding failure nor makes an old one new.
    moved = item.home.with_name('moved-home')
    create_private_directory(moved)
    copy_relocation_payload(item.home, moved)
    publish_final_receipt(moved, source=item.home, target=moved, journal_id='a' * 32, payload_sha256='b' * 64)
    monkeypatch.setenv('DAECORE_HOME', str(moved))
    assert build_status_snapshot(requested_root=moved).last_update == problem


def test_status_reports_a_completed_update_whose_result_is_unreadable(installation, monkeypatch):
    item = installation
    _die_while_entering(item)
    _count_service_starts(monkeypatch)
    with monkeypatch.context() as patch:
        _never_paused_again(patch)
        transaction._execute(item.payload, item.directory)
    assert update_artifacts.last_update_problem(item.home)['status'] == 'failed'
    (item.directory / 'result.json').write_bytes(b'{')
    assert update_artifacts.last_update_problem(item.home)['status'] == 'unknown'
    (item.directory.parent / '.completed-order').write_bytes(b'{')
    assert update_artifacts.last_update_problem(item.home)['status'] == 'unknown'


@pytest.mark.parametrize('damage', ['unreadable result', 'empty folder', 'stray file'])
def test_a_damaged_update_receipt_never_breaks_status(tmp_path, damage):
    """Status reads receipts on every call; one it cannot verify is skipped, never raised."""
    updates = tmp_path / 'recovery' / 'updates'
    receipt = updates / ('a' * 32)
    receipt.mkdir(parents=True)
    if damage == 'unreadable result':
        (receipt / 'request.json').write_bytes(b'{')
        (receipt / 'result.json').write_bytes(b'not json')
    elif damage == 'stray file':
        (updates / 'notes.txt').write_bytes(b'x')
    assert update_artifacts.last_update_problem(tmp_path) is None


def test_an_update_that_died_after_its_entry_was_cleared_is_closed_with_its_cause(installation, monkeypatch):
    item = installation
    # Recovery had cleared the entry; the run died before it could close the update.
    update_journal.Journal.open(item.payload, item.directory).record(
        decision='rollback', failure='Daecore may still be pausing', daemon_was_running=True,
    )
    started = _count_service_starts(monkeypatch)
    _never_paused_again(monkeypatch)

    transaction._execute(item.payload, item.directory)

    assert started == [True]
    _closed_unchanged(item, cause='Daecore may still be pausing')


def test_protocol_probe_executes_installed_bytes_even_from_a_shadow_checkout(tmp_path, monkeypatch):
    import os
    import shutil
    import subprocess
    import venv

    import packaging

    import daecore
    from daecore.daemon.runtime_switch import candidate_exe

    candidate = tmp_path / "candidate"
    venv.EnvBuilder(with_pip=False).create(candidate)
    site = (
        candidate / "Lib" / "site-packages"
        if os.name == "nt"
        else next(candidate.glob("lib/python*/site-packages"))
    )
    shutil.copytree(
        Path(daecore.__file__).parent,
        site / "daecore",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    shutil.copytree(
        Path(packaging.__file__).parent,
        site / "packaging",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    shadow = tmp_path / "shadow"
    (shadow / "daecore").mkdir(parents=True)
    (shadow / "daecore" / "__init__.py").write_text(
        "raise RuntimeError('shadow checkout executed')\n"
    )
    monkeypatch.chdir(shadow)
    exposed = subprocess.run(
        [candidate_exe(candidate, "python"), "-m", "daecore.entry", "update-protocol"],
        capture_output=True,
        text=True,
        timeout=30,
        env=update_dispatch._child_environment({}),
    )
    assert exposed.returncode != 0 and "shadow checkout executed" in exposed.stderr
    update_dispatch.verify_protocol(candidate)


@pytest.mark.parametrize(
    "rollback,restart,disabled",
    [(False, False, False), (False, True, True), (False, True, False), (True, False, False)],
)
@pytest.mark.parametrize('restart_service', [False, True])
def test_daemon_completion_honors_intent_without_reversing_decided_data(
    installation,
    monkeypatch,
    rollback,
    restart,
    disabled,
    restart_service,
):
    from daecore.daemon import runtime_switch

    item = installation
    item.payload["restart_daemon"] = restart
    capture = update_preimage.capture

    def previous_daemon(config, journal, fence, *, next_phase):
        capture(config, journal, fence, next_phase=next_phase)
        # Isolate the external service boundary while keeping the real
        # checkpoint, mutation, decision and reopen sequence.
        journal.record(daemon_was_running=True)

    monkeypatch.setattr(update_preimage, "capture", previous_daemon)
    monkeypatch.setattr(
        "daecore.daemon.spawn_guard.user_disabled_spawn_refusal",
        lambda: "disabled" if disabled else None,
    )
    if rollback:
        monkeypatch.setattr(
            update_convergence, "_converge_data",
            lambda *args: (_ for _ in ()).throw(RuntimeError("migration refused")),
        )
    starts = []

    def cannot_start(exe):
        assert not read_maintenance_status().active
        assert update_journal.read_state(item.directory)["decided"]
        starts.append(exe)
        return False

    monkeypatch.setattr(runtime_switch, "restart_runtime_daemon", cannot_start)
    transaction._execute(item.payload, item.directory, restart_service=restart_service)
    expected_target = item.old if rollback else item.candidate
    assert runtime.current_target() == expected_target
    should_start = restart_service and (restart or rollback) and not disabled
    assert starts == ([runtime_switch.candidate_exe(expected_target)] if should_start else [])
    result = json.loads((item.directory / "result.json").read_text())
    expected_status = (
        ("restoration-failed" if rollback else "committed-incomplete")
        if should_start
        else ("failed-restored" if rollback else "committed")
    )
    assert result["status"] == expected_status
    assert update_journal.active_path().exists() == should_start
    # An update that has not ended keeps its kit, so a retry can finish it offline.
    assert (item.directory / "kit").is_dir() == should_start
    timings = [json.loads(line) for line in (item.home / 'daemon_events.jsonl').read_text().splitlines()]
    restarts = [row for row in timings if row.get('kind') == 'update.phase_duration'
                and row.get('phase') == 'restart']
    assert len(restarts) == int(should_start)
    assert all(row['duration_ms'] >= 0 and row['update_id'] == item.payload['id']
               for row in restarts)


def test_a_refused_kit_cleanup_leaves_the_update_committed(installation, monkeypatch):
    """Doctor can hold writes as an update ends; the kit then waits for housekeeping."""
    from daecore.daemon.update import completion as update_completion
    from daecore.operations.lease import acquire_operation_admission_lease

    release = update_completion.release_recovery_kit

    def while_writes_are_held(journal):
        lease = acquire_operation_admission_lease(exclusive=True)
        assert lease is not None
        with lease:
            release(journal)

    monkeypatch.setattr(update_completion, "release_recovery_kit", while_writes_are_held)
    transaction._execute(installation.payload, installation.directory)
    assert json.loads((installation.directory / "result.json").read_text())["status"] == "committed"
    assert not update_journal.active_path().exists()
    assert (installation.directory / "kit").is_dir()


def test_completed_update_never_replays_a_checkpoint_after_new_writes(installation, monkeypatch):
    item = installation
    transaction._execute(item.payload, item.directory)
    # Repeated completion is permitted after a failed daemon startup. It must
    # preserve all newly accepted content and never execute data migration.
    from tests._helpers.memory_state import read_installed_memory, seed_installed_memory

    accepted_id = seed_installed_memory("Record accepted after reopening chose Postgres for the ledger.")
    before = read_installed_memory(accepted_id).to_dict()
    monkeypatch.setattr(
        update_convergence, "converge", lambda *args, **kwargs: pytest.fail("replayed committed update")
    )
    monkeypatch.setattr(
        update_rollback, "roll_back", lambda *args: pytest.fail("restored historical checkpoint")
    )
    # _execute consumes a validated request; restore only its dispatch marker.
    update_protocol.write_record(
        update_journal.active_path(),
        {"schema": 1, "id": item.payload["id"], "request_sha256": update_protocol.digest(item.payload)},
    )
    transaction._execute(item.payload, item.directory)
    assert read_installed_memory(accepted_id).to_dict() == before
    assert runtime.current_target() == item.candidate


@pytest.mark.parametrize(
    "role,state,expected",
    [
        ("embedder", "failed", "failed-restored"),
        ("embedder", "degraded", "failed-restored"),
        ("reranker", "degraded", "committed"),
        ("reranker", "failed", "failed-restored"),
    ],
)
def test_only_supported_optional_model_degradation_can_commit(
    installation, monkeypatch, role, state, expected
):
    from daecore.inference.model_preparation import PrepareResult, RolePrepareOutcome

    item = installation
    outcomes = tuple(
        RolePrepareOutcome(name, state if name == role else "ready", name + " proof")
        for name in ("embedder", "reranker")
    )
    monkeypatch.setattr(
        "daecore.inference.model_preparation.prepare_models",
        lambda config, **kwargs: PrepareResult(outcomes),
    )
    transaction._execute(item.payload, item.directory)
    assert json.loads((item.directory / "result.json").read_text())["status"] == expected
    assert not read_maintenance_status().active
    assert runtime.current_target() == (item.candidate if expected == "committed" else item.old)


def test_a_two_model_preparation_can_commit(installation, monkeypatch):
    from daecore.inference.model_preparation import PrepareResult, RolePrepareOutcome

    item = installation
    outcomes = tuple(RolePrepareOutcome(name, "ready", name + " proof") for name in ("embedder", "reranker"))
    monkeypatch.setattr(
        "daecore.inference.model_preparation.prepare_models", lambda config, **kwargs: PrepareResult(outcomes)
    )
    transaction._execute(item.payload, item.directory)
    assert json.loads((item.directory / "result.json").read_text())["status"] == "committed"
    assert runtime.current_target() == item.candidate


def test_update_requires_the_probed_reranker_to_have_its_relevance_mapping(installation, monkeypatch):
    from daecore.inference.model_preparation import PrepareResult, RolePrepareOutcome

    item = installation
    outcomes = tuple(RolePrepareOutcome(name, "ready", name + " proof") for name in ("embedder", "reranker"))
    prepared = []
    checked = []

    def prepare(config, **kwargs):
        prepared.append((config, kwargs["require_mapping"]))
        return PrepareResult(outcomes)

    monkeypatch.setattr("daecore.inference.model_preparation.prepare_models", prepare)
    monkeypatch.setattr("daecore.retrieval.searcher.require_relevance_mapping",
                        lambda reranker, embedder_model: checked.append((reranker, embedder_model)))
    transaction._execute(item.payload, item.directory)
    [(config, require_mapping)] = prepared
    require_mapping("probed reranker")
    assert checked == [("probed reranker", config.embedder_model)]


@only_windows_refuses
def test_a_program_that_reads_the_saved_copy_only_delays_the_update(installation, monkeypatch, scanner):
    from daecore.storage.index import snapshots

    item, protect = installation, snapshots.protect_snapshot_move

    def scanned(source, target, *, items):
        scanner.open(source / 'manifest.json')
        return protect(source, target, items=items)

    monkeypatch.setattr(snapshots, 'protect_snapshot_move', scanned)
    transaction._execute(item.payload, item.directory)
    assert json.loads((item.directory / 'result.json').read_text())['status'] == 'committed'
    assert scanner.waited > 0


def test_update_preimage_shortfall_refuses_before_cutover_without_deleting_recovery(installation, monkeypatch):
    from daecore import artifact_cleanup, disk_capacity

    item = installation
    probe = disk_capacity.free_bytes
    observed = []

    def free(path):
        if path.name == '.preimage-stage':
            observed.append(path)
            return 0
        return probe(path)

    monkeypatch.setattr(disk_capacity, 'free_bytes', free)
    monkeypatch.setattr(artifact_cleanup, 'reclaim_space',
                        lambda *args, **kwargs: pytest.fail('fenced preimage capture started a deleting janitor'))
    transaction._execute(item.payload, item.directory)
    result = json.loads((item.directory / 'result.json').read_text())
    assert result['status'] == 'failed-restored' and 'rollback copy cannot fit' in result['detail']
    assert observed == [item.directory / '.preimage-stage']
    assert runtime.current_target() == item.old and item.old.exists()
    assert list((item.home / 'recovery' / 'checkpoints').glob('*/manifest.json'))
    assert not read_maintenance_status().active


def test_a_model_download_that_cannot_fit_is_refused_before_any_byte_moves(installation, monkeypatch, capsys):
    from daecore import artifact_cleanup
    from daecore.inference.model_preparation import PlannedTransfer, PreparePlan

    item = installation
    owed = PlannedTransfer("embedder", "example", ("model.onnx",), 3 * 2**30, 3 * 2**30)
    monkeypatch.setattr("daecore.inference.model_preparation.preparation_plan",
                        lambda config: PreparePlan(transfers=(owed,), free_disk_bytes=2**30))
    monkeypatch.setattr("daecore.inference.model_preparation.prepare_models",
                        lambda *args, **kwargs: pytest.fail("models were prepared without the space"))
    # Eligible cleanup is permitted; this update's exact recovery floor is not.
    reclaim = artifact_cleanup.reclaim_space
    observed = []

    def cleanup(*args, **kwargs):
        checkpoint = Path(update_journal.read_state(item.directory)['checkpoint']['path'])
        roots = (item.directory / 'preimage', checkpoint)
        before = {root: {path.relative_to(root): path.read_bytes() for path in root.rglob('*') if path.is_file()}
                  for root in roots}
        assert all(root.is_dir() for root in roots)
        report = reclaim(*args, **kwargs)
        assert all(root.is_dir() for root in roots)
        assert before == {root: {path.relative_to(root): path.read_bytes() for path in root.rglob('*') if path.is_file()}
                          for root in roots}
        assert item.old.exists() and item.candidate.exists()
        observed.append(report)
        return report

    monkeypatch.setattr(artifact_cleanup, 'reclaim_space', cleanup)
    transaction._execute(item.payload, item.directory)
    assert json.loads((item.directory / "result.json").read_text())["status"] == "failed-restored"
    assert runtime.current_target() == item.old
    assert len(observed) == 1
    out = capsys.readouterr().out
    assert "Not enough disk space for model preparation" in out
    assert "on the model volume, then run daecore update" in out


def test_missing_model_roles_cannot_be_treated_as_a_ready_preparation(installation, monkeypatch):
    from daecore.inference.model_preparation import PrepareResult

    item = installation
    monkeypatch.setattr(
        "daecore.inference.model_preparation.prepare_models", lambda config, **_kwargs: PrepareResult(())
    )
    transaction._execute(item.payload, item.directory)
    result = json.loads((item.directory / "result.json").read_text())
    assert result['status'] == 'failed-restored'
    assert 'required model preparation failed' in result['detail']
    assert runtime.current_target() == item.old


@pytest.mark.parametrize('put_back', [False, True])
def test_a_model_check_that_needed_the_files_left_out_is_no_evidence_for_the_next_update(installation, put_back):
    # The next runtime starts without them again, so its models must be tested.
    item = installation
    site = installed_package_root(item.candidate).parent
    (site / 'sympy-1.0.dist-info').mkdir()
    if put_back:
        (site / 'sympy').mkdir()
    transaction._execute(item.payload, item.directory)
    result = json.loads((item.directory / 'result.json').read_bytes())
    assert result['status'] == 'committed'
    assert ('model_fingerprint' in result) is not put_back


def test_an_update_reuses_the_last_model_check_only_while_everything_it_proved_holds(
    installation, monkeypatch, tmp_path
):
    import importlib

    from daecore.inference import model_preparation
    from daecore.inference.hardware import GpuHardware
    from daecore.inference.model_preparation import PrepareResult, RolePrepareOutcome

    item = installation
    transaction._execute(item.payload, item.directory)
    request = SimpleNamespace(**{name: item.payload[name] for name in (
        'candidate_version', 'requested_mode', 'requested_source', 'restart_daemon', 'new_update_state',
    )}, predecessor_exe=str(item.candidate / 'Scripts' / 'daecore.exe'))
    gpu, driver, reranker, lease_holds, prepared, leased = ['GPU 0'], ['31.0.101.1340'], ['ready'], [True], [], []

    def prepare(config, **kwargs):
        prepared.append(gpu[0])
        return PrepareResult(tuple(
            RolePrepareOutcome(role, reranker[0] if role == 'reranker' else 'ready', role)
            for role in ('embedder', 'reranker')))

    def lease(config):
        leased.append(gpu[0])
        return lease_holds[0]

    monkeypatch.setattr(model_preparation, 'prepare_models', prepare)
    monkeypatch.setattr(model_preparation, 'lease_prepared_models', lease)
    monkeypatch.setattr('daecore.inference.hardware.detect_gpu_hardware', lambda: GpuHardware(True, gpu[0], driver[0]))

    def update():
        payload, directory = update_journal.read_request(update_journal.prepare_request(request, item.candidate))
        transaction._execute(payload, directory)
        result = json.loads((directory / 'result.json').read_bytes())
        assert result['status'] == 'committed'
        return result

    proved = update()
    assert prepared == ['GPU 0'] and leased == [] and 'model_fingerprint' in proved
    reused = update()
    assert prepared == ['GPU 0'] and leased == ['GPU 0']
    assert reused['model_fingerprint'] == proved['model_fingerprint']
    # On a busy computer a note about a pending cleanup can follow.
    assert 'models unchanged since the last verified update' in reused['detail']
    # A new release label alone still requires a fresh lease, but no model load.
    import daecore

    path = Path(daecore.__file__).with_name('_version.py')
    original_source = path.read_bytes()
    changed = original_source.replace(f'__version__ = "{daecore.__version__}"'.encode(), b'__version__ = "98.76.54"')
    assert changed != original_source
    with monkeypatch.context() as patch:
        read = Path.read_bytes
        patch.setattr(Path, 'read_bytes', lambda p: changed if p == path else read(p))
        assert update()['model_fingerprint'] == proved['model_fingerprint']
        assert prepared == ['GPU 0'] and leased == ['GPU 0', 'GPU 0']
    # A bundle that no longer verifies is prepared and tested again.
    lease_holds[0] = False
    update()
    assert prepared == ['GPU 0', 'GPU 0']
    lease_holds[0] = True
    # Any changed input is tested again: the GPU, a package that loads
    # models, or one such a package requires. A package unrelated to models,
    # or one only an optional extra asks for, does not count.
    gpu[0] = 'GPU 1'
    changed_gpu = update()
    assert changed_gpu['model_fingerprint'] != proved['model_fingerprint']
    # So is a new driver for the same GPU, which can change what the GPU runs.
    driver[0] = '32.0.101.7095'
    assert update()['model_fingerprint'] != changed_gpu['model_fingerprint']
    driver[0] = '31.0.101.1340'
    site = tmp_path / 'site'

    def install(name, version='1.0', *requires):
        for old in site.glob(f'{name}-*.dist-info'):
            (old / 'METADATA').unlink()
            old.rmdir()
        probe = site / f'{name}-{version}.dist-info'
        probe.mkdir(parents=True)
        (probe / 'METADATA').write_text(
            f'Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n'
            + ''.join(f'Requires-Dist: {requirement}\n' for requirement in requires), encoding='utf-8')
        importlib.invalidate_caches()

    from daecore import subprocesses

    package = Path(subprocesses.__file__).parent
    read_bytes = Path.read_bytes

    def edit(*edited):
        monkeypatch.setattr(Path, 'read_bytes', lambda path: read_bytes(path) + (
            b'#' if path.is_relative_to(package) and path.relative_to(package).as_posix().startswith(edited)
            else b''))

    install('unrelated-probe')
    install('dependency-probe')
    install('optional-probe')
    monkeypatch.syspath_prepend(str(site))
    # Nor does Daecore code the check never runs: the terminal, the daemon,
    # operation control and the health checks. The clock in time_utils.py is
    # code it runs: the lock it takes and the profile it records read the time.
    edit('term/', 'daemon/', 'daemon_process/', 'operations/', 'assurance/', 'doctor/', 'inference/assurance')
    assert update()['model_fingerprint'] == changed_gpu['model_fingerprint']
    monkeypatch.setattr(Path, 'read_bytes', read_bytes)
    install('tokenizers-probe', '1.0', 'dependency-probe>=1', 'optional-probe; extra == "x"')
    with_root = update()['model_fingerprint']
    assert with_root != changed_gpu['model_fingerprint']
    install('optional-probe', '2.0')
    install('unrelated-probe', '2.0')
    assert update()['model_fingerprint'] == with_root
    install('dependency-probe', '2.0')
    with_dependency = update()['model_fingerprint']
    assert with_dependency != with_root
    # So does the code the check runs: the preparation itself, a module it
    # imports on load, a loader it imports when called, and the launcher
    # deeper down that starts GPU model workers. So do the packaged relevance
    # mappings the reranker is checked against, the code that reads them, and
    # the list of package files the runtime leaves out.
    loading = ('inference/model_preparation.py', 'inference/model/assets.py', 'inference/roles/embedding.py',
               'subprocesses.py', 'data/rerank_calibration.json',
               'retrieval/prefix_selection.py', 'runtime_contracts.py')
    for name in loading:
        edit(name)
        assert update()['model_fingerprint'] != with_dependency, name
    monkeypatch.setattr(Path, 'read_bytes', read_bytes)
    # And the ranking policy a mapping is bound to.
    from daecore.retrieval import searcher

    rrf_k = searcher.RRF_K_DEFAULT
    monkeypatch.setattr(searcher, 'RRF_K_DEFAULT', rrf_k + 1)
    assert update()['model_fingerprint'] != with_dependency
    monkeypatch.setattr(searcher, 'RRF_K_DEFAULT', rrf_k)
    # The new GPU, its driver change and the driver's return, the root package, its dependency, then each
    # loading module and the ranking policy.
    tested = ['GPU 0', 'GPU 0', 'GPU 1', 'GPU 1', 'GPU 1', 'GPU 1', 'GPU 1', *['GPU 1'] * (len(loading) + 1)]
    assert prepared == tested
    # A check that passed only degraded is no evidence, even on the GPU whose
    # models a verified update proved ready. (An interrupted attempt is closed,
    # never continued, so its own evidence never reaches a later check.)
    reranker[0] = 'degraded'
    gpu[0] = 'GPU 0'
    assert 'model_fingerprint' not in update()
    reranker[0] = 'ready'
    # With no evidence left, a runtime without the preparation source still
    # tests its models: a missing fingerprint never matches missing evidence.
    preparation = package / 'inference' / 'model_preparation.py'
    stat_path = Path.stat

    def without_preparation(path, *args, **kwargs):
        if path == preparation:
            raise FileNotFoundError(str(path))
        return stat_path(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'stat', without_preparation)
    assert 'model_fingerprint' not in update()
    monkeypatch.setattr(Path, 'stat', stat_path)
    update()
    assert prepared == [*tested, 'GPU 0', 'GPU 0', 'GPU 0']
    # Repairing a profile with a suspect role tests the models again, and a
    # repair whose test fails leaves the fault in place.
    profile.record_suspect('profile', 'the reranker kept failing')
    update()
    assert len(prepared) == len(tested) + 4
    profile.record_suspect('profile', 'the reranker kept failing')
    reranker[0] = 'failed'
    payload, directory = update_journal.read_request(update_journal.prepare_request(request, item.candidate))
    transaction._execute(payload, directory)
    assert json.loads((directory / 'result.json').read_bytes())['status'] == 'failed-restored'
    assert len(prepared) == len(tested) + 5
    assert profile.active_profile().suspect is not None
    # An unchanged model set keeps its proof.
    reranker[0] = 'ready'
    fingerprint = update()['model_fingerprint']
    count_before = len(prepared)
    assert update()['model_fingerprint'] == fingerprint
    assert len(prepared) == count_before


@pytest.mark.parametrize('driver, warned', [('32.0.101.7095', False), ('33.0.101.1000', True)])
def test_a_journaled_update_cannot_start_another_timing_or_change_its_request(
    installation, monkeypatch, capsys, driver, warned,
):
    """A candidate handed a fixed route still warns if the check no longer holds."""
    from daecore.inference.hardware import GpuHardware
    from tests._helpers.gpu_timing import gpu_timing

    iris = 'Intel(R) Iris(R) Xe Graphics'
    with operation_scope('daecore.cli.update', initiator=Initiator.CLI):
        profile.write_activation(
            requested_mode='auto', requested_source='auto', profile=profile.profile_for_mode('cpu'),
            runtime_target=str(installation.old), onnx_runtime_version=runtime_install_plan('cpu').runtime_version,
            selection_reason='the GPU was not clearly faster', verification_detail='test native boundary')
    profile.write_speed_check(gpu_timing(adapter=iris, driver='32.0.101.7095'))
    timing = profile.speed_check_path().read_bytes()
    monkeypatch.setattr('daecore.inference.hardware.detect_gpu_hardware', lambda: GpuHardware(True, iris, driver))

    transaction._execute(installation.payload, installation.directory)

    assert json.loads((installation.directory / 'result.json').read_bytes())['status'] == 'committed'
    assert profile.load_state_strict().active_profile == profile.profile_for_mode('cpu').profile_id
    # A timing may change only before the journal is published.
    assert profile.speed_check_path().read_bytes() == timing
    shown = ''.join(capsys.readouterr())
    assert ('GPU timing out of date' in shown) is warned
    assert ('daecore setup --accelerator auto' in shown) is warned


@pytest.mark.parametrize('drift', [False, True])
def test_measured_auto_switch_revalidates_the_choice_under_the_fence(installation, monkeypatch, drift):
    """Losing the approved GPU after provider verification must restore the CPU, never certify the wrong pair."""
    from daecore.inference import accelerator
    from tests._helpers.gpu_timing import gpu_timing, simulate_timing_device

    item = installation
    device = profile.HardwareSnapshot('win32', 'AMD64', True, 'Intel Iris Xe', 'intel', '32.1')
    before = profile.write_activation(
        requested_mode='auto', requested_source='explicit', profile=profile.FLOOR_PROFILE,
        runtime_target=str(item.old), onnx_runtime_version=runtime_install_plan('cpu').runtime_version,
        selection_reason='previous device', verification_detail='previously tested')
    profile.write_speed_check(gpu_timing('gpu', 'gpu', adapter=device.gpu_detail, driver=device.gpu_driver))
    simulate_timing_device(monkeypatch, lambda: device)
    verified = []

    def verify(plan, **_kwargs):
        nonlocal device
        verified.append(plan.provider_mode)
        if drift:
            device = profile.HardwareSnapshot('win32', 'AMD64', False, None, None)

    monkeypatch.setattr(accelerator, 'ensure_runtime_provider', verify)
    update_journal.active_path().unlink()
    request = SimpleNamespace(**{name: item.payload[name] for name in (
        'candidate_version', 'predecessor_exe', 'requested_source', 'restart_daemon', 'new_update_state',
    )}, requested_mode='auto')
    request_id = update_journal.prepare_request(request, item.candidate, explicit_accelerator=True)
    payload, directory = update_journal.read_request(request_id)
    transaction._execute(payload, directory)
    result = json.loads((directory / 'result.json').read_bytes())
    assert verified == ['vulkan']
    assert result['status'] == ('failed-restored' if drift else 'committed')
    if drift:
        from daecore.daemon.runtime_change import profile_payload_matches

        # Restoring a profile stamps its write time again. Every selection field must match.
        assert runtime.current_target() == item.old
        assert profile_payload_matches(profile.load_state_strict().payload(), before.payload())
        assert update_state.read_update_state() == item.receipt
    else:
        active = profile.load_state_strict()
        assert runtime.current_target() == item.candidate
        assert (active.mode, active.requested_mode, active.requested_source) == ('vulkan', 'auto', 'explicit')


def test_the_model_fingerprint_covers_every_package_the_inference_code_imports():
    import ast
    import re
    import sys
    from pathlib import Path

    import daecore.inference

    package = Path(daecore.inference.__file__).parent
    imported = set()
    for path in package.rglob('*.py'):
        for node in ast.walk(ast.parse(path.read_bytes())):
            if isinstance(node, ast.Import):
                imported.update(alias.name.partition('.')[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                imported.add(node.module.partition('.')[0])
    third_party = {name for name in imported
                   if name not in sys.stdlib_module_names and name not in {'daecore', '__future__'}}
    assert {'onnxruntime', 'tokenizers'} <= third_party
    # The import scan includes Windows branches on every host, including
    # those where the pywin32 distribution cannot be installed.
    distributions = dict.fromkeys(('pywintypes', 'win32con', 'win32file'), 'pywin32')
    roots = {distributions.get(name, re.sub(r'[-_.]+', '-', name).lower()) for name in third_party}
    assert sorted(name for name in roots if not name.startswith(model_evidence.MODEL_PACKAGES)) == []


def test_failed_first_adoption_restores_an_absent_profile(installation, monkeypatch):
    item = installation
    with operation_scope(
        'daecore.cli.update', initiator=Initiator.CLI
    ):
        profile.remove_state()
    monkeypatch.setattr("daecore.inference.hardware.detect_runtime_mode", lambda python: "cpu")
    monkeypatch.setattr(
        update_convergence, "_converge_data",
        lambda *args: (_ for _ in ()).throw(RuntimeError("migration refused")),
    )
    transaction._execute(item.payload, item.directory)
    assert profile.load_state_strict() is None
    assert runtime.current_target() == item.old
    assert json.loads((item.directory / "result.json").read_text())["status"] == "failed-restored"


@pytest.mark.parametrize("fail_after_convergence", [False, True])
def test_update_rebuilds_an_index_owing_new_stamps_without_losing_source_content(
    installation,
    monkeypatch,
    fail_after_convergence,
):
    from daecore.daemon.update import proof as update_proof

    monkeypatch.setattr(update_proof, 'prove', lambda *_args: None)  # The candidate here is a fixture.
    from daecore.config import load_config
    from daecore.reconcile import RECONCILE_RULES, package_fingerprints, plan_current
    from daecore.retrieval import embedders, rebuild
    from daecore.storage.index import connections, metadata, pointer
    from daecore.workspace.registry import load_registry
    from tests._helpers.workspace_registry import register_workspace
    from tests.indexing.test_global_build import (
        _entry,
        _FakeEmbedder,
        _make_workspace,
        _sync_stanzas,
    )

    item = installation
    workspace = item.home / "fixture-workspace"
    _make_workspace(
        workspace,
        doc_name="update.md",
        body="# Update invariant\n\nAccepted source content must survive index publication.\n",
    )
    register_workspace(_entry("ws-update", workspace, "update"))
    _sync_stanzas()
    config = load_config()
    monkeypatch.setattr(embedders, "make_embedder", lambda **kwargs: _FakeEmbedder())
    from tests._helpers.build_contract import install_controlled_embedder_assets

    install_controlled_embedder_assets(item.home, monkeypatch)
    with operation_scope("daecore.cli.refresh", initiator=Initiator.INTERNAL):
        rebuild.build_global_index(config, load_registry())
    conn = connections.open_db(config.index_path)
    try:
        for name, value in package_fingerprints(RECONCILE_RULES, config=config).items():
            metadata.set_meta(conn, name, value)
        # A missing embedding stamp owes the rebuild only update may run.
        metadata.delete_meta(conn, 'corpus_embed_realization')
        conn.commit()
        from daecore.storage.index.payloads import hydrate_text_rows

        def corpus_texts(connection):
            rows = connection.execute('SELECT source_uid, content_ref FROM chunks WHERE memory_id IS NULL')
            return sorted((row['source_uid'], row['content']) for row in hydrate_text_rows(connection, rows))

        before = corpus_texts(conn)
    finally:
        conn.close()
    assert before
    served = pointer.read_pointer(config.index_path).generation
    assert plan_current(config)
    if fail_after_convergence:
        original = update_convergence._converge_data

        def fail(*args):
            original(*args)
            raise RuntimeError("failure after the index rebuild")

        monkeypatch.setattr(update_convergence, "_converge_data", fail)
    transaction._execute(item.payload, item.directory)
    if fail_after_convergence:
        # The update's checkpoint restores the predecessor with its runtime:
        # the rebuild is undone and its drift is owed again.
        assert runtime.current_target() == item.old
        assert pointer.read_pointer(config.index_path).generation == served
        assert plan_current(config)
    else:
        assert runtime.current_target() == item.candidate, update_journal.read_state(item.directory)
        assert pointer.read_pointer(config.index_path).generation > served
        assert plan_current(config) == ()
    conn = connections.open_db_readonly(config.index_path, allow_wal=True)
    try:
        assert corpus_texts(conn) == before
    finally:
        conn.close()


@pytest.mark.parametrize("failed_write", ["forward", "rollback"])
def test_lost_profile_publication_cannot_pass_readback(installation, monkeypatch, failed_write):
    item = installation
    restore = profile.restore_record

    def lost(record, *args, **kwargs):
        is_candidate = record.active_runtime["runtime_target"] == str(item.candidate)
        if (failed_write == "forward" and is_candidate) or (
            failed_write == "rollback" and not is_candidate
        ):
            return record
        return restore(record, *args, **kwargs)

    monkeypatch.setattr(profile, "restore_record", lost)
    if failed_write == "rollback":
        monkeypatch.setattr(
            update_convergence, "_converge_data",
            lambda *args: (_ for _ in ()).throw(RuntimeError("projection failed")),
        )
        with pytest.raises(RuntimeError, match="predecessor profile did not read back"):
            transaction._execute(item.payload, item.directory)
        assert read_maintenance_status().active
        assert update_journal.active_path().exists()
    else:
        transaction._execute(item.payload, item.directory)
        assert (
            json.loads((item.directory / "result.json").read_text())["status"] == "failed-restored"
        )
        assert runtime.current_target() == item.old


@pytest.mark.parametrize('debug', [False, True])
def test_worker_failure_keeps_traceback_in_the_log_despite_retired_debug_env(installation, monkeypatch, capsys, debug):
    def fail(*args):
        return {}['missing']

    monkeypatch.setattr(update_convergence, '_converge_data', fail)
    if debug:
        monkeypatch.setenv('DAECORE_DEBUG', '1')
    else:
        monkeypatch.delenv('DAECORE_DEBUG', raising=False)
    transaction._execute(installation.payload, installation.directory)
    out, err = capsys.readouterr()
    assert out.count("'missing'") == 1 and 'KeyError' not in out
    assert 'KeyError' not in err and 'Traceback' not in err
    from daecore.paths import home

    logged = (home() / 'cli-crash.log').read_text(encoding='utf-8')
    assert 'Traceback' in logged and "KeyError: 'missing'" in logged


def test_the_recovery_kit_holds_a_staged_release(installation):
    kit = installation.directory / 'kit'
    assert (kit / 'daecore' / '_handover.py').is_file()
    assert (kit / '_daecore_entry.py').is_file()
    assert (kit / 'daecore-1.0.0.dist-info' / 'RECORD').read_text(encoding='utf-8') == 'daecore/__init__.py,,\n'
    assert not (kit / 'wheels').exists()


def test_the_recovery_kit_keeps_where_a_wheel_install_read_its_files(installation):
    """A rebuilt candidate needs this entry back, or its record never matches the journal's."""
    update_journal.active_path().unlink()
    installed = next(installation.candidate.rglob('daecore-1.0.0.dist-info'))
    (installed / 'direct_url.json').write_text('{"url": "file:///a/temporary/folder"}', encoding='utf-8')
    request = SimpleNamespace(**{name: installation.payload[name] for name in (
        'candidate_version', 'predecessor_exe', 'requested_mode', 'requested_source',
        'restart_daemon', 'new_update_state',
    )})
    journal_id = update_journal.prepare_request(request, installation.candidate)
    kept = installation.directory.parent / journal_id / 'kit' / 'daecore-1.0.0.dist-info' / 'direct_url.json'
    assert kept.read_text(encoding='utf-8') == '{"url": "file:///a/temporary/folder"}'


def test_a_kit_that_cannot_be_written_publishes_no_update(installation, monkeypatch):
    update_journal.active_path().unlink()
    monkeypatch.setattr(update_journal.shutil, 'copy2', lambda *_a: (_ for _ in ()).throw(OSError('disk full')))
    request = SimpleNamespace(**{name: installation.payload[name] for name in (
        'candidate_version', 'predecessor_exe', 'requested_mode', 'requested_source',
        'restart_daemon', 'new_update_state',
    )})
    with pytest.raises(OSError, match='disk full'):
        update_journal.prepare_request(request, installation.candidate)
    assert not update_journal.active_path().exists(), 'recovery can rebuild only from a finished kit'


def test_a_finished_update_releases_its_kit(installation):
    from daecore import paths
    from daecore.daemon.update import artifacts as update_artifacts

    kit = installation.directory / 'kit'
    assert kit.is_dir()
    update_artifacts.release_preimages(paths.home(), installation.directory)
    assert not kit.exists()
