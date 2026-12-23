"""Each recovery entry refuses, releases and reports on its own terms, whatever state it finds."""
from __future__ import annotations

import io
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.daemon import fence as fence_module
from daecore.daemon import recovery as recovery_module
from daecore.daemon import spawn_guard, trust
from daecore.daemon.fence import DaemonStopResult, MaintenanceFenceError
from daecore.daemon.maintenance.decisions import (
    MaintenanceRecoveryAdjudicationError,
    RecoveryDecisionKind,
)
from daecore.daemon.maintenance.intent import (
    begin_maintenance_intent,
    read_maintenance_intent,
)
from daecore.daemon.maintenance.manifest import (
    begin_maintenance_manifest,
    read_maintenance_manifest,
)
from daecore.daemon.recovery import (
    abort_provisional_maintenance,
    adopt_offline_maintenance,
    clear_intent_only_maintenance,
    recover_offline_maintenance,
)
from daecore.enablement import sentinel_path
from daecore.lifecycle_gate import LifecycleLease, read_lifecycle_decision
from daecore.operations import context as context_module
from daecore.operations.context import OperationContext
from daecore.operations.contract import Initiator, Posture
from daecore.operations.recovery_contracts import OperationRecoveryError
from daecore.operations.registry import policy_binding_for
from daecore.operations.runtime import recovery_operation_scope
from daecore.relay_support import identity as relay_identity
from tests.daemon._recovery_support import (
    RESTORE_OPERATION,
    adjudicated,
    crashed_fence,
    decision_for,
    isolate_recovery_io,
    maintenance_lease,
)


def _intent_only():
    lease = maintenance_lease()
    intent = begin_maintenance_intent(lease=lease)
    lease.release()
    return intent


def _provisional_entry(*, daemon_was_running: bool = True):
    """A dead owner's fence that never froze, which recovery aborts."""
    lease = maintenance_lease()
    intent = begin_maintenance_intent(lease=lease)
    begin_maintenance_manifest(
        lease=lease,
        intent=intent,
        operation_journal_kind="store-restore",
        operation_journal_id="restore-provisional",
        daemon_was_running=daemon_was_running,
        operation_binding=policy_binding_for(RESTORE_OPERATION),
    )
    lease.release()
    return intent


@dataclass(frozen=True)
class _Entry:
    run: Callable
    begin: Callable
    context_refusal: str
    failure: str
    allow_intent_only: bool = False
    announces_a_block: bool = False


_ENTRIES = {
    'adopt': _Entry(
        run=lambda operation, decision: adopt_offline_maintenance(
            SimpleNamespace(), operation_context=operation, decision=decision,
        ),
        begin=lambda: crashed_fence()[0],
        context_refusal="maintenance recovery requires its admitted recovery operation context",
        failure="offline maintenance recovery failed",
        announces_a_block=True,
    ),
    'clear': _Entry(
        run=lambda operation, decision: clear_intent_only_maintenance(operation_context=operation, decision=decision),
        begin=_intent_only,
        context_refusal="intent-only recovery requires its admitted recovery operation context",
        failure="intent-only maintenance recovery failed",
        allow_intent_only=True,
    ),
    'abort': _Entry(
        run=lambda operation, decision: abort_provisional_maintenance(operation_context=operation, decision=decision),
        begin=_provisional_entry,
        context_refusal="provisional-entry recovery requires its admitted recovery context",
        failure="provisional-entry maintenance recovery failed",
    ),
}


@pytest.fixture(params=sorted(_ENTRIES))
def entry(request) -> _Entry:
    return _ENTRIES[request.param]


def _recovery_scope(entry_: _Entry, intent):
    return recovery_operation_scope(
        RESTORE_OPERATION,
        expected_correlation_id=intent.correlation_id,
        allow_intent_only=entry_.allow_intent_only,
    )


def _raises(failure):
    def raiser(*_args, **_kwargs):
        raise failure
    return raiser


def _stand_in_decision(intent, kind: RecoveryDecisionKind, **fields):
    """A shape adjudication never mints, for the guards behind its own checks."""
    return SimpleNamespace(**{
        'kind': kind,
        'operation_type': RESTORE_OPERATION,
        'expected_correlation_id': intent.correlation_id,
        'evidence_sha256': 'e' * 64,
        'expected_identity_sha256': 'x' * 64,
        'operation_verification_sha256': 'v' * 64,
        'operation_plan': None,
        **fields,
    })


class _StandInFence:
    restart_on_reopen = None

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def resume_recovery(self, **_fields):
        pass


@pytest.mark.parametrize('stranger', ['another context', 'another initiator', 'a live posture'])
def test_an_entry_refuses_all_but_its_own_admitted_recovery_context(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
    entry: _Entry,
    stranger: str,
) -> None:
    context = SimpleNamespace(
        initiator=Initiator.CLI if stranger == 'another initiator' else Initiator.RECOVERY,
        effective_posture=Posture.LIVE if stranger == 'a live posture' else Posture.OFFLINE,
    )
    current = object() if stranger == 'another context' else context
    monkeypatch.setattr(recovery_module, 'current_operation_context', lambda: current)

    with pytest.raises(MaintenanceFenceError) as raised:
        entry.run(context, None)

    assert str(raised.value) == entry.context_refusal
    assert read_lifecycle_decision().active is False


@pytest.mark.parametrize(('run', 'begin', 'refusal'), [
    (_ENTRIES['adopt'].run, _provisional_entry, 'does not authorize adoption'),
    (_ENTRIES['clear'].run, _provisional_entry, 'does not authorize intent removal'),
    (_ENTRIES['abort'].run, lambda: crashed_fence()[0], 'does not authorize entry abort'),
], ids=['adopt', 'clear', 'abort'])
def test_an_entry_refuses_a_true_decision_meant_for_another_entry(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
    run,
    begin,
    refusal: str,
) -> None:
    intent = begin()
    manifest = read_maintenance_manifest()
    isolate_recovery_io(monkeypatch)
    decision = adjudicated(monkeypatch, intent)
    monkeypatch.setattr(context_module, 'acquire_operation_admission_lease',
                        _raises(AssertionError('this refusal comes before admission')))

    with recovery_operation_scope(RESTORE_OPERATION, expected_correlation_id=intent.correlation_id) as operation:
        with pytest.raises(MaintenanceFenceError, match=refusal):
            run(operation, decision)

    assert read_maintenance_intent() == intent
    assert read_maintenance_manifest() == manifest


@pytest.mark.parametrize('change', [
    {'kind': RecoveryDecisionKind.ABORT_PROVISIONAL_ENTRY},
    {'disposition': None},
    {'resume_phase': None},
    {'operation_journal_kind': None},
    {'operation_journal_id': None},
], ids=lambda change: next(iter(change)))
def test_adoption_needs_a_resumable_decision_and_everything_it_resumes_from(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: dict,
) -> None:
    intent, _manifest = crashed_fence()
    decision = adjudicated(monkeypatch, intent)
    stand_in = SimpleNamespace(**{name: getattr(decision, name) for name in (
        'kind', 'disposition', 'resume_phase', 'operation_journal_kind', 'operation_journal_id',
    )} | change)
    monkeypatch.setattr(recovery_module, 'validate_recovery_decision', lambda *_a, **_k: None)

    with recovery_operation_scope(RESTORE_OPERATION, expected_correlation_id=intent.correlation_id) as operation:
        with pytest.raises(MaintenanceFenceError, match='does not authorize adoption'):
            adopt_offline_maintenance(SimpleNamespace(), operation_context=operation, decision=stand_in)


@pytest.mark.parametrize(('name', 'absent', 'refusal'), [
    ('adopt', 'read_maintenance_intent', 'maintenance recovery requires both intent and operation manifest'),
    ('adopt', 'read_maintenance_manifest', 'maintenance recovery requires both intent and operation manifest'),
    ('clear', 'read_maintenance_intent', 'maintenance recovery intent is missing'),
    ('abort', 'read_maintenance_intent', 'provisional-entry recovery requires intent and manifest'),
    ('abort', 'read_maintenance_manifest', 'provisional-entry recovery requires intent and manifest'),
])
def test_an_entry_refuses_when_a_record_it_needs_is_gone(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    absent: str,
    refusal: str,
) -> None:
    chosen = _ENTRIES[name]
    intent = chosen.begin()
    decision = adjudicated(monkeypatch, intent)
    monkeypatch.setattr(recovery_module, absent, lambda: None)

    with _recovery_scope(chosen, intent) as operation:
        with pytest.raises(MaintenanceFenceError) as raised:
            chosen.run(operation, decision)

    assert str(raised.value) == refusal
    assert read_lifecycle_decision().active is False


def test_intent_only_recovery_needs_no_manifest(isolated_control: Path) -> None:
    intent = _intent_only()
    decision = decision_for(intent)

    with _recovery_scope(_ENTRIES['clear'], intent) as operation:
        assert _ENTRIES['clear'].run(operation, decision) is True


def test_a_failed_check_is_reported_under_the_entrys_own_name(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
    entry: _Entry,
) -> None:
    intent = entry.begin()
    decision = adjudicated(monkeypatch, intent)
    emitted: list[str] = []
    monkeypatch.setattr(recovery_module, 'emit_maintenance_event', lambda kind, *_a, **_k: emitted.append(kind))
    cause = MaintenanceRecoveryAdjudicationError('the records changed after adjudication')
    monkeypatch.setattr(recovery_module, 'validate_recovery_decision', _raises(cause))

    with _recovery_scope(entry, intent) as operation:
        with pytest.raises(MaintenanceFenceError) as raised:
            entry.run(operation, decision)

    assert str(raised.value) == f'{entry.failure}: the records changed after adjudication'
    assert raised.value.__cause__ is cause
    assert emitted == (['maintenance.recovery_blocked'] if entry.announces_a_block else [])
    assert read_lifecycle_decision().active is False


def test_a_maintenance_refusal_passes_through_an_entry_unchanged(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
    entry: _Entry,
) -> None:
    intent = entry.begin()
    decision = adjudicated(monkeypatch, intent)
    refusal = MaintenanceFenceError('a refusal written for the operator')
    monkeypatch.setattr(recovery_module, 'validate_recovery_decision', _raises(refusal))

    with _recovery_scope(entry, intent) as operation:
        with pytest.raises(MaintenanceFenceError) as raised:
            entry.run(operation, decision)

    assert raised.value is refusal


def test_denied_admission_refuses_and_leaves_the_records_for_a_retry(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
    entry: _Entry,
) -> None:
    intent = entry.begin()
    manifest = read_maintenance_manifest()
    events = isolate_recovery_io(monkeypatch)
    decision = adjudicated(monkeypatch, intent)
    monkeypatch.setattr(context_module, 'acquire_operation_admission_lease', lambda *, exclusive, timeout_sec: None)

    with _recovery_scope(entry, intent) as operation:
        with pytest.raises(MaintenanceFenceError, match='did not release recovery admission'):
            entry.run(operation, decision)
        assert read_lifecycle_decision().active is False
        assert events.count('lock-enter') == events.count('lock-exit')

    assert read_maintenance_intent() == intent
    assert read_maintenance_manifest() == manifest


@pytest.mark.parametrize('failure', [RuntimeError('the manifest write failed'), KeyboardInterrupt()], ids=['error', 'interrupt'])
def test_a_failed_adoption_lets_go_of_everything_newest_first(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: BaseException,
) -> None:
    intent, _manifest = crashed_fence()
    events = isolate_recovery_io(monkeypatch)
    decision = adjudicated(monkeypatch, intent)
    monkeypatch.setattr(recovery_module, 'adopt_maintenance_manifest', _raises(failure))
    release_admission = OperationContext.release_admission_lease
    release_lifecycle = LifecycleLease.release

    def noting_admission(context):
        events.append('admission')
        release_admission(context)

    def noting_lifecycle(lease):
        events.append('lifecycle')
        release_lifecycle(lease)

    with recovery_operation_scope(RESTORE_OPERATION, expected_correlation_id=intent.correlation_id) as operation:
        with monkeypatch.context() as patches:
            patches.setattr(OperationContext, 'release_admission_lease', noting_admission)
            patches.setattr(LifecycleLease, 'release', noting_lifecycle)
            with pytest.raises((MaintenanceFenceError, KeyboardInterrupt)):
                adopt_offline_maintenance(SimpleNamespace(), operation_context=operation, decision=decision)
        assert events == ['lock-enter', 'admission', 'lock-exit', 'lifecycle']
        assert not operation.has_admission_lease


def test_a_release_that_fails_leaves_the_others_to_run(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    intent, _manifest = crashed_fence()
    events = isolate_recovery_io(monkeypatch)
    decision = adjudicated(monkeypatch, intent)
    monkeypatch.setattr(recovery_module, 'adopt_maintenance_manifest', _raises(RuntimeError('the write failed')))
    release_admission = OperationContext.release_admission_lease

    def stuck(context):
        release_admission(context)
        raise OSError('the admission file is locked')

    with recovery_operation_scope(RESTORE_OPERATION, expected_correlation_id=intent.correlation_id) as operation:
        with monkeypatch.context() as patches:
            patches.setattr(OperationContext, 'release_admission_lease', stuck)
            with pytest.raises(OSError, match='admission file is locked'):
                adopt_offline_maintenance(SimpleNamespace(), operation_context=operation, decision=decision)

    assert events[-1] == 'lock-exit'
    assert read_lifecycle_decision().active is False


def test_adoption_stops_the_daemon_before_admission_on_one_budget(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    intent, _manifest = crashed_fence()
    events = isolate_recovery_io(monkeypatch)
    decision = adjudicated(monkeypatch, intent)
    now = [100.0]
    monkeypatch.setattr(recovery_module, 'time', SimpleNamespace(monotonic=lambda: now[0]))
    acquire = context_module.acquire_operation_admission_lease

    def quiesce(_intent, *, timeout_sec):
        events.append(('quiesce', timeout_sec))
        now[0] += 12.0
        return DaemonStopResult(False, 'already stopped')

    def admission(*, exclusive, timeout_sec):
        events.append(('admission', exclusive, timeout_sec))
        return acquire(exclusive=exclusive, timeout_sec=timeout_sec)

    monkeypatch.setattr(fence_module, 'quiesce_and_stop_daemon', quiesce)
    monkeypatch.setattr(context_module, 'acquire_operation_admission_lease', admission)

    with recovery_operation_scope(RESTORE_OPERATION, expected_correlation_id=intent.correlation_id) as operation:
        handle = adopt_offline_maintenance(
            SimpleNamespace(), operation_context=operation, decision=decision, timeout_sec=30.0,
        )
        handle.defer_to_recovery()

    assert events[:3] == [('quiesce', 30.0), 'lock-enter', ('admission', True, 18.0)]


@pytest.fixture
def drained_daemon(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """A trusted daemon at the public HTTP boundary, noting whether the records still exist when it is asked."""
    observed = SimpleNamespace(reopened=True, records_present=[])
    monkeypatch.setattr(trust, 'resolve_endpoint', lambda: ('https://127.0.0.1:12348', '127.0.0.1', 12348, False))
    monkeypatch.setattr(trust, 'daemon_trusted', lambda *_a, **_k: True)
    monkeypatch.setattr(relay_identity, 'daemon_secret_for', lambda *_a, **_k: 'fixture-secret')
    monkeypatch.setattr(relay_identity, 'credential_header_detail',
                        lambda *_a, **_k: ({'Authorization': 'Ticket fixture'}, 'ok'))

    def response(_request, *, timeout):
        observed.records_present.append(read_maintenance_manifest() is not None)
        body = io.BytesIO(json.dumps({'reopened': observed.reopened}).encode('utf-8'))
        body.status = 200
        return body

    monkeypatch.setattr(relay_identity, 'urlopen', response)
    return observed


def test_an_abort_reopens_a_drained_daemon_while_the_records_can_still_authorize_it(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
    drained_daemon: SimpleNamespace,
) -> None:
    _provisional_entry()
    monkeypatch.setattr(fence_module, 'restart_daemon', lambda: True)

    recover_offline_maintenance(SimpleNamespace(), apply=True)

    assert drained_daemon.records_present == [True]
    assert read_maintenance_manifest() is None


def test_a_daemon_that_will_not_reopen_leaves_the_abort_to_retry(
    isolated_control: Path,
    drained_daemon: SimpleNamespace,
) -> None:
    intent = _provisional_entry()
    manifest = read_maintenance_manifest()
    drained_daemon.reopened = False

    with pytest.raises(MaintenanceFenceError, match='did not confirm provisional-drain reopen'):
        recover_offline_maintenance(SimpleNamespace(), apply=True)

    assert read_maintenance_intent() == intent
    assert read_maintenance_manifest() == manifest


@pytest.mark.parametrize(('running', 'disabled', 'restarts'), [
    (True, False, 1),
    (True, True, 0),
    (False, False, 0),
], ids=['was serving', 'the user had turned it off', 'was not running'])
def test_an_abort_restarts_only_the_service_it_interrupted(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
    running: bool,
    disabled: bool,
    restarts: int,
) -> None:
    if disabled:
        path = sentinel_path('user')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"operator":true}\n', encoding='utf-8')
    _provisional_entry(daemon_was_running=running)
    restarted: list[bool] = []
    monkeypatch.setattr(fence_module, 'restart_daemon', lambda: restarted.append(True) or True)

    recover_offline_maintenance(SimpleNamespace(), apply=True)

    assert len(restarted) == restarts
    assert read_maintenance_intent() is None


@pytest.mark.parametrize('turned_off', [False, True], ids=['still wanted', 'turned off since'])
def test_a_failed_restart_is_reported_unless_the_user_turned_daecore_off(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
    turned_off: bool,
) -> None:
    _provisional_entry()
    monkeypatch.setattr(fence_module, 'restart_daemon', lambda: False)
    monkeypatch.setattr(spawn_guard, 'user_disabled_spawn_refusal', lambda: object() if turned_off else None)

    if turned_off:
        recover_offline_maintenance(SimpleNamespace(), apply=True)
    else:
        with pytest.raises(MaintenanceFenceError, match='did not restart'):
            recover_offline_maintenance(SimpleNamespace(), apply=True)

    # Either way the entry is cleared: only the service is left for the operator.
    assert read_maintenance_intent() is None


@pytest.mark.parametrize('plan', [
    None,
    SimpleNamespace(evidence_sha256='other', expected_identity_sha256='x' * 64),
    SimpleNamespace(evidence_sha256='e' * 64, expected_identity_sha256='other'),
], ids=['no plan', 'other evidence', 'other identity'])
def test_a_journal_decision_that_lost_its_plan_is_refused(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
    plan,
) -> None:
    intent, _manifest = crashed_fence()
    decision = _stand_in_decision(intent, RecoveryDecisionKind.APPLY_OPERATION_JOURNAL, operation_plan=plan)
    monkeypatch.setattr(recovery_module, 'adjudicate_maintenance_recovery', lambda _config, *, intent: decision)

    with pytest.raises(MaintenanceFenceError, match='lost its adjudicated plan'):
        recover_offline_maintenance(SimpleNamespace(), apply=True)


@pytest.mark.parametrize('field', ['expected_identity_sha256', 'operation_verification_sha256'])
def test_resuming_a_selected_identity_needs_its_verification(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
) -> None:
    intent, _manifest = crashed_fence()
    decision = _stand_in_decision(intent, RecoveryDecisionKind.SELECT_IDENTITY, **{field: None})
    monkeypatch.setattr(recovery_module, 'adjudicate_maintenance_recovery', lambda _config, *, intent: decision)
    monkeypatch.setattr(recovery_module, 'adopt_offline_maintenance', lambda *_a, **_k: _StandInFence())

    with pytest.raises(MaintenanceFenceError, match='omitted verification identity'):
        recover_offline_maintenance(SimpleNamespace(), apply=True)


def test_a_domain_refusal_reaches_the_operator_as_a_maintenance_refusal(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    intent, _manifest = crashed_fence()
    decision = _stand_in_decision(
        intent, RecoveryDecisionKind.APPLY_OPERATION_JOURNAL,
        operation_plan=SimpleNamespace(evidence_sha256='e' * 64, expected_identity_sha256='x' * 64),
    )
    cause = OperationRecoveryError('the journal moved on')
    monkeypatch.setattr(recovery_module, 'adjudicate_maintenance_recovery', lambda _config, *, intent: decision)
    monkeypatch.setattr(recovery_module, 'adopt_offline_maintenance', lambda *_a, **_k: _StandInFence())
    monkeypatch.setattr(recovery_module, 'apply_operation_recovery', _raises(cause))

    with pytest.raises(MaintenanceFenceError) as raised:
        recover_offline_maintenance(SimpleNamespace(), apply=True)

    assert str(raised.value) == 'the journal moved on'
    assert raised.value.__cause__ is cause
