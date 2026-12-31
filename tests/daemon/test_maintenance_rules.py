"""Each rule of a maintenance record, broken alone. Together they decide who may go on with an operation after a crash.

Every test starts from a valid operation of this process, changes one thing and expects that rule's own refusal.
"""
from __future__ import annotations

import json
import re
from dataclasses import replace
from types import SimpleNamespace

import pytest

from daecore.daemon.maintenance import decisions
from daecore.daemon.maintenance import manifest as records
from daecore.daemon.maintenance.decisions import RecoveryDecisionKind
from daecore.daemon.maintenance.intent import (
    begin_maintenance_intent,
    maintenance_intent_path,
    read_maintenance_intent,
)
from daecore.daemon.maintenance.manifest import (
    MaintenanceManifestConflictError,
    MaintenanceManifestError,
    MaintenanceManifestIntegrityError,
    maintenance_manifest_path,
    read_maintenance_manifest,
)
from daecore.daemon.maintenance.records import MaintenancePhase, RecoveryDisposition
from daecore.file_replace import remove_file
from daecore.operations.contract import Posture
from daecore.operations.registry import policy_binding_for
from daecore.relay_support.protocol import canonical_sha256
from tests.daemon._recovery_support import (
    RESTORE_JOURNAL,
    RESTORE_OPERATION,
    adjudicated,
    decision_for,
    installation_identity,
    maintenance_lease,
)

OTHER_OPERATION = 'daecore.internal.runtime.update'
LIVE_OPERATION = 'daecore.background.artifact_prune'
BACK, FORWARD, CLEAR = RecoveryDisposition.ROLL_BACK, RecoveryDisposition.ROLL_FORWARD, RecoveryDisposition.CLEAR_INTENT_ONLY
ENTERING, FENCED, CUTOVER, VERIFYING, ROLLBACK, REOPENING, RECOVERY_REQUIRED = MaintenancePhase
SELECT, JOURNAL = RecoveryDecisionKind.SELECT_IDENTITY, RecoveryDecisionKind.APPLY_OPERATION_JOURNAL


def refused(text, error=MaintenanceManifestConflictError):
    return pytest.raises(error, match=f'^{re.escape(text)}$')


def _write(path, fields, seal):
    fields = {name: value for name, value in fields.items() if name != seal}
    path.write_text(json.dumps({**fields, seal: canonical_sha256(fields)}), 'utf-8')


class Operation:
    """A maintenance operation of this process, and its records as another process could have left them."""

    def __init__(self, name=RESTORE_OPERATION):
        self.lease = maintenance_lease(name)
        self.intent = begin_maintenance_intent(lease=self.lease)

    def begin(self, **changes):
        return records.begin_maintenance_manifest(**{
            'lease': self.lease, 'intent': self.intent, 'operation_journal_kind': 'store-restore-v1',
            'operation_journal_id': RESTORE_JOURNAL, 'daemon_was_running': True,
            'operation_binding': policy_binding_for(RESTORE_OPERATION), **changes})

    def announce(self, **changes):
        _write(maintenance_intent_path(), {**self.intent.as_dict(), **changes}, 'intent_hash')
        self.intent = read_maintenance_intent()
        return self.intent

    def store(self, **changes):
        _write(maintenance_manifest_path(), {**read_maintenance_manifest().as_dict(), **changes}, 'manifest_hash')
        return read_maintenance_manifest()

    def adopted(self, **changes):
        """The entry of an adoption by this process."""
        record = read_maintenance_manifest()
        return {'sequence': 1, 'prior_phase': 'fenced', 'adopter_pid': record.original_owner_pid,
                'adopter_start_identity': record.original_owner_start_identity, 'correlation_id': self.lease.correlation_id,
                'disposition': 'roll_back', 'resume_phase': 'verifying', 'evidence_sha256': 'e' * 64,
                'adopted_at': record.updated_at, **changes}

    def move(self, target, **evidence):
        return records.transition_maintenance_manifest(
            lease=self.lease, expected_manifest_hash=read_maintenance_manifest().manifest_hash,
            target_phase=target, **evidence)

    def resume(self, **evidence):
        return records.resume_adopted_maintenance(
            lease=self.lease, expected_manifest_hash=read_maintenance_manifest().manifest_hash, **evidence)

    def end(self, action, **options):
        return action(lease=self.lease, expected_manifest_hash=read_maintenance_manifest().manifest_hash,
                      **{'expected_intent_hash': self.intent.intent_hash, **options})


@pytest.fixture
def run(isolated_control):
    operation = Operation()
    yield operation
    operation.lease.release()


# Beginning

@pytest.mark.parametrize('wrong', [
    lambda run: {'intent': run.announce(operation=OTHER_OPERATION)},
    lambda run: {'intent': run.announce(owner_pid=1)},
    lambda run: {'intent': run.announce(owner_start_identity='another start')},
    lambda run: {'intent': run.announce(correlation_id='f' * 32)},
    lambda run: {'operation_binding': policy_binding_for(OTHER_OPERATION)},
], ids=['operation', 'process', 'start', 'lease', 'policy'])
def test_only_the_process_that_announced_an_operation_begins_it(run, wrong):
    with refused('maintenance intent is not owned by the live coordinator'):
        run.begin(**wrong(run))
    assert read_maintenance_manifest() is None


@pytest.mark.parametrize(('changes', 'refusal'), [
    ({'effective_posture': Posture.LIVE}, 'maintenance operation binding is not offline'),
    ({'descriptor_schema_version': 99}, 'maintenance operation binding does not match this runtime'),
    ({'descriptor_hash': '0' * 64}, 'maintenance operation binding does not match this runtime'),
    ({'registry_generation': '0' * 64}, 'maintenance operation binding does not match this runtime'),
    ({'resource_profile': 'another'}, 'maintenance operation binding does not match this runtime'),
])
def test_an_operation_begins_only_under_this_runtimes_policy(run, changes, refusal):
    with refused(refusal):
        run.begin(operation_binding=replace(policy_binding_for(RESTORE_OPERATION), **changes))


@pytest.mark.parametrize(('name', 'like'), [('daecore.not.registered', RESTORE_OPERATION), (LIVE_OPERATION, LIVE_OPERATION)])
def test_an_operation_that_is_unknown_or_needs_no_maintenance_cannot_begin(isolated_control, name, like):
    run = Operation(name)
    try:
        with refused('maintenance operation binding does not match this runtime'):
            run.begin(operation_binding=replace(
                policy_binding_for(like), operation_type=name, effective_posture=Posture.OFFLINE))
    finally:
        run.lease.release()


@pytest.mark.parametrize(('changes', 'refusal'), [
    ({'operation_journal_kind': ' store-restore-v1'}, 'operation journal identity is invalid'),
    ({'operation_journal_id': ''}, 'operation journal identity is invalid'),
    ({'daemon_was_running': 1}, 'daemon service state is invalid'),
])
def test_what_a_beginning_says_must_be_usable(run, changes, refusal):
    with refused(refusal):
        run.begin(**changes)


def test_a_beginning_needs_the_intent_that_is_stored(run):
    before = run.intent
    run.announce(preexisting_user_disabled=not before.preexisting_user_disabled)
    with refused('maintenance intent does not match the requested manifest'):
        run.begin(intent=before)


@pytest.mark.parametrize('changes', [
    {'operation': OTHER_OPERATION, 'operation_type': OTHER_OPERATION}, {'descriptor_schema_version': 99},
    {'descriptor_hash': '0' * 64}, {'registry_generation': '0' * 64}, {'resource_profile': 'another'},
    {'daemon_was_running': False}, {'intent_hash': '0' * 64}, {'intent_correlation_id': 'f' * 32},
    {'original_owner_pid': 1}, {'original_owner_start_identity': 'another start'}, {'operation_journal_kind': 'another'},
    {'operation_journal_id': 'another'}, {'phase': 'fenced'}, {'recovery_lineage': [{}]},
], ids=lambda changes: next(iter(changes)))
def test_beginning_again_finds_the_same_record_or_refuses(run, changes):
    first = run.begin()
    assert run.begin() == first
    if 'recovery_lineage' in changes:
        changes = {'recovery_lineage': [run.adopted()]}
    stored = run.store(**changes)
    with refused('durable maintenance manifest belongs to another operation'):
        run.begin()
    assert read_maintenance_manifest() == stored


# Going on

@pytest.mark.parametrize(('changes', 'refusal'), [
    ({'intent_hash': '0' * 64}, 'maintenance coordinator authority is inconsistent'),
    ({'intent_correlation_id': 'f' * 32}, 'maintenance coordinator authority is inconsistent'),
    ({'operation': OTHER_OPERATION, 'operation_type': OTHER_OPERATION}, 'maintenance coordinator authority is inconsistent'),
    ({'original_owner_pid': 1}, 'maintenance lease is not the authorized coordinator'),
    ({'original_owner_start_identity': 'another start'}, 'maintenance lease is not the authorized coordinator'),
], ids=lambda value: next(iter(value)) if isinstance(value, dict) else '')
def test_only_the_process_in_the_record_goes_on(run, changes, refusal):
    run.begin()
    run.store(**changes)
    with refused(refusal):
        run.move(FENCED, installation_identity=installation_identity())


@pytest.mark.parametrize('stranger', [
    {'adopter_pid': 1}, {'adopter_start_identity': 'another start'}, {'correlation_id': 'f' * 32}], ids=lambda c: next(iter(c)))
def test_the_last_process_that_took_over_is_the_one_that_goes_on(run, stranger):
    run.begin()
    ours, theirs = run.adopted(), run.adopted(resume_phase='rollback', **stranger)
    run.store(phase='recovery_required', recovery_lineage=[ours, {**theirs, 'sequence': 2}])
    with refused('maintenance lease is not the authorized coordinator'):
        run.resume(installation_identity=installation_identity())
    run.store(recovery_lineage=[theirs, {**ours, 'sequence': 2}])
    assert run.resume(installation_identity=installation_identity()).phase is VERIFYING


@pytest.mark.parametrize(('phase', 'target', 'evidence', 'refusal'), [
    (ENTERING, 'fenced', {}, 'maintenance target phase is invalid'),
    (FENCED, REOPENING, {}, 'maintenance phase transition fenced -> reopening is not permitted'),
    (RECOVERY_REQUIRED, VERIFYING, {}, 'recovery-required maintenance must resume through its adoption'),
    (ENTERING, FENCED, {}, 'fenced phase requires a complete installation identity'),
    (FENCED, VERIFYING, {}, 'verifying phase requires a selected installation identity'),
    (FENCED, CUTOVER, {'installation_identity': installation_identity()},
     'installation identity is not accepted for this phase transition'),
    (FENCED, CUTOVER, {'verification_sha256': 'c' * 64}, 'verification evidence is not accepted for this phase transition'),
    (VERIFYING, REOPENING, {}, 'reopening requires exact verification evidence'),
    (VERIFYING, REOPENING, {'verification_sha256': 'C' * 64}, 'reopening requires exact verification evidence'),
])
def test_each_phase_takes_its_own_evidence(run, phase, target, evidence, refusal):
    run.begin()
    stored = run.store(phase=phase.value)
    with refused(refusal):
        run.move(target, **evidence)
    assert read_maintenance_manifest() == stored


def test_only_an_adopted_recovery_resumes(run):
    run.begin()
    run.store(recovery_lineage=[run.adopted()])
    with refused('maintenance operation is not awaiting recovery'):
        run.resume(installation_identity=installation_identity())
    run.store(phase='recovery_required', recovery_lineage=[])
    with refused('maintenance recovery has no adopted coordinator'):
        run.resume(installation_identity=installation_identity())


# Taking over

@pytest.fixture
def decide(run, monkeypatch):
    """Make a decision for the running operation that is right except for the given changes.

    Adjudication mints no such decision. Nothing looks at its seal or its evidence here, so the rules behind those
    checks have to hold alone.
    """
    monkeypatch.setattr(decisions, 'MaintenanceRecoveryDecision', SimpleNamespace)
    monkeypatch.setattr(decisions.hmac, 'compare_digest', lambda *_seals: True)
    monkeypatch.setattr(decisions, 'validate_recovery_decision', lambda *_args, **_kwargs: None)

    def make(**changes):
        record = read_maintenance_manifest()
        return SimpleNamespace(**{
            '_token': decisions._DECISION_TOKEN, '_seal': '', 'kind': SELECT, 'operation_type': run.intent.operation,
            'expected_intent_hash': run.intent.intent_hash, 'expected_correlation_id': run.intent.correlation_id,
            'expected_manifest_hash': record.manifest_hash, 'operation_journal_kind': record.operation_journal_kind,
            'operation_journal_id': record.operation_journal_id, 'disposition': BACK, 'resume_phase': VERIFYING,
            'evidence_sha256': 'e' * 64, 'expected_identity_sha256': None, 'operation_verification_sha256': None,
            'reason': 'test', **changes})

    return make


def adopt(run, decision):
    return records.adopt_maintenance_manifest(lease=run.lease, decision=decision)


@pytest.mark.parametrize(('changes', 'refusal'), [
    ({'kind': RecoveryDecisionKind.CLEAR_INTENT_ONLY}, 'maintenance recovery decision does not authorize adoption'),
    ({'disposition': ROLLBACK}, 'recovery disposition is invalid'),
    ({'disposition': CLEAR}, 'recovery disposition does not authorize the requested resume phase'),
    ({'resume_phase': CUTOVER}, 'recovery disposition does not authorize the requested resume phase'),
    ({'resume_phase': BACK}, 'recovery disposition does not authorize the requested resume phase'),
    ({'disposition': FORWARD, 'resume_phase': ROLLBACK}, 'recovery disposition does not authorize the requested resume phase'),
    ({'evidence_sha256': 'E' * 64}, 'recovery evidence hash is invalid'),
    ({'disposition': FORWARD}, 'roll-forward recovery requires a frozen identity'),
])
def test_a_takeover_needs_a_decision_that_allows_it(run, decide, changes, refusal):
    stored = run.begin()
    with refused(refusal):
        adopt(run, decide(**changes))
    assert read_maintenance_manifest() == stored


def test_a_takeover_needs_a_lease_for_the_same_operation(run, decide):
    run.begin()
    run.store(operation=OTHER_OPERATION, operation_type=OTHER_OPERATION)
    with refused('recovery lease operation does not match the manifest'):
        adopt(run, decide())


@pytest.mark.parametrize(('kind', 'disposition', 'resume_phase'), [
    (SELECT, BACK, VERIFYING), (SELECT, FORWARD, VERIFYING), (JOURNAL, BACK, ROLLBACK), (JOURNAL, FORWARD, CUTOVER),
    (JOURNAL, BACK, REOPENING), (JOURNAL, FORWARD, REOPENING)])
def test_a_takeover_is_recorded_once_with_where_it_goes_on(run, decide, kind, disposition, resume_phase):
    run.begin()
    run.move(FENCED, installation_identity=installation_identity())
    run.store(phase='recovery_required', recovery_lineage=[run.adopted(correlation_id='f' * 32)])
    decision = decide(kind=kind, disposition=disposition, resume_phase=resume_phase)
    adopted = adopt(run, decision)
    assert [entry.sequence for entry in adopted.recovery_lineage] == [1, 2]
    last = adopted.recovery_lineage[-1]
    assert (last.prior_phase, last.disposition, last.resume_phase) == (RECOVERY_REQUIRED, disposition, resume_phase)
    assert adopt(run, decision) == adopted == read_maintenance_manifest()


@pytest.mark.parametrize('changes', [
    {'kind': RecoveryDecisionKind.CLEAR_INTENT_ONLY}, {'operation_type': OTHER_OPERATION}, {'expected_intent_hash': '0' * 64},
    {'expected_correlation_id': 'f' * 32}, {'operation_journal_kind': 'another'}, {'operation_journal_id': 'another'},
    {'disposition': FORWARD}, {'resume_phase': ROLLBACK}, {'evidence_sha256': '0' * 64},
    {'adopter_pid': 1}, {'adopter_start_identity': 'another start'},
], ids=lambda changes: next(iter(changes)))
def test_one_lease_cannot_take_over_in_two_ways(run, decide, changes):
    run.begin()
    recorded = {name: value for name, value in changes.items() if name.startswith('adopter')}
    stored = run.store(phase='recovery_required', recovery_lineage=[run.adopted(**recorded)])
    decision = decide(**{name: value for name, value in changes.items() if name not in recorded})
    with refused('recovery lease conflicts with its recorded adoption'):
        adopt(run, decision)
    assert read_maintenance_manifest() == stored


def test_a_decision_that_adjudication_did_not_make_never_counts(run):
    """Not even when this lease took over in the very same way before."""
    run.begin()
    record = run.store(phase='recovery_required', recovery_lineage=[run.adopted()])
    forged = SimpleNamespace(
        kind=SELECT, operation_type=run.intent.operation, expected_intent_hash=run.intent.intent_hash,
        expected_correlation_id=run.intent.correlation_id, operation_journal_kind=record.operation_journal_kind,
        operation_journal_id=record.operation_journal_id, disposition=BACK, resume_phase=VERIFYING, evidence_sha256='e' * 64)
    with refused('maintenance recovery decision is not runtime-minted'):
        adopt(run, forged)


# Ending

def copy_of(path):
    return path.with_name(path.name + '.copy')


@pytest.fixture
def flushed(monkeypatch):
    """The records whose folder was flushed after they were taken away, in order."""
    names = []
    monkeypatch.setattr(records, 'sync_parent', lambda path: names.append(path.name))
    return names


def reopening(run):
    run.begin()
    return run.store(phase='reopening', reopen_verification_sha256='c' * 64)


@pytest.mark.parametrize(('changes', 'options', 'refusal'), [
    ({'phase': 'verifying'}, {}, 'maintenance operation has not reached reopening'),
    ({'reopen_verification_sha256': None}, {}, 'maintenance reopening has no verification evidence'),
    ({}, {'expected_intent_hash': '0' * 64}, 'maintenance intent hash mismatch'),
])
def test_only_a_verified_operation_completes(run, changes, options, refusal):
    reopening(run)
    stored = run.store(**changes)
    with refused(refusal):
        run.end(records.complete_maintenance_reopen, **options)
    assert read_maintenance_manifest() == stored and read_maintenance_intent() == run.intent


@pytest.mark.parametrize('copy_is_there', [True, False])
def test_a_completed_record_moves_to_its_proof_before_starts_are_allowed(run, flushed, tmp_path, copy_is_there):
    stored, manifest, proof = reopening(run), maintenance_manifest_path(), tmp_path / 'proof.json'
    if not copy_is_there:
        copy_of(manifest).unlink()
    assert run.end(records.complete_maintenance_reopen, completed_path=proof) is True
    assert read_maintenance_manifest(proof) == stored
    assert not any(path.exists() for path in (manifest, copy_of(manifest), maintenance_intent_path()))
    assert flushed == ['proof.json', manifest.name, maintenance_intent_path().name]


def test_a_proof_never_replaces_another(run, tmp_path):
    stored, proof = reopening(run), tmp_path / 'proof.json'
    proof.write_text('another proof', 'utf-8')
    with refused('completed maintenance record already exists'):
        run.end(records.complete_maintenance_reopen, completed_path=proof)
    assert proof.read_text('utf-8') == 'another proof' and read_maintenance_manifest() == stored


@pytest.mark.parametrize('changes', [
    {'frozen_identity': installation_identity().as_dict()}, {'selected_identity': installation_identity().as_dict()},
    {'reopen_verification_sha256': 'c' * 64}, {'recovery_lineage': [{}]}], ids=lambda changes: next(iter(changes)))
def test_an_entry_that_holds_any_evidence_cannot_be_aborted(run, changes):
    run.begin()
    run.store(**({'recovery_lineage': [run.adopted()]} if 'recovery_lineage' in changes else changes))
    with refused('maintenance entry already contains operation or recovery evidence'):
        run.end(records.abort_maintenance_entry)


def test_an_entry_is_aborted_for_its_own_intent_only(run):
    run.begin()
    with refused('maintenance intent hash mismatch'):
        run.end(records.abort_maintenance_entry, expected_intent_hash='0' * 64)


def clear(run):
    """Clear what a dead process left before it stored a record."""
    decision = decision_for(run.intent)
    return lambda: records.clear_intent_only_recovery(lease=run.lease, decision=decision)


def abort_recovery(run):
    """Clear what a dead process left before its operation began."""
    run.begin()
    decision = decision_for(run.intent)
    return lambda: records.abort_provisional_maintenance_recovery(lease=run.lease, decision=decision)


def abort(run):
    run.begin()
    return lambda: run.end(records.abort_maintenance_entry)


def complete(run):
    reopening(run)
    return lambda: run.end(records.complete_maintenance_reopen)


# Each ending with how its failures name a record, and what they say came before.
ENDINGS = {
    abort: ('provisional maintenance ', 'abort'), abort_recovery: ('provisional maintenance ', 'recovery'),
    complete: ('maintenance ', 'reopening'), clear: ('maintenance ', 'recovery removal')}
PATHS = {'manifest': maintenance_manifest_path, 'intent': maintenance_intent_path}


def taken_away(ending):
    """The records that an ending removes, in order. The intent goes last: while it is there, nothing starts."""
    return ['intent'] if ending is clear else ['manifest', 'intent']


def name_of(value):
    return value if isinstance(value, str) else value.__name__


@pytest.mark.parametrize('ending', ENDINGS, ids=name_of)
def test_an_ending_takes_the_record_away_before_starts_are_allowed(run, flushed, ending):
    end, paths = ending(run), [PATHS[record]() for record in taken_away(ending)]
    assert end() is True
    assert not any(item.exists() for path in paths for item in (path, copy_of(path)))
    assert flushed == [path.name for path in paths]


@pytest.mark.parametrize(('ending', 'record'), [(e, record) for e in ENDINGS for record in taken_away(e)], ids=name_of)
def test_a_record_that_cannot_be_removed_is_reported_with_its_cause(run, monkeypatch, ending, record):
    end, stays = ending(run), PATHS[record]()

    def in_use(path, **options):
        if path == stays:
            raise PermissionError(13, 'in use')
        remove_file(path, **options)

    monkeypatch.setattr('daecore.daemon.maintenance.intent.remove_file', in_use)
    with pytest.raises(MaintenanceManifestError, match=f'^cannot remove {ENDINGS[ending][0]}{record}: ') as failed:
        end()
    assert isinstance(failed.value.__cause__, PermissionError) and maintenance_intent_path().exists()


@pytest.mark.parametrize('ending', ENDINGS, ids=name_of)
def test_a_record_that_still_reads_after_its_removal_is_reported(run, monkeypatch, ending):
    end, (label, after) = ending(run), ENDINGS[ending]
    monkeypatch.setattr('daecore.daemon.maintenance.intent.remove_file', lambda _path, **_options: None)
    with refused(f'{label}{taken_away(ending)[0]} remained after {after}', MaintenanceManifestIntegrityError):
        end()
    assert maintenance_intent_path().exists()


def test_a_recovery_clears_only_what_its_decision_was_made_for(run, monkeypatch):
    run.begin()
    provisional = decision_for(run.intent)
    with refused('maintenance recovery decision does not authorize intent removal'):
        records.clear_intent_only_recovery(lease=run.lease, decision=provisional)
    run.store(daemon_was_running=False)
    with refused('maintenance recovery decision is stale for the operation manifest'):
        records.abort_provisional_maintenance_recovery(lease=run.lease, decision=provisional)
    run.move(FENCED, installation_identity=installation_identity())
    with refused('maintenance recovery decision does not authorize entry abort'):
        records.abort_provisional_maintenance_recovery(lease=run.lease, decision=adjudicated(monkeypatch, run.intent))


@pytest.mark.parametrize(('ending', 'refusal'), [
    (clear, 'recovery lease operation does not match the maintenance intent'),
    (abort_recovery, 'recovery lease operation does not match the manifest')], ids=name_of)
def test_a_recovery_needs_a_lease_for_the_same_operation(run, ending, refusal):
    end = ending(run)
    run.lease.release()
    run.lease = maintenance_lease(OTHER_OPERATION)
    with refused(refusal):
        end()
    assert maintenance_intent_path().exists()
