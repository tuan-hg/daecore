"""Encrypted erasure authority: exact incarnations and rollback fencing."""
from __future__ import annotations

import os
import shutil
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from daecore_core.sqlcipher.dbapi2 import IntegrityError

from daecore.memory.canonical.erasure_ledger import (
    ERASURE_LEDGER_SCHEMA_VERSION,
    ErasureAuthority,
    ErasureAuthorityError,
    ErasureRequest,
    ErasureTarget,
    LedgerReader,
    erasure_admission,
    erasure_ledger_path,
    identity_fingerprint,
    marker_fingerprint,
    validate_existing_erasure_authority,
)
from tests._helpers.erasure import full_ledger_checks, seal_erasure
from tests._helpers.evidence_ids import mem_ref

_MASTER = b'k' * 32
_NOW = datetime(2026, 8, 29, 12, tzinfo=UTC)


def test_forget_offers_follow_the_deadline_then_the_request_id(tmp_path):
    with _write_authority(), ErasureAuthority.open(tmp_path, master_key=_MASTER, create=True) as ledger:
        for digit, hours in [('1', 1), ('4', 0), ('2', 0)]:
            created = _NOW + timedelta(hours=hours)
            request = ErasureRequest('fg_' + digit * 32, 'all', None, 1, 1, 0, 0, 0, 'pending',
                                     created, created + timedelta(days=1))
            ledger.create_request(request, [_target(digit, digit)])
        assert [offer.request.request_id for offer in ledger.execution_offers()] == [
            'fg_' + digit * 32 for digit in ['2', '4', '1']
        ]


@pytest.mark.parametrize('difference', ['approval', 'home', 'key', 'deadline', 'request', 'target', 'incarnation'])
def test_early_execution_requires_approval_of_this_exact_request(tmp_path, difference):
    from dataclasses import replace

    now = datetime.now(UTC)
    request_id = 'fg_' + 'a' * 32
    created = now - timedelta(minutes=5)
    request = ErasureRequest(request_id, 'all', None, 1, 1, 0, 0, 0, 'pending', created, created + timedelta(days=1))
    home = tmp_path / 'left'
    with _write_authority(), ErasureAuthority.open(home, master_key=_MASTER, create=True) as ledger:
        ledger.create_request(request, [_target('original', 'a')])
        offer, = ledger.execution_offers()
        approval = offer.confirm(lambda r: difference != 'approval')
        if difference == 'approval':
            with pytest.raises(ErasureAuthorityError, match='deadline'):
                ledger.begin_execution(request_id, at=now, approval=approval)
            with pytest.raises(ErasureAuthorityError, match='requires confirmation'):
                ledger.begin_execution(request_id, at=now, approval=SimpleNamespace(offer=offer, at=now))
            assert ledger.request(request_id) == request and ledger.generation() == 0
            return
        # Construct competing observations through a second ledger. Reusing the same
        # path in the other cases isolates the individual facts in the binding.
    if difference != 'home':
        home.rename(tmp_path / 'original')
    else:
        home = tmp_path / 'right'
    if difference == 'deadline':
        request = replace(request, created_at=created - timedelta(seconds=1),
                          execute_after=request.execute_after - timedelta(seconds=1))
    if difference == 'request':
        request = replace(request, request_id='fg_' + 'b' * 32)
    target = _target('another' if difference == 'target' else 'original', 'b' if difference == 'incarnation' else 'a')
    key = b'z' * 32 if difference == 'key' else _MASTER
    with _write_authority(), ErasureAuthority.open(home, master_key=key, create=True) as ledger:
        ledger.create_request(request, [target])
        with pytest.raises(ErasureAuthorityError, match='changed after approval'):
            ledger.begin_execution(request.request_id, at=datetime.now(UTC), approval=approval)
        assert ledger.request(request.request_id) == request and ledger.generation() == 0


@pytest.mark.parametrize('corrupt', ['missing', 'before creation', 'after start', 'ordinary'])
def test_reopen_checks_the_entire_early_approval_interval(tmp_path, corrupt):
    from contextlib import closing

    from daecore.security.key_material import derive_erasure_ledger_key
    from daecore.storage.database import open_encrypted_db

    now = datetime.now(UTC)
    created = now - timedelta(hours=1)
    due = created + timedelta(days=1)
    request = ErasureRequest('fg_' + 'a' * 32, 'all', None, 1, 1, 0, 0, 0, 'pending', created, due)
    with _write_authority(), ErasureAuthority.open(tmp_path, master_key=_MASTER, create=True) as ledger:
        ledger.create_request(request, [_target('memory', 'b')])
        offer, = ledger.execution_offers()
        approval = offer.confirm(lambda _: True)
        started, _ = ledger.begin_execution(request.request_id, at=datetime.now(UTC), approval=approval)
    path = erasure_ledger_path(tmp_path)
    with closing(open_encrypted_db(path, derive_erasure_ledger_key(_MASTER))) as connection:
        if corrupt == 'ordinary':
            connection.execute('UPDATE erasure_requests SET started_at=?', (due.isoformat(),))
        else:
            bad = {'missing': None, 'before creation': (created - timedelta(seconds=1)).isoformat(),
                   'after start': (started.started_at + timedelta(seconds=1)).isoformat()}[corrupt]
            connection.execute('UPDATE erasure_requests SET early_approved_at=?', (bad,))
        connection.commit()
    with pytest.raises(ErasureAuthorityError, match='fixed deadline|early approval time'):
        ErasureAuthority.open(tmp_path, master_key=_MASTER, read_only=True)


@pytest.mark.parametrize('status', ['pending', 'undone'])
def test_unstarted_request_cannot_hold_an_early_approval(tmp_path, status):
    from contextlib import closing

    from daecore.security.key_material import derive_erasure_ledger_key
    from daecore.storage.database import open_encrypted_db

    request = ErasureRequest('fg_' + 'a' * 32, 'all', None, 1, 1, 0, 0, 0, 'pending', _NOW, _NOW + timedelta(days=1))
    with _write_authority(), ErasureAuthority.open(tmp_path, master_key=_MASTER, create=True) as ledger:
        ledger.create_request(request, [_target('memory', 'b')])
        if status == 'undone':
            ledger.undo_request(request.request_id, at=_NOW)
    with closing(open_encrypted_db(erasure_ledger_path(tmp_path), derive_erasure_ledger_key(_MASTER))) as conn:
        with pytest.raises(IntegrityError):
            conn.execute('UPDATE erasure_requests SET early_approved_at=?', (_NOW.isoformat(),))
        conn.rollback()
        conn.execute('PRAGMA ignore_check_constraints=ON')
        conn.execute('UPDATE erasure_requests SET early_approved_at=?', (_NOW.isoformat(),))
        conn.commit()
    with pytest.raises(ErasureAuthorityError):
        ErasureAuthority.open(tmp_path, master_key=_MASTER, read_only=True)


def test_a_request_that_becomes_due_after_approval_keeps_an_ordinary_receipt(tmp_path):
    created = datetime.now(UTC) - timedelta(hours=23)
    due = created + timedelta(hours=24)
    request = ErasureRequest('fg_' + 'a' * 32, 'all', None, 1, 1, 0, 0, 0, 'pending', created, due)
    with _write_authority(), ErasureAuthority.open(tmp_path, master_key=_MASTER, create=True) as ledger:
        ledger.create_request(request, [_target('due', 'a')])
        offer, = ledger.execution_offers()
        approval = offer.confirm(lambda _: True)
        assert approval.at < due
        with pytest.raises(ErasureAuthorityError, match='early approval time'):
            ledger.begin_execution(request.request_id, at=approval.at - timedelta(seconds=1), approval=approval)
        assert ledger.request(request.request_id) == request and ledger.marker_count() == 0
        receipt, _ = ledger.begin_execution(request.request_id, at=due, approval=approval)
        assert receipt.early_approved_at is None and receipt.started_at == due
    with ErasureAuthority.open(tmp_path, master_key=_MASTER, read_only=True) as reader:
        assert reader.request(request.request_id) == receipt


def test_completion_clock_rollback_cannot_corrupt_the_durable_request(tmp_path):
    target = _target('clock rollback', 'a')
    request_id = 'fg_' + 'f' * 32
    due = _NOW + timedelta(hours=24)
    request = ErasureRequest(request_id, 'all', None, 1, 1, 0, 0, 0, 'pending', _NOW, due)
    home = tmp_path / 'home'
    with _write_authority():
        with ErasureAuthority.open(home, master_key=_MASTER, create=True) as authority:
            authority.create_request(request, [target])
            authority.begin_execution(request_id, at=due)
            with pytest.raises(ErasureAuthorityError, match='completion precedes execution'):
                authority.complete_request(request_id, at=due - timedelta(seconds=1))
            assert authority.request(request_id).status == 'executing'
            assert authority.targets(request_id) == (target,)
        with ErasureAuthority.open(home, master_key=_MASTER) as reopened:
            assert reopened.complete_request(request_id, at=due + timedelta(seconds=1)).status == 'completed'


@pytest.mark.parametrize('early', [False, True])
def test_failed_marker_write_rolls_back_execution_and_can_retry(tmp_path, early):
    target = _target('partial execution', 'a')
    request_id = 'fg_' + 'a' * 32
    created = datetime.now(UTC) - timedelta(minutes=5) if early else _NOW
    due = created + timedelta(hours=24)
    request = ErasureRequest(request_id, 'all', None, 1, 1, 0, 0, 0, 'pending', created, due)
    with _write_authority():
        with ErasureAuthority.open(tmp_path, master_key=_MASTER, create=True) as authority:
            authority.create_request(request, [target])
            offer, = authority.execution_offers()
            approval = offer.confirm(lambda _: early)
            start = datetime.now(UTC) if early else due
            # Fail after the exact-incarnation insert, using the real database.
            authority._conn.execute(
                'CREATE TEMP TRIGGER reject_identity BEFORE INSERT ON erasure_markers '
                "WHEN NEW.marker_kind = 'identity' "
                "BEGIN SELECT RAISE(ABORT, 'injected identity write failure'); END"
            )
            with pytest.raises(IntegrityError, match='injected identity write failure'):
                authority.begin_execution(request_id, at=start, approval=approval)
            assert authority.request(request_id) == request
            assert authority.targets(request_id) == (target,)
            assert authority.generation() == authority.marker_count() == 0
            assert authority.markers() == {}
        with ErasureAuthority.open(tmp_path, master_key=_MASTER) as reopened:
            started, targets = reopened.begin_execution(request_id, at=start, approval=approval)
            assert started.status == 'executing' and started.generation == 1
            assert started.early_approved_at == (approval.at if early else None)
            assert targets == (target,)
            assert reopened.marker_count() == 2
            reopened.complete_request(request_id, at=due)


def test_failed_import_rolls_back_families_markers_and_generation(tmp_path):
    source, destination = tmp_path / 'source', tmp_path / 'destination'
    target = _target('partial import', 'b')
    _mark(source, target)
    with ErasureAuthority.open(source, master_key=_MASTER, read_only=True) as sender:
        incoming = sender.exclusions()
    with _write_authority():
        with ErasureAuthority.open(destination, master_key=b'd' * 32, create=True) as receiver:
            before = receiver.exclusions().inventory()
            receiver._conn.execute(
                'CREATE TEMP TRIGGER reject_route BEFORE INSERT ON erasure_successions '
                "BEGIN SELECT RAISE(ABORT, 'injected route write failure'); END"
            )
            with pytest.raises(IntegrityError, match='injected route write failure'):
                receiver.import_exclusions(incoming)
            assert receiver.generation() == receiver.marker_count() == 0
            assert receiver.exclusions().inventory() == before
        with ErasureAuthority.open(destination, master_key=b'd' * 32) as reopened:
            assert reopened.import_exclusions(incoming) == 1
            assert reopened.exclusions().inventory() == incoming.inventory()
        snapshot = erasure_admission(destination, generation_floor=1, master_key=b'd' * 32)
        assert snapshot.is_refused(target.record_id, target.incarnation_id)


@contextmanager
def _write_authority():
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    with operation_scope(
        'daecore.background.due_forget_sweep',
        initiator=Initiator.SCHEDULER,
    ):
        yield


def _target(label: str, incarnation: str) -> ErasureTarget:
    return ErasureTarget(mem_ref(label), incarnation * 64)


def _mark(home, *targets: ErasureTarget) -> int:
    request_id = 'fg_' + targets[0].incarnation_id[:32]
    with _write_authority():
        with ErasureAuthority.open(home, master_key=_MASTER, create=True) as authority:
            return seal_erasure(
                authority,
                targets,
                request_id=request_id,
                at=_NOW,
            )


def test_absent_ledger_is_empty_only_at_generation_zero(tmp_path):
    assert ERASURE_LEDGER_SCHEMA_VERSION == 8
    home = tmp_path / 'home'
    home.mkdir()
    snapshot = erasure_admission(home, generation_floor=0, master_key=_MASTER)
    assert snapshot.generation == 0

    with pytest.raises(ErasureAuthorityError, match='ledger .* missing'):
        erasure_admission(home, generation_floor=1, master_key=_MASTER)


def test_open_checks_one_snapshot_while_another_connection_undoes(tmp_path, monkeypatch):
    from daecore.storage import database

    with _write_authority(), ErasureAuthority.open(tmp_path, master_key=_MASTER, create=True) as writer:
        request = ErasureRequest('fg_' + '1' * 32, 'all', None, 1, 1, 0, 0, 0, 'pending', _NOW, _NOW + timedelta(hours=24))
        writer.create_request(request, [_target('concurrent undo', '2')])
        fired = []
        open_database = database.open_encrypted_db

        def opened(*args, **kwargs):
            connection = open_database(*args, **kwargs)

            def trace(sql):
                if not fired and 'SELECT COUNT(*) FROM erasure_request_items AS item' in sql:
                    fired.append(True)
                    writer.undo_request(request.request_id, at=_NOW)

            connection.set_trace_callback(trace)
            return connection

        monkeypatch.setattr(database, 'open_encrypted_db', opened)
        with ErasureAuthority.open(tmp_path, master_key=_MASTER, read_only=True) as reader:
            assert fired
            assert reader.request(request.request_id).status == 'undone'


@pytest.fixture
def full_checks(monkeypatch):
    return full_ledger_checks(monkeypatch)


def _pending(digit: str) -> ErasureRequest:
    return ErasureRequest('fg_' + digit * 32, 'all', None, 1, 1, 0, 0, 0, 'pending', _NOW, _NOW + timedelta(hours=24))


_KEY = SimpleNamespace()


@pytest.fixture
def ledger(monkeypatch):
    """One owner's reader, over ledgers sealed with the test key."""
    monkeypatch.setattr('daecore.security.key_material.resolve_master', lambda **_: SimpleNamespace(key=_MASTER))
    reader = LedgerReader()
    yield reader
    reader.close()


def test_an_open_reader_checks_the_ledger_in_full_only_after_a_change(tmp_path, ledger, full_checks):
    _mark(tmp_path, _target('forgotten', '1'))
    full_checks.clear()
    for _ in range(3):
        with ledger.read(tmp_path, key_config=_KEY) as authority:
            assert authority.generation() == 1
    assert len(full_checks) == 1
    # A new request leaves every sealed total alone, and the reader must still see it at once.
    with _write_authority(), ErasureAuthority.open(tmp_path, master_key=_MASTER, create=True) as writer:
        writer.create_request(_pending('2'), [_target('requested', '2')])
        full_checks.clear()
        with ledger.read(tmp_path, key_config=_KEY) as authority:
            assert [request.request_id for request in authority.requests()] == [_pending('2').request_id]
        assert len(full_checks) == 1


def test_an_open_reader_sees_every_one_of_many_rapid_changes(tmp_path, ledger, full_checks):
    """File times miss about half of such changes on Windows, so they cannot prove that nothing changed."""
    _mark(tmp_path, _target('forgotten', '1'))
    with _write_authority(), ErasureAuthority.open(tmp_path, master_key=_MASTER, create=True) as writer:
        writer.create_request(_pending('2'), [_target('requested', '2')])
        writer._conn.execute('PRAGMA synchronous=OFF')
        with ledger.read(tmp_path, key_config=_KEY):
            full_checks.clear()
        for number in range(60):
            writer.set_request_error(_pending('2').request_id, ValueError(str(number)))
            with ledger.read(tmp_path, key_config=_KEY) as authority:
                assert authority.request(_pending('2').request_id).last_error == writer.request(
                    _pending('2').request_id).last_error
        assert len(full_checks) == 60


def test_a_change_during_the_full_check_is_checked_by_the_next_read(tmp_path, ledger, monkeypatch):
    _mark(tmp_path, _target('forgotten', '1'))
    with _write_authority(), ErasureAuthority.open(tmp_path, master_key=_MASTER, create=True) as writer:
        full_checks = full_ledger_checks(
            monkeypatch, during=lambda: writer.create_request(_pending('2'), [_target('requested', '2')]))
        met = []
        for _ in range(3):
            with ledger.read(tmp_path, key_config=_KEY) as authority:
                met.append((len(authority.requests()), len(full_checks)))
        assert met == [(0, 1), (1, 2), (1, 2)]


def test_an_open_reader_refuses_a_ledger_damaged_after_it_was_checked(tmp_path, ledger):
    _mark(tmp_path, _target('forgotten', '1'))
    with ledger.read(tmp_path, key_config=_KEY):
        pass
    with _write_authority(), ErasureAuthority.open(tmp_path, master_key=_MASTER, create=True) as writer:
        # The totals and the generation still agree. Only the full check reads this column.
        writer._conn.execute("UPDATE erasure_markers SET committed_at = '2026-08-29 12:00'")
        writer._conn.commit()
    for _ in range(2):
        with pytest.raises(ErasureAuthorityError), ledger.read(tmp_path, key_config=_KEY):
            pass


def test_an_open_reader_never_serves_a_replaced_ledger(tmp_path, ledger):
    home, other = tmp_path / 'home', tmp_path / 'other'
    for root, count in ((home, 1), (other, 2)):
        root.mkdir()
        for number in range(count):
            _mark(root, _target(f'forgotten {number}', str(number + 1)))
    with ledger.read(home, key_config=_KEY) as authority:
        assert authority.generation() == 1
    if os.name == 'nt':
        # Windows keeps an open file in place, so nothing can replace it under the reader.
        with pytest.raises(PermissionError):
            os.replace(erasure_ledger_path(other), erasure_ledger_path(home))
        ledger.close()
    os.replace(erasure_ledger_path(other), erasure_ledger_path(home))
    with ledger.read(home, key_config=_KEY) as authority:
        assert authority.generation() == 2


def test_calls_read_the_ledger_side_by_side_within_their_own_time(tmp_path, ledger):
    from daecore.request_deadline import ReadBudgetExceeded, read_budget

    _mark(tmp_path, _target('forgotten', '1'))
    with ledger.read(tmp_path, key_config=_KEY) as one, ledger.read(tmp_path, key_config=_KEY) as other:
        assert one.generation() == other.generation() == 1
    with pytest.raises(ReadBudgetExceeded), read_budget(within=0), ledger.read(tmp_path, key_config=_KEY):
        pass
    with ledger.read(tmp_path, key_config=_KEY) as authority:
        assert authority.generation() == 1


def test_a_writer_empties_the_log_while_a_reader_stays_open(tmp_path, ledger):
    """The log would otherwise keep the targets of a finished forget until the service stops."""
    _mark(tmp_path, _target('forgotten', '1'))
    with ledger.read(tmp_path, key_config=_KEY):
        pass
    _mark(tmp_path, _target('forgotten later', '2'))
    log = tmp_path / 'erasure.enc-wal'
    assert not log.exists() or log.stat().st_size == 0
    with ledger.read(tmp_path, key_config=_KEY) as authority:
        assert authority.generation() == 2


def test_a_closed_owner_still_answers_but_holds_no_file(tmp_path, ledger, full_checks):
    _mark(tmp_path, _target('forgotten', '1'))
    with ledger.read(tmp_path, key_config=_KEY):
        pass
    ledger.close()
    full_checks.clear()
    for _ in range(2):
        with ledger.read(tmp_path, key_config=_KEY) as authority:
            assert authority.generation() == 1
    assert len(full_checks) == 2
    for name in ('erasure.enc', 'erasure.enc-wal', 'erasure.enc-shm'):
        (tmp_path / name).unlink(missing_ok=True)  # Windows refuses to delete a file that is still open.
    with ledger.read(tmp_path, key_config=_KEY) as authority:
        assert not authority.ledger_exists


def test_marker_fences_one_incarnation_not_a_later_recreation(tmp_path):
    home = tmp_path / 'home'
    home.mkdir()
    historical = _target('same content', '1')
    _mark(home, historical)

    snapshot = erasure_admission(home, generation_floor=1, master_key=_MASTER)
    assert snapshot.is_refused(
        historical.record_id, historical.incarnation_id,
    )
    assert not snapshot.is_refused(historical.record_id, '2' * 64)
    assert snapshot.is_refused(historical.record_id, None)


def test_completed_historical_exclusions_survive_different_installation_keys(tmp_path):
    from dataclasses import replace

    from daecore.memory.records.exclusions import Exclusions

    source, destination = tmp_path / 'source', tmp_path / 'destination'
    forgotten = _target('historical completed forget', 'a')
    _mark(source, forgotten)
    with ErasureAuthority.open(source, master_key=_MASTER, read_only=True) as authority:
        # Completion intentionally removed raw target IDs. The independently
        # derived comparison authority still proves both matching rules.
        assert not authority.targets('fg_' + 'a' * 32)
        current = authority.exclusions()
        # Historical conversion cannot derive portable commitments after the
        # original raw pairs have gone. Exercise keyed comparison without one.
        exported = Exclusions(current.families, (replace(proof, instance=None) for proof in current.proofs.values()))
    with _write_authority(), ErasureAuthority.open(destination, master_key=b'd' * 32, create=True) as receiver:
        assert receiver.import_exclusions(exported) == 1
        assert receiver.import_exclusions(exported) == 1
        assert receiver.marker_count() == 2
    snapshot = erasure_admission(destination, generation_floor=1, master_key=b'd' * 32)
    assert snapshot.is_refused(forgotten.record_id, forgotten.incarnation_id)
    assert not snapshot.is_refused(forgotten.record_id, 'b' * 64)
    assert snapshot.is_identity_refused(forgotten.record_id)
    with ErasureAuthority.open(destination, master_key=b'd' * 32, read_only=True) as receiver:
        assert receiver.exclusions().proofs == exported.proofs


def test_imported_exclusion_conflict_changes_neither_generation_nor_markers(tmp_path):
    from dataclasses import replace

    from daecore.memory.records.exclusions import Exclusions

    _mark(tmp_path, _target('immutable decision', 'a'))
    with _write_authority(), ErasureAuthority.open(tmp_path, master_key=_MASTER) as authority:
        before = authority.exclusions()
        altered = Exclusions(before.families, (replace(proof, request_id='fg_' + 'f' * 32)
                                               for proof in before.proofs.values()))
        with pytest.raises(ValueError, match='conflicting exclusion decision'):
            authority.import_exclusions(altered)
        assert authority.generation() == 1
        assert authority.exclusions().proofs == before.proofs


def test_imported_request_ids_are_scoped_to_their_comparison_family(tmp_path):
    request_id = 'fg_' + 'a' * 32
    with _write_authority():
        with ErasureAuthority.open(tmp_path / 'sender', master_key=b's' * 32, create=True) as sender:
            seal_erasure(sender, [_target('sender decision', '1')], request_id=request_id, at=_NOW)
            incoming = sender.exclusions()
        with ErasureAuthority.open(tmp_path / 'receiver', master_key=_MASTER, create=True) as receiver:
            seal_erasure(receiver, [_target('receiver decision', '2')], request_id=request_id, at=_NOW)
            preview = receiver.preview_exclusions(incoming)
            assert len(preview.proofs) == 4 and len(preview.families) == 2
            assert receiver.import_exclusions(incoming) == 2
            assert receiver.exclusions().inventory() == preview.inventory()
        with ErasureAuthority.open(tmp_path / 'receiver', master_key=_MASTER, read_only=True) as receiver:
            assert receiver.marker_count() == 4
            assert receiver.request(request_id).status == 'completed'


def test_persisted_routes_keep_opaque_dependencies_across_successive_devices(tmp_path):
    from daecore.memory.records.succession import UNAVAILABLE_SUCCESSION, SuccessionEndpoint

    a, b, c, d = (_target('route ' + letter, letter) for letter in 'abcd')
    snapshots = []
    with _write_authority():
        for ordinal, (subject, successor) in enumerate(((a, b), (b, c), (b, d))):
            with ErasureAuthority.open(tmp_path / f'sender-{ordinal}', master_key=bytes([ordinal + 1]) * 32,
                                       create=True) as sender:
                seal_erasure(sender, [subject], request_id='fg_' + str(ordinal + 1) * 32, at=_NOW,
                              successions={subject.record_id: SuccessionEndpoint('successor', successor.record_id,
                                                                               successor.incarnation_id)})
                snapshots.append(sender.exclusions())
        for ordinal, incoming in enumerate(snapshots):
            with ErasureAuthority.open(tmp_path / 'receiver', master_key=_MASTER, create=True) as receiver:
                receiver.import_exclusions(incoming)
            with ErasureAuthority.open(tmp_path / 'receiver', master_key=_MASTER, read_only=True) as receiver:
                if ordinal == 1:
                    assert receiver.successions_for([a])[a.record_id] == SuccessionEndpoint('successor', c.record_id,
                                                                                          c.incarnation_id)
                    # The dependency survives, but its erased raw identity does not.
                    assert b.record_id not in str([proof.to_dict() for proof in receiver.exclusions().proofs.values()])
                    assert b.incarnation_id not in str([proof.to_dict() for proof in receiver.exclusions().proofs.values()])
                elif ordinal == 2:
                    assert receiver.successions_for([a, b]) == {a.record_id: UNAVAILABLE_SUCCESSION,
                                                               b.record_id: UNAVAILABLE_SUCCESSION}
        with ErasureAuthority.open(tmp_path / 'receiver', master_key=_MASTER) as receiver:
            receiver.import_exclusions(snapshots[0])
            assert receiver.successions_for([a])[a.record_id] == UNAVAILABLE_SUCCESSION


def test_ledger_bytes_do_not_expose_record_or_incarnation(tmp_path):
    home = tmp_path / 'home'
    home.mkdir()
    target = _target('private marker', '3')
    _mark(home, target)

    raw = erasure_ledger_path(home).read_bytes()
    assert target.record_id.encode() not in raw
    assert target.incarnation_id.encode() not in raw
    assert marker_fingerprint(
        _MASTER, target.record_id, target.incarnation_id,
    ).encode() not in raw


def test_generation_detects_same_count_ledger_rollback(tmp_path):
    home = tmp_path / 'home'
    home.mkdir()
    first = _target('re-erased content', '4')
    assert _mark(home, first) == 1
    old = tmp_path / 'generation-one.enc'
    shutil.copy2(erasure_ledger_path(home), old)

    second = ErasureTarget(first.record_id, '5' * 64)
    assert _mark(home, second) == 2
    shutil.copy2(old, erasure_ledger_path(home))

    with pytest.raises(ErasureAuthorityError, match='rolled back or replaced'):
        erasure_admission(home, generation_floor=2, master_key=_MASTER)


def test_exact_schema_rejects_a_trigger_even_when_rows_look_valid(tmp_path):
    home = tmp_path / 'home'
    home.mkdir()
    _mark(home, _target('trigger guard', '6'))
    with _write_authority():
        with ErasureAuthority.open(home, master_key=_MASTER) as authority:
            authority._conn.execute(
                'CREATE TRIGGER erase_markers AFTER INSERT ON erasure_markers '
                'BEGIN DELETE FROM erasure_markers; END'
            )
            authority._conn.commit()

    with pytest.raises(ErasureAuthorityError, match='triggers or views'):
        ErasureAuthority.open(home, master_key=_MASTER)


def test_declared_marker_count_detects_row_deletion(tmp_path):
    home = tmp_path / 'home'
    home.mkdir()
    _mark(home, _target('count guard', '7'))
    with _write_authority():
        with ErasureAuthority.open(home, master_key=_MASTER) as authority:
            authority._conn.execute('DELETE FROM erasure_markers')
            authority._conn.commit()

    with pytest.raises(ErasureAuthorityError, match='marker count'):
        ErasureAuthority.open(home, master_key=_MASTER)


def test_identity_marker_cannot_stand_in_for_the_exact_incarnation(tmp_path):
    """A coherent count cannot hide loss of the marker restore consults."""
    home = tmp_path / 'home'
    home.mkdir()
    target = _target('kind-specific count guard', 'e')
    _mark(home, target)
    with _write_authority():
        with ErasureAuthority.open(home, master_key=_MASTER) as authority:
            authority._conn.execute(
                'DELETE FROM erasure_markers WHERE fingerprint = ?',
                (marker_fingerprint(
                    _MASTER,
                    target.record_id,
                    target.incarnation_id,
                ),),
            )
            # Simulate a logically self-consistent repair that also adjusted
            # the aggregate counters. The retained request still proves which
            # kind every approved target had to seal.
            authority._conn.execute(
                "UPDATE erasure_meta SET value = '1' WHERE key = 'marker_count'"
            )
            authority._conn.execute(
                "UPDATE erasure_meta SET value = '0' "
                "WHERE key = 'incarnation_marker_count'"
            )
            authority._conn.commit()

    with pytest.raises(ErasureAuthorityError, match='exact-incarnation marker'):
        ErasureAuthority.open(home, master_key=_MASTER)


@pytest.mark.parametrize('previous', ['2', '7'])
def test_predecessor_schema_is_named_before_ddl_comparison(tmp_path, previous):
    home = tmp_path / 'home'
    home.mkdir()
    _mark(home, _target('schema cut', 'f'))
    with _write_authority():
        with ErasureAuthority.open(home, master_key=_MASTER) as authority:
            authority._conn.execute(
                "UPDATE erasure_meta SET value = ? WHERE key = 'schema_version'", (previous,)
            )
            authority._conn.commit()

    with pytest.raises(
        ErasureAuthorityError,
        match='schema version.*cannot be upgraded by this build',
    ):
        ErasureAuthority.open(home, master_key=_MASTER)


def test_update_compatibility_probe_skips_an_absent_ledger_without_a_key(
    tmp_path, monkeypatch,
):
    home = tmp_path / 'home'
    home.mkdir()
    config = SimpleNamespace(memory_root=home / 'memory')
    monkeypatch.setattr(
        'daecore.security.key_material.resolve_master',
        lambda **_kwargs: pytest.fail('an absent ledger must not resolve a key'),
    )

    assert validate_existing_erasure_authority(config) is None


def test_update_compatibility_probe_refuses_an_uninspectable_ledger_path(
    tmp_path, monkeypatch,
):
    home = tmp_path / 'home'
    home.mkdir()
    path = erasure_ledger_path(home)
    real_stat = type(path).stat

    def fail_for_ledger(candidate, *args, **kwargs):
        if candidate == path:
            raise OSError('access denied')
        return real_stat(candidate, *args, **kwargs)

    monkeypatch.setattr(type(path), 'stat', fail_for_ledger)

    with pytest.raises(
        ErasureAuthorityError,
        match='erasure ledger cannot be inspected.*access denied',
    ):
        validate_existing_erasure_authority(
            SimpleNamespace(memory_root=home / 'memory')
        )


def test_update_compatibility_probe_refuses_a_predecessor_ledger(
    tmp_path, monkeypatch,
):
    home = tmp_path / 'home'
    home.mkdir()
    _mark(home, _target('predecessor update guard', 'a'))
    with _write_authority():
        with ErasureAuthority.open(home, master_key=_MASTER) as authority:
            authority._conn.execute(
                "UPDATE erasure_meta SET value = '2' WHERE key = 'schema_version'"
            )
            authority._conn.commit()
    monkeypatch.setattr(
        'daecore.security.key_material.resolve_master',
        lambda **_kwargs: SimpleNamespace(key=_MASTER),
    )

    with pytest.raises(
        ErasureAuthorityError,
        match='schema version.*cannot be upgraded by this build',
    ):
        validate_existing_erasure_authority(
            SimpleNamespace(memory_root=home / 'memory')
        )


def test_active_requests_cannot_claim_the_same_incarnation(tmp_path):
    home = tmp_path / 'home'
    home.mkdir()
    target = _target('one irreversible owner', '8')

    def _request(request_id: str) -> ErasureRequest:
        return ErasureRequest(
            request_id=request_id,
            scope_kind='record',
            scope_label=target.record_id,
            record_count=1,
            direct_match_count=1,
            shared_origin_count=0,
            quarantined_count=0,
            unattributable_held_count=0,
            status='pending',
            created_at=_NOW,
            execute_after=_NOW + timedelta(hours=24),
        )

    with _write_authority():
        with ErasureAuthority.open(
            home, master_key=_MASTER, create=True,
        ) as authority:
            authority.create_request(_request('fg_' + '8' * 32), [target])
            with pytest.raises(ErasureAuthorityError, match='already owns'):
                authority.create_request(_request('fg_' + '9' * 32), [target])


def test_changed_deadline_is_rejected_when_the_ledger_reopens(tmp_path):
    home = tmp_path / 'home'
    home.mkdir()
    target = _target('fixed delay', 'a')
    request = ErasureRequest(
        request_id='fg_' + 'a' * 32,
        scope_kind='record',
        scope_label=target.record_id,
        record_count=1,
            direct_match_count=1,
            shared_origin_count=0,
        quarantined_count=0,
        unattributable_held_count=0,
        status='pending',
        created_at=_NOW,
        execute_after=_NOW + timedelta(hours=24),
    )
    with _write_authority():
        with ErasureAuthority.open(
            home, master_key=_MASTER, create=True,
        ) as authority:
            authority.create_request(request, [target])
            authority._conn.execute(
                'UPDATE erasure_requests SET execute_after = ? '
                'WHERE request_id = ?',
                ((_NOW + timedelta(hours=1)).isoformat(), request.request_id),
            )
            authority._conn.commit()

    with pytest.raises(ErasureAuthorityError, match='fixed 24-hour delay'):
        ErasureAuthority.open(home, master_key=_MASTER)


def test_closed_request_receipts_are_bounded_and_drop_raw_targets(
    tmp_path, monkeypatch,
):
    from daecore.memory.canonical import erasure_ledger
    monkeypatch.setattr(erasure_ledger, 'CLOSED_REQUEST_RETENTION', 2)
    home = tmp_path / 'home'
    home.mkdir()
    with _write_authority():
        with ErasureAuthority.open(
            home, master_key=_MASTER, create=True,
        ) as authority:
            for value in ('b', 'c', 'd'):
                target = _target(f'closed {value}', value)
                seal_erasure(
                    authority,
                    [target],
                    request_id='fg_' + value * 32,
                    at=_NOW,
                )
            assert len(authority.requests(include_closed=True)) == 2
            assert authority._conn.execute(
                'SELECT COUNT(*) FROM erasure_request_items'
            ).fetchone()[0] == 0


def test_erasure_also_seals_the_identity_once_and_only_transfer_conversion_asks(tmp_path):
    """The identity marker survives re-erasure without a second row.

    A restore of the erased row still matches the incarnation marker and a
    deliberate re-remember still mints an admissible incarnation; only the
    question "was this identity ever forgotten here" answers yes, forever.
    """
    home = tmp_path / 'home'
    home.mkdir()
    first = _target('same content', '1')
    _mark(home, first)

    snapshot = erasure_admission(home, generation_floor=1, master_key=_MASTER)
    assert snapshot.marker_count == 2
    assert snapshot.is_identity_refused(first.record_id)
    assert not snapshot.is_identity_refused(mem_ref('other content'))
    assert not snapshot.is_refused(first.record_id, '2' * 64)
    assert identity_fingerprint(_MASTER, first.record_id) != marker_fingerprint(
        _MASTER, first.record_id, first.incarnation_id,
    )

    # Forgetting a later incarnation of the same identity adds one marker,
    # not two, and the ledger still reconciles its per-request rows.
    _mark(home, _target('same content', '2'))
    again = erasure_admission(home, generation_floor=2, master_key=_MASTER)
    assert again.marker_count == 3
    assert again.is_identity_refused(first.record_id)
    with ErasureAuthority.open(home, master_key=_MASTER) as authority:
        assert authority.marker_count() == 3


def test_recovered_routing_is_composed_before_comparing_it_with_permanent_authority(tmp_path):
    from daecore.memory.records.succession import SuccessionEndpoint

    home = tmp_path / 'home'
    home.mkdir()
    b, c, d = [_target(name, digit) for name, digit in (('B', '1'), ('C', '2'), ('D', '3'))]
    to_c = SuccessionEndpoint('successor', c.record_id, c.incarnation_id)
    to_d = SuccessionEndpoint('successor', d.record_id, d.incarnation_id)
    with _write_authority(), ErasureAuthority.open(home, master_key=_MASTER, create=True) as authority:
        seal_erasure(authority, [c], request_id='fg_' + '1' * 32, at=_NOW,
                     successions={c.record_id: to_d})
        seal_erasure(authority, [b], request_id='fg_' + '2' * 32, at=_NOW,
                     successions={b.record_id: to_c})
        assert authority.successions_for([b]) == {b.record_id: to_d}
        permission = authority.permission_for([b], {b.record_id: to_c})
        assert dict(permission.successions) == {b.record_id: to_d}
