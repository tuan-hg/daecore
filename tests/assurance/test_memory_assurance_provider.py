from __future__ import annotations

import json
import sqlite3
from copy import deepcopy
from datetime import UTC, datetime

import pytest

from daecore.memory.records.contracts import memory_id
from tests._helpers.evidence_ids import evt_ref, mem_ref
from tests._helpers.memory_revisions import reviewed_revisions

_ASSURANCE_CONTENT = "memory lifecycle assurance"
_ASSURANCE_ID = memory_id(_ASSURANCE_CONTENT)


@pytest.mark.usefixtures('canonical_store_authority')
def test_full_inspection_keeps_records_and_events_in_one_snapshot(tmp_path, monkeypatch):
    from daecore_core import sqlcipher

    from daecore.memory.assurance_provider import inspect_memory_lifecycle_full
    from daecore.memory.canonical.backend import SqlcipherBackend
    from daecore.memory.records.contracts import MemoryEventType
    from daecore.memory.records.coordinates import Origin
    from daecore.memory.records.schema import (
        MemoryEvent,
        MemoryRecord,
    )
    from daecore.security.key_material import derive_memory_key

    master = b'm' * 32
    writer = SqlcipherBackend(tmp_path / 'projects' / 'default', derive_memory_key(master))
    now = datetime(2026, 9, 26, tzinfo=UTC)

    def append(text):
        record = MemoryRecord(id=memory_id(text), content=text, origin=Origin.AUTHORED,
                              origin_subtype='test', created_at=now, updated_at=now)
        writer.commit_remember(record, MemoryEvent(record_id=record.id,
                               event_type=MemoryEventType.CREATED, created_at=now))

    try:
        append('First complete transaction.')
        connect = sqlcipher.connect
        fired = []

        def connected(*args, **kwargs):
            connection = connect(*args, **kwargs)

            def trace(sql):
                if not fired and sql == 'SELECT * FROM events ORDER BY rowid':
                    fired.append(True)
                    append('Second complete transaction.')

            connection.set_trace_callback(trace)
            return connection

        monkeypatch.setattr(sqlcipher, 'connect', connected)
        during = inspect_memory_lifecycle_full(tmp_path, master)
        after = inspect_memory_lifecycle_full(tmp_path, master)
        assert fired
        assert (during.record_count, during.event_count, during.consistency_faults) == (1, 1, 0)
        assert (after.record_count, after.event_count, after.consistency_faults) == (2, 2, 0)
    finally:
        writer.close()


@pytest.mark.usefixtures('canonical_store_authority')
def test_retirement_publication_passes_inspection_and_removes_the_index_row(tmp_path):
    from dataclasses import replace
    from datetime import timedelta

    from daecore.memory.assurance_provider import inspect_memory_connection
    from daecore.memory.canonical.backend import SqlcipherBackend
    from daecore.memory.index_projection import project_record, remove_record
    from daecore.memory.projection_outbox import OutboxDrainer
    from daecore.memory.records.contracts import MemoryEventType
    from daecore.memory.records.schema import (
        MemoryEvent,
        MemoryRecord,
    )
    from daecore.storage.index import chunk_projection, connections

    now = datetime(2026, 9, 26, tzinfo=UTC)
    content = 'A retired memory must leave the searchable population.'
    record = MemoryRecord(id=memory_id(content), content=content, created_at=now, updated_at=now)
    backend = SqlcipherBackend(tmp_path / 'memory', b'r' * 32)
    index = connections.open_db(tmp_path / 'index.db')
    try:
        chunk_projection.init_schema(index, embed_dim=3)
        backend.commit_remember(record, MemoryEvent(record_id=record.id,
                                event_type=MemoryEventType.CREATED, created_at=now))
        project_record(index, record, [1.0, 0.0, 0.0])
        index.commit()
        assert index.execute('SELECT COUNT(*) FROM chunks WHERE memory_id=?', (record.id,)).fetchone()[0] == 1

        from daecore.memory.records.succession import TERMINAL_SUCCESSION

        retired = replace(record, invalid_at=now + timedelta(seconds=1), updated_at=now + timedelta(seconds=1),
                          succession=TERMINAL_SUCCESSION)
        backend.commit_correction([retired], [MemoryEvent(record_id=record.id,
                                  event_type=MemoryEventType.SUPERSEDED, created_at=retired.updated_at)])
        pending, = backend.pending_projection()
        assert pending.op == 'upsert'
        inspection = inspect_memory_connection(backend._connection(), record_count=1, projection_outbox_count=1)
        assert inspection.consistency_faults == 0

        def project(current):
            project_record(index, current, [1.0, 0.0, 0.0])
            index.commit()

        def remove(record_id):
            remove_record(index, record_id)
            index.commit()

        drainer = OutboxDrainer(backend, project=project, remove=remove)
        assert drainer.drain_once() == 1
        assert backend.pending_projection() == []
        assert index.execute('SELECT COUNT(*) FROM chunks WHERE memory_id=?', (record.id,)).fetchone()[0] == 0
    finally:
        index.close()
        backend.close()


def _connection_with_record(
    *, metadata: dict | None = None, with_annotation: bool = False,
):
    from daecore.memory.canonical.store_schema import (
        CURRENT_DDL,
        RECORD_COLUMNS,
        records_ddl,
    )
    from daecore.memory.records.contracts import MemoryEventType
    from daecore.memory.records.coordinates import Origin
    from daecore.memory.records.schema import (
        MemoryEvent,
        MemoryRecord,
    )
    from tests._helpers.memory_state import (
        RAW_EVENT_INSERT_SQL,
        raw_event_values,
        raw_record_values,
    )

    connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row
    connection.execute(records_ddl())
    for statement in CURRENT_DDL:
        connection.execute(statement)
    now = datetime(2026, 8, 14, 12, tzinfo=UTC)
    annotation_event = None
    if with_annotation:
        from tests._helpers.annotations import note_and_event

        note, annotation_event = note_and_event(
            _ASSURANCE_ID, 'Additional assurance context.', at='2026-08-14T12:00:00Z',
        )
        metadata = {**(metadata or {}), 'annotations': [note]}
    record = MemoryRecord(
        id=_ASSURANCE_ID,
        content=_ASSURANCE_CONTENT,
        origin=Origin.AUTHORED,
        origin_subtype="test",
        created_at=now,
        updated_at=now,
        metadata=metadata or {},
    )
    connection.execute(
        "INSERT INTO records ("
        + ", ".join(RECORD_COLUMNS)
        + ") VALUES ("
        + ", ".join("?" for _ in RECORD_COLUMNS)
        + ")",
        raw_record_values(record),
    )
    event = MemoryEvent(
        record_id=record.id,
        event_type=MemoryEventType.CREATED,
        created_at=now,
    )
    # Use the store's own INSERT rather than a hand-written column list: two
    # writers against one table is exactly how the ledger drifted before.
    connection.execute(RAW_EVENT_INSERT_SQL, raw_event_values(event))
    if annotation_event is not None:
        connection.execute(RAW_EVENT_INSERT_SQL, raw_event_values(annotation_event))
    return connection


def test_memory_campaign_identity_ignores_empty_sqlite_wal_creation(tmp_path) -> None:
    from daecore.assurance_runtime.builtin import build_builtin_catalog
    from daecore.memory.assurance_provider import MemoryLifecycleProvider

    home = tmp_path / "home"
    store = home / "projects" / "default" / "store.enc"
    store.parent.mkdir(parents=True)
    store.write_bytes(b"encrypted-store")
    provider = MemoryLifecycleProvider(home, b"k" * 32)
    health = build_builtin_catalog().health_contracts["memory.lifecycle.health"]
    before = provider.campaign_estimate(health).identity_digest

    store.with_name("store.enc-wal").touch()

    assert provider.campaign_estimate(health).identity_digest == before


def test_memory_lifecycle_validator_accepts_coherent_rows() -> None:
    from daecore.memory.assurance_provider import inspect_memory_connection

    connection = _connection_with_record()
    inspection = inspect_memory_connection(
        connection,
        record_count=1,
        projection_outbox_count=0,
    )

    assert inspection.consistency_faults == 0
    assert inspection.event_count == 1
    connection.close()


@pytest.mark.parametrize('column,payload', [
    (None, None), (mem_ref('owner'), mem_ref('owner')),
    (mem_ref('owner'), None), (None, mem_ref('owner')),
    (mem_ref('owner'), mem_ref('other-owner')),
])
def test_assurance_checks_pending_winner_column_against_payload(column, payload) -> None:
    from daecore.memory.assurance_provider import inspect_memory_connection

    connection = _connection_with_record()
    raw = json.loads(connection.execute('SELECT payload FROM records').fetchone()[0])
    raw['pending_winner_for'] = payload
    connection.execute('UPDATE records SET pending_winner_for=?, payload=?', (column, json.dumps(raw)))
    before = connection.total_changes
    try:
        inspection = inspect_memory_connection(connection, record_count=1, projection_outbox_count=0)
        assert inspection.payload_faults == int(column != payload)
        assert connection.total_changes == before, 'assurance must diagnose without rewriting evidence'
    finally:
        connection.close()


def test_memory_lifecycle_validator_matches_annotation_by_event_id() -> None:
    from daecore.memory.assurance_provider import inspect_memory_connection

    connection = _connection_with_record(with_annotation=True)
    inspection = inspect_memory_connection(
        connection,
        record_count=1,
        projection_outbox_count=0,
    )

    assert inspection.consistency_faults == 0
    assert inspection.event_count == 2
    connection.close()


def test_memory_lifecycle_validator_detects_dangling_annotation_event() -> None:
    from daecore.memory.assurance_provider import inspect_memory_connection

    connection = _connection_with_record(with_annotation=True)
    row = connection.execute(
        'SELECT payload FROM records WHERE id=?', (_ASSURANCE_ID,),
    ).fetchone()
    payload = json.loads(row['payload'])
    payload['metadata']['annotations'][0]['event_id'] = evt_ref('missing')
    connection.execute(
        'UPDATE records SET payload=? WHERE id=?',
        (json.dumps(payload, sort_keys=True), _ASSURANCE_ID),
    )

    inspection = inspect_memory_connection(
        connection,
        record_count=1,
        projection_outbox_count=0,
    )

    assert inspection.payload_faults == 0
    assert inspection.correction_faults == 1
    connection.close()


def _archived_notes(count: int):
    from tests._helpers.annotations import note_and_event

    return [
        note_and_event(
            _ASSURANCE_ID, f'archived note {index}', event_id=evt_ref(f'archived note {index}'),
            at=f'2026-08-14T12:{index:02d}:00Z',
        )
        for index in range(count)
    ]


def _connection_with_archived_notes(retained: int, total: int):
    from tests._helpers.memory_state import RAW_EVENT_INSERT_SQL, raw_event_values

    notes = _archived_notes(total)
    connection = _connection_with_record(
        metadata={'annotations_stale': [entry for entry, _event in notes[total - retained:]]},
    )
    for _entry, event in notes:
        connection.execute(RAW_EVENT_INSERT_SQL, raw_event_values(event))
    return connection


def test_memory_lifecycle_validator_tolerates_notes_a_full_archive_dropped() -> None:
    """The stale archive is a capped FIFO, so a full one explains a replayed note that is nowhere."""
    from daecore.memory.assurance_provider import inspect_memory_connection
    from daecore.memory.records.contracts import ANNOTATIONS_CAP

    connection = _connection_with_archived_notes(retained=ANNOTATIONS_CAP, total=ANNOTATIONS_CAP + 1)
    inspection = inspect_memory_connection(connection, record_count=1, projection_outbox_count=0)

    assert inspection.correction_faults == 0
    assert inspection.event_count == ANNOTATIONS_CAP + 2
    connection.close()


def test_memory_lifecycle_validator_faults_a_missing_note_while_the_archive_has_room() -> None:
    from daecore.memory.assurance_provider import inspect_memory_connection
    from daecore.memory.records.contracts import ANNOTATIONS_CAP

    connection = _connection_with_archived_notes(retained=ANNOTATIONS_CAP - 1, total=ANNOTATIONS_CAP + 1)
    inspection = inspect_memory_connection(connection, record_count=1, projection_outbox_count=0)

    assert inspection.correction_faults == 1
    connection.close()


@pytest.mark.parametrize('provenance,faults', [
    ({}, 1),
    ({'forgotten_targets': 1}, 0),
    ({'forgotten_targets': 1, 'target_id': mem_ref('still named')}, 1),
    ({'forgotten_targets': 1, 'target_ids': [mem_ref('still named')]}, 1),
    *(({'forgotten_targets': count}, 1) for count in (0, -1, True, '1', 1.5)),
], ids=['unexplained', 'all-forgotten', 'forgotten-but-named', 'forgotten-but-merge-named',
        'zero', 'negative', 'bool', 'text', 'fraction'])
def test_a_correction_without_history_must_count_every_memory_it_corrected_as_forgotten(provenance, faults) -> None:
    """Only erasing every corrected memory removes a correction's events."""
    from daecore.memory.assurance_provider import inspect_memory_connection
    from daecore.memory.records.contracts import SAC_CORRECTION_PROVENANCE_KEY

    connection = _connection_with_record(metadata={SAC_CORRECTION_PROVENANCE_KEY: {
        'reason': 'The schedule changed.', 'correction_id': 'corr_' + 'c' * 64, 'at': '2026-08-14T12:00:00Z',
        **provenance,
    }})
    inspection = inspect_memory_connection(connection, record_count=1, projection_outbox_count=0)

    assert inspection.correction_faults == faults
    connection.close()


@pytest.mark.usefixtures('forget_executor_authority')
def test_forgetting_a_superseded_memory_leaves_a_coherent_store(tmp_path) -> None:
    """Supersede-then-forget is the designed erasure path; its end state is no fault."""
    from datetime import timedelta
    from types import SimpleNamespace

    from daecore.memory.assurance_provider import inspect_memory_connection
    from daecore.memory.correction import supersede_record
    from daecore.memory.forget import (
        FORGET_DELAY,
        execute_due_forgets,
        plan_forget,
        schedule_forget,
    )
    from daecore.memory.store import MemoryStore

    config = SimpleNamespace(repo_root=tmp_path / 'project', memory_root=tmp_path / 'home' / 'memory')
    store = MemoryStore(config)
    try:
        now = datetime.now(UTC)
        target = store.remember('The interval is daily.', now=now).record
        winner = store.remember('The interval is weekly.', now=now, _pending_winner_for=target.id).record
        supersede_record(store, target.id, reason='The schedule changed.', winner=winner,
                         winner_created=True, activate_winner=True, now=now,
            expected_revisions=reviewed_revisions(store, target.id, winner=winner, winner_created=True),
        )
        schedule_forget(config, plan_forget(config, reference=target.id), now=now)
        execute_due_forgets(config, now=now + FORGET_DELAY + timedelta(seconds=1), store=store)

        assert store.get(target.id) is None
        inspection = inspect_memory_connection(
            store.backend._connection(), record_count=0, projection_outbox_count=0,
        )
        assert inspection.consistency_faults == 0
    finally:
        store.close()


def test_memory_lifecycle_validator_detects_event_and_projection_drift() -> None:
    from daecore.memory.assurance_provider import inspect_memory_connection

    connection = _connection_with_record()
    # Production writes cannot create this row now that the events table owns
    # the exact vocabulary. Bypass CHECKs only in this corruption fixture so
    # the independent validator still proves it detects damaged bytes.
    connection.execute('PRAGMA ignore_check_constraints = ON')
    connection.execute("UPDATE events SET event_type='not_current'")
    connection.execute('PRAGMA ignore_check_constraints = OFF')
    connection.execute(
        "INSERT INTO projection_outbox(record_id, op, enqueued_at) "
        "VALUES (?, 'delete', '2026-08-14T12:00:00Z')",
        (_ASSURANCE_ID,),
    )

    inspection = inspect_memory_connection(
        connection,
        record_count=1,
        projection_outbox_count=1,
    )

    assert inspection.event_faults == 1
    assert inspection.projection_faults == 1
    assert inspection.consistency_faults == 2
    connection.close()


def test_memory_lifecycle_validator_allows_extension_metadata() -> None:
    from daecore.memory.assurance_provider import inspect_memory_connection

    connection = _connection_with_record(
        metadata={"future_extension": {"enabled": True}},
    )

    inspection = inspect_memory_connection(
        connection,
        record_count=1,
        projection_outbox_count=0,
    )

    assert inspection.consistency_faults == 0
    assert inspection.record_count == 1
    connection.close()


def test_memory_lifecycle_validator_recomputes_the_reverse_reference_index() -> None:
    from daecore.memory.assurance_provider import inspect_memory_connection

    connection = _connection_with_record(
        metadata={'related_memory': _ASSURANCE_ID},
    )

    inspection = inspect_memory_connection(
        connection,
        record_count=1,
        projection_outbox_count=0,
    )

    assert inspection.reference_index_faults == 1
    assert inspection.consistency_faults == 1
    connection.close()


def _memory_health():
    from daecore.memory.assurance import assurance_declarations

    return assurance_declarations().health_contracts[0]


def test_memory_provider_reports_verified_lifecycle_as_pass() -> None:
    from daecore.memory.assurance_provider import (
        MemoryInspection,
        MemoryLifecycleProvider,
    )

    provider = MemoryLifecycleProvider(
        ".",
        b"m" * 32,
        inspector=lambda: MemoryInspection(present=True, record_count=3),
    )

    result = provider.observe(_memory_health())
    grown = MemoryLifecycleProvider(
        ".",
        b"m" * 32,
        inspector=lambda: MemoryInspection(present=True, record_count=4, event_count=9),
    ).observe(_memory_health())

    assert result.verdict.value == "pass"
    assert result.reason_code == "memory_lifecycle_verified"
    assert result.measures["records"] == 3
    # Totals that only grow are measures: the health facts and their digest
    # stay equal, so a busier store does not read as changed health.
    assert dict(grown.measures) == {"events": 9, "records": 4}
    assert (grown.counts, grown.evidence_digest) == (result.counts, result.evidence_digest)

def test_memory_lifecycle_validator_faults_a_tampered_archived_note() -> None:
    """An archived note is one exact version of its chain, not merely a known event id."""
    from daecore.memory.assurance_provider import inspect_memory_connection
    from tests._helpers.memory_state import RAW_EVENT_INSERT_SQL, raw_event_values

    ((entry, event),) = _archived_notes(1)
    connection = _connection_with_record(
        metadata={'annotations_stale': [{**entry, 'content': 'rewritten after archiving'}]},
    )
    connection.execute(RAW_EVENT_INSERT_SQL, raw_event_values(event))
    inspection = inspect_memory_connection(connection, record_count=1, projection_outbox_count=0)

    assert inspection.correction_faults == 1
    connection.close()


@pytest.mark.parametrize('drift', ['missing_token', 'changed_binding'])
def test_memory_lifecycle_validator_faults_citation_history_drift(drift) -> None:
    """Replay must match the independent materialization's token and full bindings."""
    from daecore.memory.assurance_provider import inspect_memory_connection
    from daecore.memory.canonical.store_schema import CURRENT_DDL, RECORD_COLUMNS, records_ddl
    from daecore.memory.records.citation_changes import apply_citation_delta
    from daecore.memory.records.citations import (
        CitationTarget,
        build_citation_entry,
        record_binding,
    )
    from daecore.memory.records.contracts import MemoryEventType
    from daecore.memory.records.coordinates import Origin
    from daecore.memory.records.schema import (
        MemoryEvent,
        MemoryRecord,
    )
    from tests._helpers.memory_state import (
        RAW_EVENT_INSERT_SQL,
        raw_event_values,
        raw_record_values,
    )
    from tests._helpers.records import make_record

    connection = sqlite3.connect(':memory:')
    connection.row_factory = sqlite3.Row
    connection.execute(records_ddl())
    for statement in CURRENT_DDL:
        connection.execute(statement)
    now = datetime(2026, 8, 14, 12, tzinfo=UTC)
    record = MemoryRecord(
        id=_ASSURANCE_ID, content=_ASSURANCE_CONTENT,
        origin=Origin.AUTHORED, origin_subtype='test',
        created_at=now, updated_at=now, metadata={},
    )
    cited = make_record('The cited claim.')
    entry = build_citation_entry(
        source_record=record,
        target=CitationTarget(id=cited.id, content=cited.content, binding=record_binding(cited)),
        source_quote=None, target_quote=None, now=now,
    )
    changed = apply_citation_delta(
        record, operation='create', added=[entry], client=None, model=None, session=None, now=now,
    )
    if drift == 'missing_token':
        record.citations_revision = None
    else:
        record.citations = deepcopy(record.citations)
        record.citations[0]['target_binding']['incarnation_id'] = 'f' * 32
    connection.execute(
        'INSERT INTO records (' + ', '.join(RECORD_COLUMNS) + ') VALUES ('
        + ', '.join('?' for _ in RECORD_COLUMNS) + ')', raw_record_values(record),
    )
    for event in (MemoryEvent(record_id=record.id, event_type=MemoryEventType.CREATED, created_at=now), changed):
        connection.execute(RAW_EVENT_INSERT_SQL, raw_event_values(event))

    inspection = inspect_memory_connection(connection, record_count=1, projection_outbox_count=0)

    assert inspection.correction_faults == 1
    connection.close()


@pytest.mark.parametrize('operation', ['upsert', 'links'])
def test_an_obligation_naming_no_record_is_a_projection_fault(operation) -> None:
    """Refreshing a present identity is valid; an orphan still reports drift."""
    from daecore.memory.assurance_provider import inspect_memory_connection

    connection = _connection_with_record()
    connection.execute(
        "INSERT INTO projection_outbox(record_id, op, enqueued_at) VALUES (?, ?, '2026-08-14T12:00:00Z')",
        (_ASSURANCE_ID, operation),
    )
    healthy = inspect_memory_connection(
        connection, record_count=1, projection_outbox_count=1,
    )
    assert healthy.projection_faults == 0, 'a stage on a present record is not drift'

    connection.execute('DELETE FROM records WHERE id = ?', (_ASSURANCE_ID,))
    orphaned = inspect_memory_connection(
        connection, record_count=0, projection_outbox_count=1,
    )
    assert orphaned.projection_faults == 1
    connection.close()


@pytest.mark.parametrize('field,value', [('client', None), ('client', 'other-client'), ('model', 'other-model')])
def test_annotation_attribution_must_match_its_authoritative_event(field, value) -> None:
    from daecore.memory.assurance_provider import inspect_memory_connection

    connection = _connection_with_record(with_annotation=True)
    try:
        row = connection.execute('SELECT payload FROM records WHERE id=?', (_ASSURANCE_ID,)).fetchone()
        payload = json.loads(row['payload'])
        payload['metadata']['annotations'][0][field] = value
        connection.execute('UPDATE records SET payload=? WHERE id=?',
                           (json.dumps(payload, sort_keys=True), _ASSURANCE_ID))

        inspection = inspect_memory_connection(connection, record_count=1, projection_outbox_count=0)

        assert inspection.payload_faults == 0
        assert inspection.correction_faults == 1
    finally:
        connection.close()
