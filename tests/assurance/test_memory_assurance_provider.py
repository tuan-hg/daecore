from __future__ import annotations

import json
import sqlite3
from copy import deepcopy
from datetime import UTC, datetime

import pytest

from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.records.authorship import MemoryAuthor
from daecore.memory.records.contracts import memory_id
from tests._helpers.evidence_ids import mem_ref
from tests._helpers.memory_revisions import reviewed_revisions

_ASSURANCE_CONTENT = "memory store assurance"
_ASSURANCE_ID = memory_id(_ASSURANCE_CONTENT)


@pytest.mark.usefixtures('canonical_store_authority')
def test_full_inspection_keeps_records_and_events_in_one_snapshot(tmp_path, monkeypatch):
    from daecore_core import sqlcipher

    from daecore.memory.assurance_provider import inspect_memory_lifecycle_full
    from daecore.memory.canonical.database import CanonicalDatabase
    from daecore.memory.records.contracts import MemoryEventType
    from daecore.memory.records.coordinates import Origin
    from daecore.memory.records.schema import (
        MemoryEvent,
        MemoryRecord,
    )
    from daecore.security.key_material import derive_memory_key

    master = b'm' * 32
    writer = CanonicalDatabase(tmp_path / 'projects' / 'default', derive_memory_key(master))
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
def test_an_imported_files_queued_publication_counts_as_waiting_search_work(tmp_path):
    import hashlib
    from types import SimpleNamespace

    from daecore.evidence_identity import EvidenceKind, derive
    from daecore.memory.assurance_provider import (
        inspect_memory_lifecycle,
        inspect_memory_lifecycle_full,
    )
    from daecore.memory.canonical.database import CanonicalDatabase
    from daecore.memory.records.coordinates import Origin
    from daecore.memory.records.origin_rights import (
        IMPORTED_SOURCE_UID_KEY,
        SOURCE_CONSENT_KEY,
        SOURCE_ID_KEY,
        SOURCE_PATH_KEY,
        SOURCE_RELATIVE_PATH_KEY,
    )
    from daecore.security.key_material import derive_memory_key
    from tests._helpers.records import make_record, source_id_fixture

    master = b'm' * 32
    source = source_id_fixture()
    text = 'A passage of an imported note file.'
    digest = hashlib.sha256(text.encode()).hexdigest()
    imported = make_record(text, id=derive(EvidenceKind.IMPORTED, 'doctor-file'), origin=Origin.IMPORTED,
                           origin_subtype='codex', metadata={
        IMPORTED_SOURCE_UID_KEY: 'doctor-file', SOURCE_ID_KEY: source, SOURCE_CONSENT_KEY: 'imported:codex',
        SOURCE_RELATIVE_PATH_KEY: 'MEMORY.md',
        SOURCE_PATH_KEY: str(tmp_path / 'notes' / 'MEMORY.md'),
    })
    database = CanonicalDatabase(tmp_path / 'projects' / 'default', derive_memory_key(master))
    try:
        database.commit_native_file(
            [imported], [], source_id=source, path='MEMORY.md', digest=digest, imported_at=1.0,
            members=[SimpleNamespace(record_id=imported.id, incarnation_id=imported.incarnation_id,
                                     passage_digest=digest, words_start=0, words_end=len(text))], awaiting=[])
        for obligation in database.pending_projection():
            database.complete_projection(obligation.seq)
        # Only the file's publication is left: search still lacks its document.
        assert (inspect_memory_lifecycle(tmp_path, master).search_update_backlog,
                inspect_memory_lifecycle_full(tmp_path, master).search_update_backlog) == (1, 1)
    finally:
        database.close()


@pytest.mark.usefixtures('canonical_store_authority')
def test_retirement_publication_passes_inspection_and_removes_the_index_row(tmp_path):
    from contextlib import closing
    from datetime import timedelta

    from daecore.memory.assurance_provider import inspect_memory_connection
    from daecore.memory.correction import supersede_record
    from daecore.memory.index_projection import project_record, remove_record
    from daecore.memory.projection_outbox import OutboxDrainer
    from daecore.memory.store import MemoryStore
    from daecore.storage.index import chunk_projection, connections
    from tests._helpers.memory_store import store_config

    now = datetime(2026, 9, 26, tzinfo=UTC)
    content = 'A retired memory must leave the searchable population.'
    with closing(MemoryStore(store_config(tmp_path))) as store, closing(connections.open_db(tmp_path / 'index.db')) as index:
        record = store.remember(content, now=now).record
        database = store.database
        chunk_projection.init_schema(index, embed_dim=3)
        project_record(index, record, [1.0, 0.0, 0.0])
        index.commit()
        assert index.execute('SELECT COUNT(*) FROM chunks WHERE memory_id=?', (record.id,)).fetchone()[0] == 1

        supersede_record(store, record.id, CorrectionRequest(
            reason='This guidance expired.', now=now + timedelta(seconds=1),
            expected_revisions=reviewed_revisions(store, record.id)))
        pending, = database.pending_projection()
        assert pending.op == 'upsert'
        inspection = inspect_memory_connection(database._connection(), record_count=1, search_update_backlog=1)
        assert inspection.consistency_faults == 0

        def project(current):
            project_record(index, current, [1.0, 0.0, 0.0])
            index.commit()

        def remove(record_id):
            remove_record(index, record_id)
            index.commit()

        drainer = OutboxDrainer(database, project=project, remove=remove)
        assert drainer.drain_once() == 1
        assert database.pending_projection() == []
        assert index.execute('SELECT COUNT(*) FROM chunks WHERE memory_id=?', (record.id,)).fetchone()[0] == 0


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
    if with_annotation:
        from tests._helpers.annotations import make_annotation

        note = make_annotation('Additional assurance context.', at='2026-08-14T12:00:00Z')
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
    return connection


def test_memory_campaign_identity_ignores_empty_sqlite_wal_creation(tmp_path) -> None:
    from daecore.memory.assurance_provider import MemoryLifecycleProvider, MemoryReading

    home = tmp_path / "home"
    store = home / "projects" / "default" / "store.enc"
    store.parent.mkdir(parents=True)
    store.write_bytes(b"encrypted-store")
    provider = MemoryLifecycleProvider(MemoryReading(home, b"k" * 32))
    health = _memory_health("memory.lifecycle.health")
    before = provider.campaign_estimate(health).identity_digest

    store.with_name("store.enc-wal").touch()

    assert provider.campaign_estimate(health).identity_digest == before


def test_memory_lifecycle_validator_accepts_coherent_rows() -> None:
    from daecore.memory.assurance_provider import inspect_memory_connection

    connection = _connection_with_record()
    inspection = inspect_memory_connection(
        connection,
        record_count=1,
        search_update_backlog=0,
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
        inspection = inspect_memory_connection(connection, record_count=1, search_update_backlog=0)
        assert inspection.payload_faults == int(column != payload)
        assert connection.total_changes == before, 'assurance must diagnose without rewriting evidence'
    finally:
        connection.close()


def test_memory_lifecycle_validator_accepts_a_note_no_event_records() -> None:
    from daecore.memory.assurance_provider import inspect_memory_connection

    connection = _connection_with_record(with_annotation=True)
    inspection = inspect_memory_connection(
        connection,
        record_count=1,
        search_update_backlog=0,
    )

    assert (inspection.consistency_faults, inspection.payload_faults, inspection.correction_faults) == (0, 0, 0)
    assert inspection.event_count == 1
    connection.close()


@pytest.mark.parametrize('field,value', [
    ('content', 'Rewritten without a new revision.'), ('client', 'other-client'), ('model', 'other-model'),
    ('at', '2026-08-14T13:00:00Z'),
])
def test_a_note_changed_without_its_revision_is_a_payload_fault(field, value) -> None:
    """A note's revision derives from its text, writer and time, so no part changes unnoticed."""
    from daecore.memory.assurance_provider import inspect_memory_connection

    connection = _connection_with_record(with_annotation=True)
    try:
        row = connection.execute('SELECT payload FROM records WHERE id=?', (_ASSURANCE_ID,)).fetchone()
        payload = json.loads(row['payload'])
        payload['metadata']['annotations'][0][field] = value
        connection.execute('UPDATE records SET payload=? WHERE id=?',
                           (json.dumps(payload, sort_keys=True), _ASSURANCE_ID))

        inspection = inspect_memory_connection(connection, record_count=1, search_update_backlog=0)

        assert inspection.payload_faults == 1
    finally:
        connection.close()


def test_a_replacement_decision_with_no_participants_is_an_integrity_fault():
    from daecore.memory.assurance_provider import inspect_memory_connection

    connection = _connection_with_record()
    try:
        connection.execute(
            "INSERT INTO correction_operations(public_id,kind,description,inventory,attribution,disposition)"
            " VALUES (?, 'replace','erased','unknown','{}','unknown')", ('corr_' + 'c' * 64,))
        inspection = inspect_memory_connection(connection, record_count=1, search_update_backlog=0)
        assert inspection.correction_faults == 1
    finally:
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
        supersede_record(store, target.id, CorrectionRequest(
            reason='The schedule changed.', now=now,
            expected_revisions=reviewed_revisions(store, target.id, winner=winner, winner_created=True),
        ), replacement=Replacement(winner, created=True, activate=True),
        )
        schedule_forget(config, plan_forget(config, reference=target.id), now=now)
        execute_due_forgets(config, now=now + FORGET_DELAY + timedelta(seconds=1), store=store)

        assert store.get(target.id) is None
        inspection = inspect_memory_connection(
            store.database._connection(), record_count=0, search_update_backlog=0,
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
        search_update_backlog=1,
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
        search_update_backlog=0,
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
        search_update_backlog=0,
    )

    assert inspection.reference_index_faults == 1
    assert inspection.consistency_faults == 1
    connection.close()


def test_a_held_record_keeps_the_references_its_text_still_gives() -> None:
    from daecore.memory.assurance_provider import inspect_memory_connection
    from daecore.memory.canonical.record_holds import create_hold, decode_record
    from daecore.memory.canonical.reference_cleanup import indexed_reference_rows
    from tests._helpers.annotations import make_annotation

    # A note spells a memory id, so the index holds a written row for this record.
    connection = _connection_with_record(
        metadata={'annotations': [make_annotation('Compare mem_12345678.', at='2026-08-14T12:00:00Z')]})
    payload = json.loads(connection.execute('SELECT payload FROM records').fetchone()[0])
    connection.executemany(
        "INSERT INTO durable_reference_index(owner_kind, owner_id, owner, target_id, target_incarnation_id) "
        "VALUES ('record', ?, ?, ?, ?)",
        [(_ASSURANCE_ID, *row) for row in indexed_reference_rows(payload)])
    assert inspect_memory_connection(connection, record_count=1, search_update_backlog=0).consistency_faults == 0

    # A field unrelated to the text is damaged, and a reader holds the record, as it must.
    del payload['schema_version']
    damaged = json.dumps(payload)
    connection.execute('UPDATE records SET payload=?', (damaged,))
    _record, failure = decode_record(_ASSURANCE_ID, damaged)
    assert create_hold(connection, record_id=_ASSURANCE_ID, raw_payload=damaged, failure=failure,
                       current_runtime_identity='test')

    # The rebuild keeps the rows a held record's text still gives, so the check expects them too.
    inspection = inspect_memory_connection(connection, record_count=1, search_update_backlog=0)
    assert (inspection.payload_faults, inspection.hold_faults) == (0, 0)
    assert (inspection.reference_index_faults, inspection.consistency_faults) == (0, 0)
    connection.close()


def _memory_health(health_id="memory.lifecycle.health"):
    from daecore.assurance_runtime.builtin import build_builtin_catalog

    return build_builtin_catalog().health_contracts[health_id]


def test_memory_provider_reports_verified_lifecycle_as_pass() -> None:
    from daecore.memory.assurance_provider import (
        MemoryInspection,
        MemoryLifecycleProvider,
        MemoryReading,
    )

    def links(inspection):
        return MemoryLifecycleProvider(MemoryReading(".", b"m" * 32, inspector=lambda: inspection))

    result = links(MemoryInspection(present=True, record_count=3)).observe(_memory_health())
    grown = links(MemoryInspection(present=True, record_count=4, event_count=9, retirement_repairs=2)).observe(_memory_health())

    assert result.verdict.value == "pass"
    assert result.reason_code == "memory_lifecycle_verified"
    assert result.measures["records"] == 3
    # Totals that only grow are measures: the health facts and their digest
    # stay equal, so a busier store does not read as changed health.
    assert dict(grown.measures) == {"events": 9, "records": 4, "retirement_repairs": 2}
    assert (grown.counts, grown.evidence_digest) == (result.counts, result.evidence_digest)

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
        record, operation='create', added=[entry], author=MemoryAuthor(client=None, model=None, session=None), now=now,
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

    inspection = inspect_memory_connection(connection, record_count=1, search_update_backlog=0)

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
        connection, record_count=1, search_update_backlog=1,
    )
    assert healthy.projection_faults == 0, 'a stage on a present record is not drift'

    connection.execute('DELETE FROM records WHERE id = ?', (_ASSURANCE_ID,))
    orphaned = inspect_memory_connection(
        connection, record_count=0, search_update_backlog=1,
    )
    assert orphaned.projection_faults == 1
    connection.close()


_MEMORY_CHECKS = ("memory.lifecycle.health", "memory.word-index.health", "memory.search-updates.health")


def _memory_checks(reading):
    from daecore.memory.assurance_provider import (
        MemoryLifecycleProvider,
        MemorySearchUpdatesProvider,
        MemoryWordIndexProvider,
    )

    return dict(zip(_MEMORY_CHECKS, (
        MemoryLifecycleProvider(reading), MemoryWordIndexProvider(reading), MemorySearchUpdatesProvider(reading),
    ), strict=True))


def test_each_memory_check_reports_its_own_problem_from_one_inspection() -> None:
    """A broken link, a word-index gap and changes still waiting for search each
    show on their own row; none hides another."""
    from daecore.assurance.providers import ObservationVerdict
    from daecore.memory.assurance_provider import MemoryInspection, MemoryReading

    calls = []
    inspection = MemoryInspection(present=True, record_count=3, search_update_backlog=2,
                                  consistency_faults=1, word_index_faults=1)
    reading = MemoryReading(".", b"m" * 32, inspector=lambda: calls.append("read") or inspection)

    seen = {health_id: check.observe(_memory_health(health_id)) for health_id, check in _memory_checks(reading).items()}

    assert {health_id: (result.verdict, result.reason_code) for health_id, result in seen.items()} == {
        "memory.lifecycle.health": (ObservationVerdict.FAIL, "memory_consistency_failed"),
        "memory.word-index.health": (ObservationVerdict.FAIL, "memory_word_index_mismatch"),
        "memory.search-updates.health": (ObservationVerdict.WARN, "memory_projection_pending"),
    }
    # Each check carries only its own facts.
    assert set(seen["memory.word-index.health"].counts) == {"word_index_faults"}
    assert set(seen["memory.search-updates.health"].counts) == {"projection_backlog"}
    assert {"word_index_faults", "projection_backlog"}.isdisjoint(seen["memory.lifecycle.health"].counts)
    assert calls == ["read"]


@pytest.mark.parametrize(("problem", "flagged"), [
    ({"consistency_faults": 1}, "memory.lifecycle.health"),
    ({"word_index_faults": 1}, "memory.word-index.health"),
    ({"search_update_backlog": 2}, "memory.search-updates.health"),
], ids=["links", "word-index", "search-updates"])
def test_each_memory_problem_shows_only_on_its_own_check(problem, flagged) -> None:
    from daecore.assurance.providers import ObservationVerdict
    from daecore.memory.assurance_provider import MemoryInspection, MemoryReading

    inspection = MemoryInspection(present=True, record_count=3, **problem)
    reading = MemoryReading(".", b"m" * 32, inspector=lambda: inspection)

    passing = {
        health_id: check.observe(_memory_health(health_id)).verdict is ObservationVerdict.PASS
        for health_id, check in _memory_checks(reading).items()
    }

    assert passing == {health_id: health_id != flagged for health_id in _MEMORY_CHECKS}


def test_without_the_key_every_memory_check_is_marked_unavailable(tmp_path, monkeypatch) -> None:
    from types import SimpleNamespace

    from daecore.assurance_runtime.builtin import build_builtin_catalog
    from daecore.assurance_runtime.provider_set import build_assurance_provider_set
    from daecore.config import ResourcesConfig

    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    providers = build_assurance_provider_set(
        home=tmp_path, config=SimpleNamespace(index_path=tmp_path / "index.db", resources=ResourcesConfig()),
        master=None, ledger=SimpleNamespace(), catalog=build_builtin_catalog(),
        checkpoint_engine=SimpleNamespace(), integrity_owner=SimpleNamespace(), workspace_count=0,
    )

    assert {check.replace(".health", ".provider") for check in _MEMORY_CHECKS} <= set(providers.unavailable)


def test_memory_checks_do_not_apply_before_the_store_exists() -> None:
    from daecore.assurance.providers import ObservationVerdict
    from daecore.memory.assurance_provider import MemoryInspection, MemoryReading

    reading = MemoryReading(".", b"m" * 32, inspector=lambda: MemoryInspection(present=False))

    for health_id, check in _memory_checks(reading).items():
        result = check.observe(_memory_health(health_id))
        assert (result.verdict, result.reason_code) == (ObservationVerdict.NOT_APPLICABLE, "memory_not_initialized")


def test_one_store_inspection_serves_the_three_checks_until_the_store_changes(tmp_path) -> None:
    from daecore.memory.assurance_provider import MemoryInspection, MemoryReading

    store = tmp_path / "projects" / "default" / "store.enc"
    store.parent.mkdir(parents=True)
    store.write_bytes(b"encrypted-store")
    quick, full = [], []
    reading = MemoryReading(
        tmp_path, b"m" * 32,
        inspector=lambda: quick.append(1) or MemoryInspection(present=True, record_count=1),
        full_inspector=lambda: full.append(1) or MemoryInspection(present=True, record_count=1),
    )
    checks = _memory_checks(reading)

    for _ in range(2):
        for health_id, check in checks.items():
            check.observe(_memory_health(health_id))
    # The full scan Doctor runs is its own reading: a quick one never stands in for it.
    for health_id, check in checks.items():
        check.observe_campaign(_memory_health(health_id), None)
    assert (len(quick), len(full)) == (1, 1)

    store.write_bytes(b"encrypted-store, one memory later")
    for health_id, check in checks.items():
        check.observe(_memory_health(health_id))
    assert len(quick) == 2


def test_a_store_read_while_it_changed_or_that_failed_is_read_again(tmp_path) -> None:
    from daecore.memory.assurance_provider import MemoryInspection, MemoryReading

    store = tmp_path / "projects" / "default" / "store.enc"
    store.parent.mkdir(parents=True)
    store.write_bytes(b"encrypted-store")
    reads = []

    def inspect():
        reads.append(1)
        if len(reads) == 1:
            store.write_bytes(b"written while it was read")
        if len(reads) == 2:
            raise OSError("store busy")
        return MemoryInspection(present=True)

    reading = MemoryReading(tmp_path, b"m" * 32, inspector=inspect)

    reading.quick()
    with pytest.raises(OSError):
        reading.quick()
    reading.quick()
    reading.quick()
    assert len(reads) == 3


@pytest.mark.usefixtures('canonical_store_authority')
def test_health_observes_retirement_drift_and_counts_repairs_without_writing(tmp_path):
    from contextlib import closing

    from daecore.memory.annotation_writes import annotate_record, withdraw_annotation
    from daecore.memory.assurance_provider import inspect_memory_connection
    from daecore.memory.correction import supersede_record
    from daecore.memory.records.revisions import MemoryRevisionError
    from daecore.memory.store import MemoryStore
    from tests._helpers.memory_store import store_config

    with closing(MemoryStore(store_config(tmp_path))) as store:
        old, new = [store.remember(text).record for text in ('Use the old rule.', 'Use the new rule.')]
        note = annotate_record(store, old.id, content='Check this rule.', expected_revisions=reviewed_revisions(store, old.id))
        supersede_record(store, old.id, CorrectionRequest(
            reason='The rule changed.', expected_revisions=reviewed_revisions(store, old.id, winner=new)),
            replacement=Replacement(new))
        conn = store.database._connection()
        with conn:
            conn.execute('UPDATE records SET closing_operation_key=NULL WHERE id=?', (old.id,))

        def observe():
            before = conn.total_changes
            inspection = inspect_memory_connection(conn, record_count=2, search_update_backlog=2)
            assert conn.total_changes == before
            return inspection.correction_faults, inspection.retirement_drift, inspection.retirement_repairs

        assert observe() == (1, 1, 0)
        # The edit that names the drifted memory repairs it and is refused once.
        with pytest.raises(MemoryRevisionError, match='repaired'):
            withdraw_annotation(store, old.id, note_id=note['note_id'],
                                expected_revisions=reviewed_revisions(store, old.id))
        assert observe() == (0, 0, 1)


@pytest.mark.usefixtures('canonical_store_authority')
def test_an_unreadable_memory_stays_reported_after_a_read_sets_it_aside(tmp_path) -> None:
    """The first read of a damaged memory withholds it from every later one, so nothing else would say it is lost."""
    from daecore.memory.assurance_provider import MemoryLifecycleProvider, MemoryReading
    from daecore.memory.canonical.database import CanonicalDatabase
    from daecore.security.key_material import derive_memory_key
    from tests._helpers.records import make_created_event, make_record

    master = b'm' * 32
    database = CanonicalDatabase(tmp_path / 'projects' / 'default', derive_memory_key(master))
    readable, damaged = make_record('A memory that stays readable.'), make_record('A memory that gets damaged.')

    def check(observe):
        return getattr(MemoryLifecycleProvider(MemoryReading(tmp_path, master)), observe)

    def monitor_and_doctor():
        health = _memory_health()
        return check('observe')(health), check('observe_campaign')(health, None)

    try:
        for record in (readable, damaged):
            database.commit_remember(record, make_created_event(record.id, at=record.created_at))
        assert [result.verdict.value for result in monitor_and_doctor()] == ['pass', 'pass']
        conn = database._connection()
        conn.execute("UPDATE records SET payload='{' WHERE id=?", (damaged.id,))
        conn.commit()
        assert database.get_record(damaged.id) is None and database.get_record(readable.id) is not None

        # A warning, since setup takes a failed Doctor for a failed setup and every other memory still works.
        for result in monitor_and_doctor():
            assert (result.verdict.value, result.reason_code) == ('warn', 'memory_record_unreadable')
            assert result.counts['holds'] == 1 and result.details == (damaged.id,)
    finally:
        database.close()


def test_damage_no_read_has_met_outranks_an_unreadable_memory_already_set_aside() -> None:
    from daecore.memory.assurance_provider import MemoryInspection, MemoryReading

    inspection = MemoryInspection(present=True, record_count=3, consistency_faults=1, held_records=('mem_1',))
    check = _memory_checks(MemoryReading('.', b'm' * 32, inspector=lambda: inspection))['memory.lifecycle.health']
    result = check.observe(_memory_health())
    assert (result.verdict.value, result.reason_code) == ('fail', 'memory_consistency_failed')
    assert result.details == ()
