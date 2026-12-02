from __future__ import annotations

import sqlite3

import pytest

from daecore.memory.canonical.store_schema import (
    ENCRYPTED_SCHEMA_VERSION,
    EXPECTED_ENCRYPTED_INDEXES,
    EXPECTED_ENCRYPTED_TABLES,
    RECORD_COLUMNS,
    EncryptedSchemaMismatchError,
    init_encrypted_schema,
    validate_encrypted_schema,
)
from daecore.memory.records.contracts import MemoryEventType
from daecore.schema_versions import MEMORY_SCHEMA_VERSION
from daecore.sqlite_identity import DatabaseIntegrityError
from tests._helpers.evidence_ids import corp_ref, mem_ref
from tests._helpers.memory_store import store_config

pytestmark = [pytest.mark.usefixtures("canonical_store_authority"), pytest.mark.ci]


def _connection() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    return conn


def _names(conn: sqlite3.Connection, kind: str) -> set[str]:
    return {
        str(row[0])
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = ?", (kind,)
        ).fetchall()
    }


def test_fresh_schema_is_exact_and_idempotent() -> None:
    conn = _connection()
    init_encrypted_schema(conn)
    before = set(conn.iterdump())

    init_encrypted_schema(conn)

    assert EXPECTED_ENCRYPTED_TABLES <= _names(conn, "table")
    assert EXPECTED_ENCRYPTED_INDEXES <= _names(conn, "index")
    assert "edges" not in _names(conn, "table")
    assert "coactivation_edges" not in _names(conn, "table")
    assert not {'conversations', 'memory_source_bindings'} & _names(conn, 'table')
    assert set(conn.iterdump()) == before
    validate_encrypted_schema(conn)


@pytest.mark.parametrize('maintenance', ['ANALYZE', 'PRAGMA optimize=0x10002'])
def test_engine_statistics_preserve_canonical_reopen(tmp_path, maintenance):
    from daecore.memory.canonical.database import CanonicalDatabase
    from tests.memory.test_projection_outbox import _event, _record

    record = _record('statistics do not change canonical evidence')
    database = CanonicalDatabase(tmp_path, b's' * 32)
    try:
        database.commit_remember(record, _event(record))
        connection = database._connection()
        connection.execute(maintenance).fetchall()
        connection.commit()
        statistics = _names(connection, 'table') & {'sqlite_stat1', 'sqlite_stat4'}
        assert 'sqlite_stat1' in statistics, 'fixture must actually create planner statistics'
    finally:
        database.close()
    reopened = CanonicalDatabase(tmp_path, b's' * 32, mode='recovery-ro')
    try:
        assert reopened.get_record(record.id).to_dict() == record.to_dict()
        validate_encrypted_schema(reopened._connection())
    finally:
        reopened.close()


def test_open_refuses_the_previous_store_layout_with_the_current_payload(tmp_path):
    from contextlib import closing

    from daecore.memory.canonical.database import CanonicalDatabase

    with closing(CanonicalDatabase(tmp_path, b's' * 32)) as database:
        conn = database._connection()
        with conn:
            conn.executemany('UPDATE daecore_meta SET value=? WHERE key=?',
                             [('36', 'encrypted_schema_version'), ('23', 'memory_schema_version')])
    with closing(CanonicalDatabase(tmp_path, b's' * 32)) as reopened:
        with pytest.raises(EncryptedSchemaMismatchError, match='store=36'):
            reopened.has_records()


def test_partial_canonical_schema_stays_refused(tmp_path):
    from daecore.memory.canonical.database import CanonicalDatabase
    from daecore.storage.database import open_encrypted_db

    path = tmp_path / 'store.enc'
    database = CanonicalDatabase(tmp_path, b's' * 32)
    try:
        assert not database.has_records()
    finally:
        database.close()
    connection = open_encrypted_db(path, b's' * 32)
    try:
        connection.execute('DROP TABLE response_writes')
        connection.commit()
    finally:
        connection.close()
    database = CanonicalDatabase(tmp_path, b's' * 32)
    try:
        with pytest.raises(EncryptedSchemaMismatchError, match='response_writes'):
            database.has_records()
    finally:
        database.close()


@pytest.mark.parametrize('store_kind', ['canonical', 'assurance'])
def test_open_rechecks_a_schema_completed_by_another_connection(tmp_path, monkeypatch, store_kind):
    from daecore.memory.canonical import database as sqlcipher_database
    from daecore.memory.canonical import store_schema
    from daecore.storage import meta_store
    from daecore.storage.database import open_encrypted_db

    if store_kind == 'canonical':
        owner = store_schema
        writer = sqlcipher_database.CanonicalDatabase(tmp_path, b'r' * 32)
        reader = sqlcipher_database.CanonicalDatabase(tmp_path, b'r' * 32)
        validator_name = 'validate_encrypted_schema'
    else:
        owner = meta_store
        writer = owner.MetaStore(tmp_path, b'r' * 32)
        reader = owner.MetaStore(tmp_path, b'r' * 32)
        validator_name = 'validate_encrypted_meta_schema'
    open_encrypted_db(writer.store_path, b'r' * 32).close()
    validate = getattr(owner, validator_name)
    completed = []

    def validate_while_other_opener_finishes(connection):
        try:
            validate(connection)
        except (EncryptedSchemaMismatchError, meta_store.EncryptedMetaSchemaMismatchError):
            if not completed:
                completed.append(True)
                writer._connection()
            raise

    monkeypatch.setattr(owner, validator_name, validate_while_other_opener_finishes)
    try:
        connection = reader._connection()
        assert completed
        validate(connection)
    finally:
        reader.close()
        writer.close()


@pytest.mark.parametrize('change', [
    {'request_digest': None}, {'request_digest': ''}, {'created_ms': 1.5},
    {'created_ms': -1}, {'outcome': ''}, {'result_json': '{}'},
    {'result_json': '{"ok":true,"tool":"remember"}'},
    {'result_json': '{"ok":true,"tool":"annotate_memory","outcome":"created"}'},
])
def test_mutation_result_rows_refuse_incomplete_identity_or_outcome(change):
    conn = _connection()
    init_encrypted_schema(conn)
    row = dict(request_digest='a' * 64, operation='remember',
               created_ms=1_800_000_000_000, outcome='created',
               result_json='{"ok":true,"tool":"remember","outcome":"created"}')
    row.update(change)
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute('INSERT INTO mutation_invocations (' + ','.join(row) + ') VALUES ('
                     + ','.join('?' for _ in row) + ')', tuple(row.values()))
    assert conn.execute('SELECT count(*) FROM mutation_invocations').fetchone()[0] == 0


def test_records_table_matches_the_single_current_coordinate_schema() -> None:
    conn = _connection()
    init_encrypted_schema(conn)

    columns = tuple(
        str(row[1]) for row in conn.execute("PRAGMA table_info(records)").fetchall()
    )

    assert columns == RECORD_COLUMNS
    assert {
        "state",
        "source",
        "confidence",
        "epistemic_class",
        "lifecycle_state",
        "validation_status",
        "action_vector",
        "memory_kind",
    }.isdisjoint(columns)


def test_fresh_schema_writes_current_versions_and_disabled_future_seams() -> None:
    conn = _connection()
    init_encrypted_schema(conn)

    metadata = dict(conn.execute("SELECT key, value FROM daecore_meta"))
    runtime = dict(conn.execute("SELECT key, value FROM runtime_state"))

    assert metadata == {
        "encrypted_schema_version": str(ENCRYPTED_SCHEMA_VERSION),
        "project_link_revision": "0",
        "memory_publication_epoch": metadata['memory_publication_epoch'],
        "memory_schema_version": str(MEMORY_SCHEMA_VERSION),
    }
    assert runtime == {}
    epoch = metadata['memory_publication_epoch']
    assert isinstance(epoch, str) and len(epoch) == 64 and set(epoch) <= set('0123456789abcdef')
    init_encrypted_schema(conn)
    assert dict(conn.execute('SELECT key, value FROM daecore_meta')) == metadata


@pytest.mark.parametrize("damage", ["old_version", "missing_table", "wrong_records", "retired_table", "missing_correction_index"])
def test_existing_noncurrent_store_is_refused_without_self_migration(damage: str) -> None:
    conn = _connection()
    init_encrypted_schema(conn)
    if damage == "old_version":
        conn.execute(
            "UPDATE daecore_meta SET value = '3' WHERE key = 'encrypted_schema_version'"
        )
    elif damage == "missing_table":
        conn.execute("DROP TABLE response_writes")
    elif damage == "retired_table":
        conn.execute("CREATE TABLE coactivation_edges (edge_id TEXT PRIMARY KEY)")
    elif damage == "missing_correction_index":
        conn.execute("DROP INDEX idx_correction_retirement_entries")
    else:
        conn.execute("ALTER TABLE records RENAME TO records_current")
        conn.execute("CREATE TABLE records (id TEXT PRIMARY KEY)")
    conn.commit()

    # A malformed external-content table may no longer be queryable by
    # iterdump. Compare the complete database bytes without reading its FTS.
    before = conn.serialize()
    with pytest.raises(EncryptedSchemaMismatchError):
        init_encrypted_schema(conn)

    assert conn.serialize() == before


def test_wrong_query_index_definition_is_refused() -> None:
    conn = _connection()
    init_encrypted_schema(conn)
    conn.execute('DROP INDEX idx_records_timeline')
    conn.execute('CREATE INDEX idx_records_timeline ON record_queries(id)')

    with pytest.raises(EncryptedSchemaMismatchError, match='index differs'):
        validate_encrypted_schema(conn)


_UNCONSTRAINED_EVENTS_DDL = """
CREATE TABLE events (
    rowid                INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id             TEXT NOT NULL UNIQUE,
    record_id            TEXT NOT NULL,
    event_type           TEXT NOT NULL,
    created_at           TEXT NOT NULL,
    reason               TEXT,
    schema_version       INTEGER NOT NULL,
    payload              TEXT NOT NULL
)
"""

@pytest.mark.parametrize(
    ("table", "legacy_ddl", "indexes"),
    [
        (
            "events",
            _UNCONSTRAINED_EVENTS_DDL,
            (
                "CREATE INDEX idx_events_record_id ON events(record_id)",
                "CREATE INDEX idx_events_created_at ON events(created_at)",
            ),
        ),
    ],
)
def test_one_unconstrained_identity_table_fails_validation_by_name(
    table: str, legacy_ddl: str, indexes: tuple[str, ...]
) -> None:
    """A store stamped current cannot hide one table without identity checks.

    The version gate is the primary fence, but a crash between table
    conversions (or a hand-edited store) can leave the stamp right and one
    table behind. Every identity-bearing contract is compared, so the refusal
    names the exact table instead of validating records and stopping.
    """
    conn = _connection()
    init_encrypted_schema(conn)
    conn.execute(f"DROP TABLE {table}")
    conn.execute(legacy_ddl)
    for statement in indexes:
        conn.execute(statement)
    conn.commit()

    with pytest.raises(EncryptedSchemaMismatchError, match=table):
        validate_encrypted_schema(conn)


@pytest.mark.parametrize(
    "statement",
    [
        (
            "INSERT INTO projection_outbox "
            "(record_id, op, enqueued_at) VALUES ('untyped', 'upsert', 't')"
        ),
        (
            "INSERT INTO record_holds VALUES "
            "('untyped', '" + "a" * 64 + "', 'quarantined', 'bad', 'r', "
            "8, 't', 't')"
        ),
        (
            "INSERT INTO query_result_links "
            "(occurrence_id, memory_id, kind, final_rank, counted) "
            "VALUES ('o', 'untyped', 'source_projection', 1, 0)"
        ),
        (
            "INSERT INTO mirror_reconcile_state "
            "(record_id, missing_readable_epochs, transient_unavailable) "
            "VALUES ('untyped', 0, 0)"
        ),
    ],
)
def test_every_satellite_reference_column_rejects_untyped_rows(
    statement: str,
) -> None:
    conn = _connection()
    init_encrypted_schema(conn)

    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(statement)


_LINK_INSERT = (
    "INSERT INTO query_result_links "
    "(occurrence_id, memory_id, revision_identity, kind, final_rank, counted) "
    "VALUES ('o', ?, ?, ?, ?, ?)"
)


@pytest.mark.parametrize(
    ("kind", "memory_id", "rank", "revision"),
    [
        ("source_projection", corp_ref("passage"), 1, "a" * 64),
        ("owned_memory", mem_ref("memory"), 11, "a" * 64),
        ("owned_memory", mem_ref("memory"), 1, None),
        ("owned_memory", mem_ref("memory"), 1, ""),
        ("owned_memory", mem_ref("memory"), 1, " " * 64),
        ("owned_memory", mem_ref("memory"), 1, "A" * 64),
        ("owned_memory", mem_ref("memory"), 1, "a" * 63),
    ],
    ids=["source-passage", "past-rank-ten", "no-wording", "blank-wording", "spaces-wording", "uppercase-wording",
         "short-wording"],
)
def test_only_a_top_ranked_saved_memory_wording_can_be_counted(kind, memory_id, rank, revision) -> None:
    conn = _connection()
    init_encrypted_schema(conn)
    conn.execute(_LINK_INSERT, (mem_ref("counted"), "a" * 64, "owned_memory", 10, 1))

    with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
        conn.execute(_LINK_INSERT, (memory_id, revision, kind, rank, 1))
    # The same result is recorded when it is not counted.
    conn.execute(_LINK_INSERT, (memory_id, revision, kind, rank, 0))


@pytest.mark.parametrize(("rank", "counted"), [(2.5, 0), ("x", 0), (1, "x")], ids=["real-rank", "text-rank", "text-flag"])
def test_a_delivered_result_keeps_whole_number_rank_and_flag(rank, counted) -> None:
    conn = _connection()
    init_encrypted_schema(conn)
    with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
        conn.execute(_LINK_INSERT, (mem_ref("memory"), "a" * 64, "owned_memory", rank, counted))


def _insert_event_row(
    conn: sqlite3.Connection,
    *,
    event_type: str,
    schema_version: int = MEMORY_SCHEMA_VERSION,
) -> None:
    conn.execute(
        'INSERT INTO events ('
        'event_id, record_id, event_type, created_at, reason, schema_version, payload'
        ') VALUES (?, ?, ?, ?, NULL, ?, ?)',
        (
            'evt_' + 'a' * 64,
            'mem_' + 'b' * 64,
            event_type,
            '2026-08-28T00:00:00Z',
            schema_version,
            '{}',
        ),
    )


@pytest.mark.parametrize('event_type', [item.value for item in MemoryEventType])
def test_events_table_accepts_each_current_event_type(event_type: str) -> None:
    conn = _connection()
    init_encrypted_schema(conn)

    _insert_event_row(conn, event_type=event_type)


@pytest.mark.parametrize('event_type', ['unknown', 'future_event'])
def test_events_table_rejects_noncurrent_event_types(event_type: str) -> None:
    conn = _connection()
    init_encrypted_schema(conn)

    with pytest.raises(sqlite3.IntegrityError):
        _insert_event_row(conn, event_type=event_type)


def test_events_table_rejects_noncurrent_payload_schema() -> None:
    conn = _connection()
    init_encrypted_schema(conn)

    with pytest.raises(sqlite3.IntegrityError):
        _insert_event_row(
            conn,
            event_type=MemoryEventType.CREATED.value,
            schema_version=MEMORY_SCHEMA_VERSION - 1,
        )


def test_unowned_auxiliary_table_is_outside_the_current_store_contract() -> None:
    conn = _connection()
    init_encrypted_schema(conn)
    conn.execute(
        'CREATE TABLE foreign_auxiliary ('
        'id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT NOT NULL, '
        'kind TEXT NOT NULL, payload TEXT NOT NULL)'
    )
    conn.execute(
        'CREATE INDEX idx_foreign_auxiliary_timestamp '
        'ON foreign_auxiliary(timestamp)'
    )
    conn.commit()

    with pytest.raises(EncryptedSchemaMismatchError, match='foreign_auxiliary'):
        validate_encrypted_schema(conn)


@pytest.mark.parametrize(
    ("statement", "pattern"),
    [
        (
            "CREATE TRIGGER hostile AFTER INSERT ON records BEGIN "
            "DELETE FROM events; END",
            "triggers.*hostile",
        ),
        ("CREATE VIEW leaked_records AS SELECT * FROM records", "views.*leaked_records"),
        ("CREATE INDEX extra_index ON records(updated_at)", "indexes.*extra_index"),
    ],
)
def test_store_refuses_unowned_schema_objects(
    statement: str,
    pattern: str,
) -> None:
    conn = _connection()
    init_encrypted_schema(conn)
    conn.execute(statement)
    conn.commit()

    with pytest.raises(EncryptedSchemaMismatchError, match=pattern):
        validate_encrypted_schema(conn)


def test_validator_checks_existing_rows_not_only_table_text() -> None:
    conn = _connection()
    init_encrypted_schema(conn)
    conn.execute('PRAGMA ignore_check_constraints = ON')
    conn.execute(
        "INSERT INTO mirror_reconcile_state "
        "(record_id, missing_readable_epochs, transient_unavailable) "
        "VALUES ('untyped', 0, 0)"
    )
    conn.commit()
    conn.execute('PRAGMA ignore_check_constraints = OFF')

    with pytest.raises(DatabaseIntegrityError, match='CHECK constraint failed'):
        validate_encrypted_schema(conn)


@pytest.mark.parametrize("version", ["3", "7", "999"])
def test_every_noncurrent_store_is_refused_by_the_single_version_gate(
    version: str,
) -> None:
    conn = _connection()
    init_encrypted_schema(conn)
    conn.execute(
        "UPDATE daecore_meta SET value = ? WHERE key = 'encrypted_schema_version'",
        (version,),
    )
    conn.commit()

    with pytest.raises(EncryptedSchemaMismatchError) as caught:
        validate_encrypted_schema(conn)
    message = str(caught.value)
    assert f"store={version}" in message
    assert "only opens the current store schema" in message


@pytest.mark.parametrize('column', ['invalid_at', 'superseded_by'])
def test_pending_winner_constraint_rejects_a_closed_or_superseded_revision(tmp_path, column) -> None:
    from contextlib import closing

    from daecore.memory.records.schema import format_time
    from daecore.memory.store import MemoryStore
    from daecore.storage.database import DB_ERRORS
    from tests._helpers.evidence_ids import mem_ref

    with closing(MemoryStore(store_config(tmp_path), encryption_key=b'p' * 32)) as store:
        record = store.remember('An uncommitted replacement.').record
        conn = store.database._connection()
        conn.execute('UPDATE records SET pending_winner_for = ? WHERE id = ?',
                     (mem_ref('correction-target'), record.id))
        conn.commit()
        value = format_time(record.created_at) if column == 'invalid_at' else mem_ref('winner')
        with pytest.raises(DB_ERRORS, match='CHECK constraint failed'):
            conn.execute(f'UPDATE records SET {column} = ? WHERE id = ?', (value, record.id))
        conn.rollback()


def test_payload_dates_do_not_impose_one_clock_across_installations(tmp_path) -> None:
    from contextlib import closing
    from datetime import UTC, datetime

    from daecore.memory.store import MemoryStore

    with closing(MemoryStore(store_config(tmp_path), encryption_key=b't' * 32)) as store:
        record = store.remember('A same-second correction.', now=datetime(2026, 1, 1, tzinfo=UTC)).record
        conn = store.database._connection()
        conn.execute('UPDATE records SET invalid_at = ? WHERE id = ?', ('2026-01-01T00:00:00.000001Z', record.id))
        conn.commit()
        # The event-aware local write boundary owns chronology. A SQL CHECK
        # on these two dates would reject a valid retirement after receipt
        # from an ahead-of-clock source; transfer tests cover that real path.
        conn.execute('UPDATE records SET created_at = ?, invalid_at = ? WHERE id = ?',
                     ('2026-01-01T00:00:00.000001Z', '2026-01-01T00:00:00Z', record.id))
        assert tuple(conn.execute('SELECT created_at, invalid_at FROM records WHERE id=?',
                                  (record.id,)).fetchone()) == (
            '2026-01-01T00:00:00.000001Z', '2026-01-01T00:00:00Z')
        conn.rollback()
