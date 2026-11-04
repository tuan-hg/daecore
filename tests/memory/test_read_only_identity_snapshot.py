"""Read-only identity admits and hashes exactly the same SQLite snapshot."""
from contextlib import closing

import pytest

from daecore import sqlite_identity
from daecore.memory.canonical.database import CanonicalDatabase
from daecore.storage.database import (
    DB_OPERATIONAL_ERRORS,
    EncryptedDbUnavailable,
    open_encrypted_db,
)
from tests._helpers.crypto import TEST_KEY
from tests._helpers.records import commit_test_records, make_record


@pytest.fixture
def seeded_store(tmp_path, canonical_store_authority):
    with closing(CanonicalDatabase(tmp_path / 'store', TEST_KEY)) as writer:
        first = make_record('A canonical record before identity capture.')
        commit_test_records(writer, [first])
        yield writer, first


def test_read_only_identity_checks_integrity_once_inside_its_snapshot(seeded_store, monkeypatch):
    writer, _ = seeded_store
    original = sqlite_identity.require_database_integrity
    checks = []

    def observed(conn):
        checks.append(conn.in_transaction)
        original(conn)
        # A denied write outside a transaction can start an implicit one;
        # probe only inside the read transaction being verified here.
        if conn.in_transaction:
            with pytest.raises(DB_OPERATIONAL_ERRORS, match='readonly|read-only'):
                conn.execute('DELETE FROM records')

    monkeypatch.setattr(sqlite_identity, 'require_database_integrity', observed)
    with closing(CanonicalDatabase(writer.memory_dir, TEST_KEY, mode='recovery-ro')) as reader:
        result = reader.read_identity_snapshot()
    assert checks == [True]
    assert result['record_count'] == result['projection_outbox_count'] == 1
    assert len(result['semantic_sha256']) == 64
    assert len(writer.read_records()) == 1


def test_a_concurrent_commit_is_seen_only_by_the_next_identity(seeded_store, monkeypatch):
    writer, _ = seeded_store
    with closing(CanonicalDatabase(writer.memory_dir, TEST_KEY, mode='recovery-ro')) as reader:
        before = reader.read_identity_snapshot()
        original = sqlite_identity.require_database_integrity
        checked = []

        def commit_after_check(conn):
            original(conn)
            if not checked:
                checked.append(True)
                commit_test_records(writer, [make_record('Committed after the identity read was pinned.')])

        monkeypatch.setattr(sqlite_identity, 'require_database_integrity', commit_after_check)
        pinned = reader.read_identity_snapshot()
        later = reader.read_identity_snapshot()
    assert checked == [True]
    assert pinned == before
    assert later['record_count'] == later['projection_outbox_count'] == 2
    assert later['semantic_sha256'] != before['semantic_sha256']


def test_a_later_damaged_row_cannot_reuse_earlier_integrity(seeded_store, monkeypatch):
    writer, first = seeded_store
    original = sqlite_identity.require_database_integrity
    damaged = []

    def damage_after_check(conn):
        original(conn)
        if not damaged:
            with closing(open_encrypted_db(writer.store_path, TEST_KEY)) as outsider:
                outsider.execute('PRAGMA ignore_check_constraints=ON')
                outsider.execute("UPDATE records SET tier_mode='unknown-mode' WHERE id=?", (first.id,))
                outsider.commit()
            damaged.append(True)

    monkeypatch.setattr(sqlite_identity, 'require_database_integrity', damage_after_check)
    with closing(CanonicalDatabase(writer.memory_dir, TEST_KEY, mode='recovery-ro')) as reader:
        pinned = reader.read_identity_snapshot()
        assert damaged == [True] and pinned['record_count'] == 1
        with pytest.raises(sqlite_identity.DatabaseIntegrityError, match='CHECK constraint failed in records'):
            reader.read_identity_snapshot()


def test_read_only_identity_never_creates_a_missing_store(tmp_path):
    directory = tmp_path / 'absent'
    with closing(CanonicalDatabase(directory, TEST_KEY, mode='recovery-ro')) as reader:
        with pytest.raises(EncryptedDbUnavailable):
            reader.read_identity_snapshot()
    assert not directory.exists()


def test_a_schema_change_is_checked_on_each_read_only_identity(seeded_store):
    writer, _ = seeded_store
    from daecore.memory.canonical.store_schema import EncryptedSchemaMismatchError

    with closing(CanonicalDatabase(writer.memory_dir, TEST_KEY, mode='recovery-ro')) as reader:
        assert reader.read_identity_snapshot()['record_count'] == 1
        with closing(open_encrypted_db(writer.store_path, TEST_KEY)) as outsider:
            outsider.execute('DROP INDEX idx_records_origin')
            outsider.commit()
        with pytest.raises(EncryptedSchemaMismatchError):
            reader.read_identity_snapshot()
