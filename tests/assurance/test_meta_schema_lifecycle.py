"""Fresh provisioning and exact-version refusal for ``meta.enc``."""
from __future__ import annotations

import pytest

pytestmark = pytest.mark.usefixtures("canonical_store_authority")


def _stamp_version(path, master_key: bytes, version: str) -> None:
    from daecore.security.key_material import derive_meta_key
    from daecore.storage.database.encrypted import open_encrypted_db
    from daecore.storage.encrypted_meta_schema import META_DDL

    connection = open_encrypted_db(path / "meta.enc", derive_meta_key(master_key))
    try:
        connection.execute(META_DDL)
        connection.execute(
            "INSERT INTO daecore_meta(key, value) VALUES (?, ?)",
            ("encrypted_meta_schema_version", version),
        )
        connection.commit()
    finally:
        connection.close()


@pytest.mark.parametrize("old_version", ["1", "2", "3", "4"])
def test_pre_release_schema_versions_are_refused_without_compatibility(
    tmp_path,
    old_version: str,
) -> None:
    from daecore.security.key_material import derive_meta_key
    from daecore.storage.database.encrypted import open_encrypted_db
    from daecore.storage.encrypted_meta_schema import EncryptedMetaSchemaMismatchError
    from daecore.storage.meta_store import open_meta_store

    master_key = b"o" * 32
    _stamp_version(tmp_path, master_key, old_version)

    store = open_meta_store(tmp_path, master_key)
    try:
        with pytest.raises(EncryptedMetaSchemaMismatchError, match=f"store={old_version}"):
            store.assurance_ledger().events()
    finally:
        store.close()

    connection = open_encrypted_db(
        tmp_path / "meta.enc",
        derive_meta_key(master_key),
        mode="recovery-ro",
    )
    try:
        assert connection.execute(
            "SELECT value FROM daecore_meta WHERE key='encrypted_meta_schema_version'"
        ).fetchone()[0] == old_version
        assert connection.execute(
            "SELECT count(*) FROM sqlite_master "
            "WHERE type='table' AND name='assurance_ledger'"
        ).fetchone()[0] == 0
    finally:
        connection.close()


def test_unknown_future_schema_is_not_rewritten_or_partially_provisioned(tmp_path) -> None:
    from daecore.security.key_material import derive_meta_key
    from daecore.storage.database.encrypted import open_encrypted_db
    from daecore.storage.encrypted_meta_schema import EncryptedMetaSchemaMismatchError
    from daecore.storage.meta_store import open_meta_store

    master_key = b"n" * 32
    _stamp_version(tmp_path, master_key, "99")

    store = open_meta_store(tmp_path, master_key)
    try:
        with pytest.raises(EncryptedMetaSchemaMismatchError, match="store=99"):
            store.assurance_ledger().events()
    finally:
        store.close()

    connection = open_encrypted_db(
        tmp_path / "meta.enc",
        derive_meta_key(master_key),
        mode="recovery-ro",
    )
    try:
        assert connection.execute(
            "SELECT value FROM daecore_meta WHERE key='encrypted_meta_schema_version'"
        ).fetchone()[0] == "99"
        assert connection.execute(
            "SELECT count(*) FROM sqlite_master "
            "WHERE type='table' AND name='assurance_ledger'"
        ).fetchone()[0] == 0
    finally:
        connection.close()


def test_fresh_store_provisions_exact_current_inventory(tmp_path) -> None:
    from daecore.storage.encrypted_meta_schema import (
        ENCRYPTED_META_SCHEMA_VERSION,
        EXPECTED_ENCRYPTED_META_TABLES,
        EXPECTED_META_COLUMNS,
    )
    from daecore.storage.meta_store import open_meta_store

    store = open_meta_store(tmp_path, b"f" * 32)
    try:
        assert not store.assurance_ledger().events()
        connection = store._connection()
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert tables == EXPECTED_ENCRYPTED_META_TABLES | {"sqlite_sequence"}
        assert set(EXPECTED_META_COLUMNS) == EXPECTED_ENCRYPTED_META_TABLES
        assert "archon_global" not in tables
        assert "chain_anchors" not in tables
        assert "assurance_chain_checkpoints" not in tables
        breach_columns = {
            str(row[1])
            for row in connection.execute(
                'PRAGMA table_info("assurance_breach_state")'
            ).fetchall()
        }
        assert "acknowledged_at" not in breach_columns
        assert connection.execute(
            "SELECT value FROM daecore_meta WHERE key='encrypted_meta_schema_version'"
        ).fetchone()[0] == str(ENCRYPTED_META_SCHEMA_VERSION)
        assert ENCRYPTED_META_SCHEMA_VERSION == 5
    finally:
        store.close()


def test_failed_fresh_provisioning_rolls_back_all_managed_tables(
    tmp_path,
    monkeypatch,
) -> None:
    from daecore_core import sqlcipher

    from daecore.assurance import schema as assurance_schema
    from daecore.operations.contract import Authority, Effect
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import domain_authority_scope
    from daecore.storage import encrypted_meta_schema as schema
    from daecore.storage.database.encrypted import open_encrypted_db

    connection = open_encrypted_db(tmp_path / "meta.enc", b"z" * 32)
    try:
        monkeypatch.setattr(
            assurance_schema,
            "ASSURANCE_DDL",
            (assurance_schema.ASSURANCE_LEDGER_DDL, "THIS IS NOT VALID SQL"),
        )
        with domain_authority_scope(
            internal_operation_type=INTERNAL_OPERATION_TYPES["canonical-store-mutation"],
            authority=Authority.CANONICAL_STORE,
            effect=Effect.MUTATE,
        ):
            with pytest.raises(sqlcipher.OperationalError, match="syntax error"):
                schema.init_encrypted_meta_schema(connection)

        managed = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert not (managed & schema.EXPECTED_ENCRYPTED_META_TABLES)
    finally:
        connection.close()


def test_current_version_with_wrong_table_shape_fails_closed(tmp_path) -> None:
    from daecore.security.key_material import derive_meta_key
    from daecore.storage.database.encrypted import open_encrypted_db
    from daecore.storage.encrypted_meta_schema import EncryptedMetaSchemaMismatchError
    from daecore.storage.meta_store import open_meta_store

    master_key = b"s" * 32
    store = open_meta_store(tmp_path, master_key)
    store.assurance_ledger().events()
    store.close()

    connection = open_encrypted_db(tmp_path / "meta.enc", derive_meta_key(master_key))
    try:
        connection.execute("DROP TABLE assurance_monitor_state")
        connection.execute(
            "CREATE TABLE assurance_monitor_state ("
            "health_id TEXT NOT NULL, scope_ref TEXT NOT NULL, "
            "PRIMARY KEY (health_id, scope_ref))"
        )
        connection.commit()
    finally:
        connection.close()

    reopened = open_meta_store(tmp_path, master_key)
    try:
        with pytest.raises(EncryptedMetaSchemaMismatchError, match="table shape"):
            reopened.assurance_ledger().events()
    finally:
        reopened.close()


def test_current_version_missing_table_is_not_silently_recreated(tmp_path) -> None:
    from daecore.security.key_material import derive_meta_key
    from daecore.storage.database.encrypted import open_encrypted_db
    from daecore.storage.encrypted_meta_schema import EncryptedMetaSchemaMismatchError
    from daecore.storage.meta_store import open_meta_store

    master_key = b"t" * 32
    store = open_meta_store(tmp_path, master_key)
    store.assurance_ledger().events()
    store.close()

    connection = open_encrypted_db(tmp_path / "meta.enc", derive_meta_key(master_key))
    try:
        connection.execute("DROP TABLE assurance_schedule_state")
        connection.commit()
    finally:
        connection.close()

    reopened = open_meta_store(tmp_path, master_key)
    try:
        with pytest.raises(EncryptedMetaSchemaMismatchError, match="missing required tables"):
            reopened.assurance_ledger().events()
    finally:
        reopened.close()


@pytest.mark.parametrize("table", ["checkpoints", "merkle_roots"])
def test_current_version_validates_proof_table_shapes(tmp_path, table) -> None:
    from daecore.security.key_material import derive_meta_key
    from daecore.storage.database.encrypted import open_encrypted_db
    from daecore.storage.encrypted_meta_schema import EncryptedMetaSchemaMismatchError
    from daecore.storage.meta_store import open_meta_store

    master_key = b"u" * 32
    store = open_meta_store(tmp_path, master_key)
    store.assurance_ledger().events()
    store.close()
    connection = open_encrypted_db(tmp_path / "meta.enc", derive_meta_key(master_key))
    try:
        connection.execute(f'ALTER TABLE "{table}" ADD COLUMN stray TEXT')
        connection.commit()
    finally:
        connection.close()

    reopened = open_meta_store(tmp_path, master_key)
    try:
        with pytest.raises(EncryptedMetaSchemaMismatchError, match="table shape"):
            reopened.assurance_ledger().events()
    finally:
        reopened.close()


def test_current_version_refuses_an_unowned_declared_index(tmp_path) -> None:
    from daecore.security.key_material import derive_meta_key
    from daecore.storage.database.encrypted import open_encrypted_db
    from daecore.storage.encrypted_meta_schema import EncryptedMetaSchemaMismatchError
    from daecore.storage.meta_store import open_meta_store

    master_key = b"v" * 32
    store = open_meta_store(tmp_path, master_key)
    store.assurance_ledger().events()
    store.close()
    connection = open_encrypted_db(tmp_path / "meta.enc", derive_meta_key(master_key))
    try:
        connection.execute(
            "CREATE INDEX stray_assurance_index ON assurance_ledger(scope_ref)"
        )
        connection.commit()
    finally:
        connection.close()

    reopened = open_meta_store(tmp_path, master_key)
    try:
        with pytest.raises(EncryptedMetaSchemaMismatchError, match="unsupported indexes"):
            reopened.assurance_ledger().events()
    finally:
        reopened.close()


def test_current_version_allows_sqlite_internal_statistics_tables(tmp_path) -> None:
    from daecore.storage.meta_store import open_meta_store

    master_key = b"w" * 32
    store = open_meta_store(tmp_path, master_key)
    try:
        connection = store._connection()
        connection.execute("ANALYZE")
        connection.commit()
        assert connection.execute(
            "SELECT count(*) FROM sqlite_master "
            "WHERE type='table' AND name='sqlite_stat1'"
        ).fetchone()[0] == 1
    finally:
        store.close()

    reopened = open_meta_store(tmp_path, master_key)
    try:
        assert reopened.assurance_ledger().events() == ()
    finally:
        reopened.close()
