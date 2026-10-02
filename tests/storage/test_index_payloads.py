"""Generation staging cannot publish references before their immutable bytes."""
from __future__ import annotations

import hashlib

import pytest

from daecore.storage.database import open_encrypted_db
from daecore.storage.index import payloads as index_payloads
from daecore.storage.index.errors import SchemaMismatchError
from daecore.storage.index.payloads import IndexPayloads

KEY = bytes(range(32))


@pytest.fixture
def generation(tmp_path):
    path = tmp_path / 'index.db.gen-0001'
    conn = open_encrypted_db(path, KEY)
    try:
        with IndexPayloads(conn, path, KEY, initialize=True) as owner:
            conn.execute('CREATE TABLE selected_payloads(reference BLOB PRIMARY KEY)')
            conn.commit()
            yield conn, owner
    finally:
        conn.close()


def test_pending_payload_is_readable_to_its_writer_only(generation):
    conn, owner = generation
    reference = owner.stage(b'not yet committed')
    assert owner.read([reference, reference]) == [b'not yet committed'] * 2
    other = open_encrypted_db(owner.path, KEY, mode='recovery-ro')
    try:
        with IndexPayloads(other, owner.path, KEY, readonly=True) as reader:
            with pytest.raises(SchemaMismatchError, match='missing shared data'):
                reader.read([reference])
            conn.execute('INSERT INTO selected_payloads VALUES(?)', (reference,))
            owner.flush()
            conn.commit()
            assert reader.read([reference]) == [b'not yet committed']
    finally:
        other.close()


def test_rollback_discards_only_unflushed_bytes(generation, monkeypatch):
    conn, owner = generation
    monkeypatch.setattr(index_payloads, 'STAGING_BYTES', 8)
    first = owner.stage(b'12345678')
    second = owner.stage(b'new')
    conn.execute('INSERT INTO selected_payloads VALUES(?)', (first,))
    conn.rollback()
    owner.rollback()
    assert not conn.execute('SELECT 1 FROM selected_payloads').fetchone()
    assert owner.read([first]) == [b'12345678']
    with pytest.raises(SchemaMismatchError, match='missing shared data'):
        owner.read([second])


def test_staging_limit_does_not_limit_accepted_payload_size(generation, monkeypatch):
    _, owner = generation
    monkeypatch.setattr(index_payloads, 'STAGING_BYTES', 8)
    value = b'large existing input' * 10
    reference = owner.stage(value)
    assert not owner._pending
    assert owner.read([reference]) == [value]


def test_many_payloads_remain_batched_and_ordered(generation):
    _, owner = generation
    values = [str(n).encode() for n in range(1400)]
    references = [owner.stage(value) for value in values]
    owner.flush()
    assert owner.read([*references, references[0]]) == [*values, values[0]]
    assert owner._pending_bytes == 0
    assert references[0] == hashlib.sha256(values[0]).digest()


def test_binding_identity_cannot_redirect_to_another_valid_catalog(generation):
    conn, owner = generation
    conn.execute('UPDATE shared_payloads SET catalog_identity=?', ('0' * 32,))
    conn.commit()
    with pytest.raises(SchemaMismatchError, match='different shared retrieval catalog'):
        IndexPayloads(conn, owner.path, KEY)


def test_explicit_readonly_owner_refuses_staging_and_flush(generation):
    _, owner = generation
    conn = open_encrypted_db(owner.path, KEY, mode='recovery-ro')
    try:
        with IndexPayloads(conn, owner.path, KEY, readonly=True) as reader:
            with pytest.raises(RuntimeError, match='read-only'):
                reader.stage(b'no')
            with pytest.raises(RuntimeError, match='read-only'):
                reader.flush()
    finally:
        conn.close()


def test_reuse_across_encryption_keys_copies_into_the_new_catalog(generation, tmp_path):
    from daecore.storage.database import EncryptedDbUnavailable

    _, source = generation
    value = b'exact bytes survive a key change'
    reference = source.stage(value)
    source.flush()
    target_path = tmp_path / 'new-key.db'
    new_key = bytes(reversed(KEY))
    target = open_encrypted_db(target_path, new_key)
    try:
        with IndexPayloads(target, target_path, new_key, initialize=True) as owner:
            target.commit()
            assert owner.reuse(source, [reference]) == [value]
            assert owner.catalog.identity != source.catalog.identity
            assert owner.read([reference]) == [value]
            catalog_path = owner.catalog.path
    finally:
        target.close()
    # The new catalog opens only under the new key, and its owner reopens bound to it.
    with pytest.raises(EncryptedDbUnavailable):
        open_encrypted_db(catalog_path, KEY, mode='recovery-ro')
    reopened = open_encrypted_db(target_path, new_key, mode='recovery-ro')
    try:
        with IndexPayloads(reopened, target_path, new_key, readonly=True) as owner:
            assert owner.catalog.path == catalog_path
            assert owner.catalog.identity != source.catalog.identity
    finally:
        reopened.close()
