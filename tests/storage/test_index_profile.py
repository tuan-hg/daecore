from __future__ import annotations

import pytest

pytestmark = pytest.mark.usefixtures('generation_publication_authority')


def test_profile_reads_during_a_payload_catalog_write(tmp_path):
    from daecore.storage.database import open_encrypted_db
    from daecore.storage.index import chunk_projection, connections, profiles
    from daecore.storage.index.key import key_for_open

    path = tmp_path / 'index.db'
    writer = connections.open_db(path)
    try:
        chunk_projection.init_schema(writer, embed_dim=3)
        writer.commit()
        catalog = writer.payloads.catalog.path
        key = key_for_open(logical_base=path, resolved_path=path)
        held = open_encrypted_db(catalog, key, durability='full')
        try:
            held.execute('BEGIN IMMEDIATE')
            profile = profiles.read_index_profile(path)
            assert profile.exists and profile.chunk_count == 0
            assert held.in_transaction
        finally:
            held.rollback()
            held.close()
    finally:
        writer.close()


def test_profile_can_diagnose_an_old_layout_without_claiming_corpus_columns(tmp_path):
    from daecore.storage.index import connections, metadata, profiles

    base = tmp_path / 'old.enc'
    conn = connections.open_db(base)
    try:
        conn.execute('CREATE TABLE chunks (id TEXT, source TEXT)')
        conn.execute("INSERT INTO chunks VALUES ('old-row', 'docs')")
        metadata.set_meta(conn, 'schema_version', '1')
        conn.commit()
        profile = profiles.read_index_profile(base)
        assert profile.exists and profile.schema_version == '1'
        assert profile.chunk_count == 1 and profile.corpus_columns is False
        assert [row[1] for row in conn.execute('PRAGMA table_info(chunks)')] == ['id', 'source']
    finally:
        conn.close()


def test_index_profile_reads_identity_and_metadata_from_one_generation(tmp_path):
    from daecore.storage.index import chunk_projection, connections, metadata, profiles, schema
    from daecore.storage.index.generations import candidates, publication

    base = tmp_path / 'index.db'
    generation = candidates.begin_generation(base)
    conn = connections.open_db(generation)
    try:
        chunk_projection.init_schema(conn, embed_dim=3)
        metadata.set_meta(conn, 'embedder_model', 'test/embedder')
        metadata.set_meta(conn, 'embedder_dim', '3')
        metadata.set_meta(conn, 'config_hash', 'config-abc')
        metadata.set_meta(conn, 'indexed_at', '123.5')
        metadata.set_meta(conn, 'last_index_duration_ms', '456.0')
        conn.commit()
    finally:
        conn.close()
    publication.commit_generation(base, generation)

    profile = profiles.read_index_profile(base)

    assert profile.index_path == base
    assert profile.resolved_index_path == generation
    assert profile.generation == 1
    assert profile.exists is True
    assert profile.chunk_count == 0
    assert profile.embedder_model == 'test/embedder'
    assert profile.embedder_dim == '3'
    assert profile.index_config_hash == 'config-abc'
    assert profile.schema_version == str(schema.SCHEMA_VERSION)
    assert profile.indexed_at == '123.5'
    assert profile.last_index_duration_ms == '456.0'
    assert profile.corpus_columns is True


def test_index_profile_carries_the_pointer_flip_timestamp(tmp_path):
    """``pointer_created_at`` is the recorded flip time, not a derived guess.

    Fault model: the field is fabricated from the generation file's mtime or
    from ``time.time()`` at read time. Both would look plausible while
    reporting when the FILE was written rather than when the pointer that
    published it was installed — the observable an operator needs to reason
    about "how long has this generation been served". Exact equality with the
    on-disk pointer record kills both substitutions.
    """
    import json

    from daecore.storage.index import chunk_projection, connections, pointer, profiles
    from daecore.storage.index.generations import candidates, publication

    base = tmp_path / 'index.db'
    generation = candidates.begin_generation(base)
    conn = connections.open_db(generation)
    try:
        chunk_projection.init_schema(conn, embed_dim=3)
        conn.commit()
    finally:
        conn.close()
    publication.commit_generation(base, generation)

    recorded = json.loads(
        pointer.pointer_path(base).read_text(encoding='utf-8')
    )['created_at']

    profile = profiles.read_index_profile(base)

    assert profile.pointer_created_at == recorded


def test_index_profile_uses_the_timestamp_bound_to_its_generation_snapshot(tmp_path):
    """A later pointer flip cannot relabel an already-pinned profile."""
    from daecore.storage.index import chunk_projection, connections, pointer, profiles
    from daecore.storage.index.generations import candidates, publication

    base = tmp_path / 'index.db'
    first = candidates.begin_generation(base)
    conn = connections.open_db(first)
    try:
        chunk_projection.init_schema(conn, embed_dim=3)
        conn.commit()
    finally:
        conn.close()
    publication.commit_generation(base, first)
    snapshot = pointer.capture_generation_snapshot(base)
    first_created_at = pointer.read_pointer(base).created_at

    second = candidates.begin_generation(base)
    conn = connections.open_db(second)
    try:
        chunk_projection.init_schema(conn, embed_dim=3)
        conn.commit()
    finally:
        conn.close()
    publication.commit_generation(base, second)

    profile = profiles.read_index_profile(base, snapshot=snapshot)

    assert profile.generation == 1
    assert profile.pointer_created_at == first_created_at
    assert profile.pointer_created_at != pointer.read_pointer(base).created_at


def test_index_profile_has_no_flip_timestamp_without_a_pointer(tmp_path):
    """A direct isolated index has never been flipped; the field stays None.

    Fault model: a direct database reports ``0.0`` (which renders as the epoch)
    or raises because the pointer read was not tolerant of an unactivated base.
    """
    from daecore.storage.index import chunk_projection, connections, profiles

    base = tmp_path / 'index.db'
    conn = connections.open_db(base)
    try:
        chunk_projection.init_schema(conn, embed_dim=3)
        conn.commit()
    finally:
        conn.close()

    profile = profiles.read_index_profile(base)

    assert profile.exists is True
    assert profile.generation is None
    assert profile.pointer_created_at is None


def test_index_profile_reads_committed_wal_state_from_active_generation(tmp_path):
    from daecore.storage.index import chunk_projection, connections, metadata, profiles
    from daecore.storage.index.generations import candidates, publication

    base = tmp_path / 'index.db'
    generation = candidates.begin_generation(base)
    conn = connections.open_db(generation)
    try:
        chunk_projection.init_schema(conn, embed_dim=3)
        metadata.set_meta(conn, 'config_hash', 'published')
        conn.commit()
        conn.execute('PRAGMA wal_checkpoint(TRUNCATE)')
    finally:
        conn.close()
    publication.commit_generation(base, generation)

    writer = connections.open_db(generation)
    try:
        metadata.set_meta(writer, 'config_hash', 'projected')
        writer.commit()
        wal_path = generation.with_name(f'{generation.name}-wal')
        assert wal_path.stat().st_size > 0

        profile = profiles.read_index_profile(base)
    finally:
        writer.close()

    assert profile.index_config_hash == 'projected'
