from __future__ import annotations

import pytest

pytestmark = pytest.mark.usefixtures('generation_publication_authority')


def test_profile_reads_during_a_payload_catalog_write(tmp_path):
    from daecore import storage
    from daecore.storage.encrypted import open_encrypted_db
    from daecore.storage.index_key import key_for_open

    path = tmp_path / 'index.db'
    writer = storage.open_db(path)
    try:
        storage.init_schema(writer, embed_dim=3)
        writer.commit()
        catalog = writer.payloads.catalog.path
        key = key_for_open(logical_base=path, resolved_path=path)
        held = open_encrypted_db(catalog, key, durability='full')
        try:
            held.execute('BEGIN IMMEDIATE')
            profile = storage.read_index_profile(path)
            assert profile.exists and profile.chunk_count == 0
            assert held.in_transaction
        finally:
            held.rollback()
            held.close()
    finally:
        writer.close()


def test_profile_can_diagnose_an_old_layout_without_claiming_corpus_counts(tmp_path):
    from daecore import storage

    base = tmp_path / 'old.enc'
    conn = storage.open_db(base)
    try:
        conn.execute('CREATE TABLE chunks (id TEXT, source TEXT)')
        conn.execute("INSERT INTO chunks VALUES ('old-row', 'docs')")
        storage.set_meta(conn, 'schema_version', '1')
        conn.commit()
        profile = storage.read_index_profile(base)
        assert profile.exists and profile.schema_version == '1'
        assert profile.chunk_count == 1 and profile.corpus_chunk_count is None
        assert profile.source_counts == {'docs': 1}
        assert [row[1] for row in conn.execute('PRAGMA table_info(chunks)')] == ['id', 'source']
    finally:
        conn.close()


def test_index_profile_reads_identity_and_metadata_from_one_generation(tmp_path):
    from daecore import storage
    from daecore.storage import index_generations as generations

    base = tmp_path / 'index.db'
    generation = generations.begin_generation(base)
    conn = storage.open_db(generation)
    try:
        storage.init_schema(conn, embed_dim=3)
        storage.set_meta(conn, 'embedder_model', 'test/embedder')
        storage.set_meta(conn, 'embedder_dim', '3')
        storage.set_meta(conn, 'config_hash', 'config-abc')
        storage.set_meta(conn, 'indexed_at', '123.5')
        storage.set_meta(conn, 'last_index_duration_ms', '456.0')
        conn.commit()
    finally:
        conn.close()
    generations.commit_generation(base, generation)

    profile = storage.read_index_profile(base)

    assert profile.index_path == base
    assert profile.resolved_index_path == generation
    assert profile.generation == 1
    assert profile.exists is True
    assert profile.chunk_count == 0
    assert profile.embedder_model == 'test/embedder'
    assert profile.embedder_dim == '3'
    assert profile.index_config_hash == 'config-abc'
    assert profile.schema_version == str(storage.SCHEMA_VERSION)
    assert profile.indexed_at == '123.5'
    assert profile.last_index_duration_ms == '456.0'
    assert profile.source_counts == {}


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

    from daecore import storage
    from daecore.storage import index_generations as generations

    base = tmp_path / 'index.db'
    generation = generations.begin_generation(base)
    conn = storage.open_db(generation)
    try:
        storage.init_schema(conn, embed_dim=3)
        conn.commit()
    finally:
        conn.close()
    generations.commit_generation(base, generation)

    recorded = json.loads(
        generations.pointer_path(base).read_text(encoding='utf-8')
    )['created_at']

    profile = storage.read_index_profile(base)

    assert profile.pointer_created_at == recorded


def test_index_profile_uses_the_timestamp_bound_to_its_generation_snapshot(tmp_path):
    """A later pointer flip cannot relabel an already-pinned profile."""
    from daecore import storage
    from daecore.storage import index_generations as generations

    base = tmp_path / 'index.db'
    first = generations.begin_generation(base)
    conn = storage.open_db(first)
    try:
        storage.init_schema(conn, embed_dim=3)
        conn.commit()
    finally:
        conn.close()
    generations.commit_generation(base, first)
    snapshot = generations.capture_generation_snapshot(base)
    first_created_at = generations.read_pointer(base).created_at

    second = generations.begin_generation(base)
    conn = storage.open_db(second)
    try:
        storage.init_schema(conn, embed_dim=3)
        conn.commit()
    finally:
        conn.close()
    generations.commit_generation(base, second)

    profile = storage.read_index_profile(base, snapshot=snapshot)

    assert profile.generation == 1
    assert profile.pointer_created_at == first_created_at
    assert profile.pointer_created_at != generations.read_pointer(base).created_at


def test_index_profile_has_no_flip_timestamp_without_a_pointer(tmp_path):
    """A direct isolated index has never been flipped; the field stays None.

    Fault model: a direct database reports ``0.0`` (which renders as the epoch)
    or raises because the pointer read was not tolerant of an unactivated base.
    """
    from daecore import storage

    base = tmp_path / 'index.db'
    conn = storage.open_db(base)
    try:
        storage.init_schema(conn, embed_dim=3)
        conn.commit()
    finally:
        conn.close()

    profile = storage.read_index_profile(base)

    assert profile.exists is True
    assert profile.generation is None
    assert profile.pointer_created_at is None


def test_index_profile_reads_committed_wal_state_from_active_generation(tmp_path):
    from daecore import storage
    from daecore.storage import index_generations as generations

    base = tmp_path / 'index.db'
    generation = generations.begin_generation(base)
    conn = storage.open_db(generation)
    try:
        storage.init_schema(conn, embed_dim=3)
        storage.set_meta(conn, 'config_hash', 'published')
        conn.commit()
        conn.execute('PRAGMA wal_checkpoint(TRUNCATE)')
    finally:
        conn.close()
    generations.commit_generation(base, generation)

    writer = storage.open_db(generation)
    try:
        storage.set_meta(writer, 'config_hash', 'projected')
        writer.commit()
        wal_path = generation.with_name(f'{generation.name}-wal')
        assert wal_path.stat().st_size > 0

        profile = storage.read_index_profile(base)
    finally:
        writer.close()

    assert profile.index_config_hash == 'projected'
