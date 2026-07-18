from __future__ import annotations

import pytest

pytestmark = pytest.mark.usefixtures('generation_publication_authority')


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
