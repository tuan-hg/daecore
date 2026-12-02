from __future__ import annotations

import json
from pathlib import Path

import pytest

from daecore.chunking.contract import CHUNKING_CONTRACT_VERSION, GEOMETRY_VERSION
from daecore.retrieval.searcher import SemanticSearcher
from daecore.storage.index import chunk_projection, connections, errors, metadata, model_policy


@pytest.mark.parametrize('offset', [None, False, True, '', '3', 0.0, 1.5, [], {}, -1, 100])
def test_invalid_header_boundaries_cannot_enter_storage(tmp_path, offset):
    from tests._helpers.chunks import projected_chunk

    conn = connections.open_db(tmp_path / 'invalid.db')
    try:
        chunk_projection.init_schema(conn, embed_dim=3)
        chunk = projected_chunk('Header\n\nBody words.')
        chunk['header_length'] = offset
        with pytest.raises(ValueError, match='header length'):
            chunk_projection.stage_chunk(conn, chunk=chunk, now_epoch=1)
        assert conn.execute('SELECT COUNT(*) FROM chunks').fetchone()[0] == 0
    finally:
        conn.close()


def test_header_offsets_survive_storage_and_refresh(tmp_path):
    from daecore_core.sqlcipher.dbapi2 import IntegrityError

    from tests._helpers.chunks import projected_chunk

    chunk = projected_chunk('HEADbodyhere', header_length=4)
    conn = connections.open_db(tmp_path / 'headers.db')
    try:
        chunk_projection.init_schema(conn, embed_dim=3)
        chunk_id = chunk_projection.resolve_chunk_id(chunk)
        chunk_projection.stage_chunk(conn, chunk=chunk, now_epoch=1)
        assert conn.execute('SELECT header_length FROM chunks').fetchone()[0] == 4
        unframed = dict(chunk)
        unframed.pop('header_length')
        chunk_projection.refresh_chunk_projection(conn, chunk_id, chunk=unframed, now_epoch=2)
        assert conn.execute('SELECT header_length FROM chunks').fetchone()[0] == 0
        chunk_projection.refresh_chunk_projection(conn, chunk_id, chunk=chunk, now_epoch=3)
        assert conn.execute('SELECT header_length FROM chunks').fetchone()[0] == 4
        with pytest.raises(IntegrityError, match='CHECK constraint failed'):
            conn.execute('UPDATE chunks SET header_length=1.5')
    finally:
        conn.close()


def test_a_passage_stores_its_section_instance_position_and_source_map(tmp_path):
    """A passage keeps where it sits in its file and where its words lie in the document; no parent rows exist."""
    from tests._helpers.chunks import projected_chunk

    runs = [[5, 9, 120, 124], [10, 15, 130, 137, 'value'], [15, 16, 140, 141], [16, 21, 150, 155, 'generated']]
    chunk = projected_chunk('Lead body words lines', header_length=5, section_occurrence=2, position=7, source_map=runs)
    conn = connections.open_db(tmp_path / 'places.db')
    try:
        chunk_projection.init_schema(conn, embed_dim=3)
        chunk_projection.stage_chunk(conn, chunk=chunk, now_epoch=1)
        stored = conn.execute('SELECT section_occurrence, position, source_map FROM chunks').fetchone()
        assert (stored[0], stored[1], json.loads(stored[2])) == (2, 7, runs)
        tables = {str(row[0]) for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        columns = {str(row[1]) for row in conn.execute('PRAGMA table_info(chunks)')}
        assert 'chunk_parents' not in tables
        assert not {'parent_id', 'passage_ordinal', 'passage_count'} & columns
    finally:
        conn.close()


@pytest.mark.parametrize('runs', [
    [[5, 9, 120, 124], [9, 12, 130, 133, 'value']],  # a run past the passage's end
    [[5, 9, 120, 124], [0, 4, 110, 114]],  # runs out of passage order
    [[5, 9, 120, 126]],  # a literal run longer in the document
    [[5, 9, 120, 126, 'generated']],  # a line its decoder wrote, longer in the document
    [[5, 9, 120]], [[5, 9, 120, 124, 'kind']], [[5, 9.0, 120, 124]], [[5, True, 120, 124]],  # out of form
    [[5, 9, 124, 120]], {'runs': []},
])
def test_the_writer_refuses_a_source_map_its_passage_cannot_hold(tmp_path, runs):
    from tests._helpers.chunks import projected_chunk

    chunk = projected_chunk('Lead body', header_length=5, source_map=runs)
    conn = connections.open_db(tmp_path / 'maps.db')
    try:
        chunk_projection.init_schema(conn, embed_dim=3)
        with pytest.raises(ValueError, match='source map|literal run'):
            chunk_projection.stage_chunk(conn, chunk=chunk, now_epoch=1)
        # A map read back as stored text is checked the same way.
        with pytest.raises(ValueError, match='source map|literal run'):
            chunk_projection.stage_chunk(conn, chunk={**chunk, 'source_map': json.dumps(runs)}, now_epoch=1)
    finally:
        conn.close()


@pytest.mark.parametrize(('column', 'value'), [
    ('position', -1), ('position', 1.5), ('position', None),
    ('section_occurrence', -1), ('section_occurrence', 0.5),
    ('source_map', '{}'), ('source_map', 'not json'),
])
def test_storage_refuses_a_malformed_place(tmp_path, column, value):
    from daecore_core.sqlcipher.dbapi2 import IntegrityError

    from tests._helpers.chunks import projected_chunk

    conn = connections.open_db(tmp_path / 'malformed.db')
    try:
        chunk_projection.init_schema(conn, embed_dim=3)
        chunk_projection.stage_chunk(conn, chunk=projected_chunk('Body words.'), now_epoch=1)
        with pytest.raises(IntegrityError):
            conn.execute(f'UPDATE chunks SET {column}=?', (value,))
    finally:
        conn.close()


def test_the_read_gate_refuses_an_older_layout_under_the_current_number(tmp_path):
    """An index built while this layout version was developed can keep parent columns under the same number."""
    from daecore.retrieval.build.pipeline import serving_can_seed
    from daecore.storage.index.schema import current_layout_fault
    from daecore.storage.index.search_atoms import inference_reuse_compatible

    index_path = tmp_path / 'older.db'
    conn = connections.open_db(index_path)
    try:
        chunk_projection.init_schema(conn, embed_dim=3)
        assert current_layout_fault(conn) is None and inference_reuse_compatible(conn)
        conn.execute('ALTER TABLE chunks ADD COLUMN parent_id TEXT')
        conn.commit()
        assert 'parent_id' in current_layout_fault(conn)
        # Neither lends its vectors nor starts a candidate as if it were current.
        assert not inference_reuse_compatible(conn)
        assert not serving_can_seed(conn, index_path, None)
    finally:
        conn.close()
    with pytest.raises(errors.SchemaMismatchError, match='do not have the'):
        connections.open_db_readonly(index_path, require_current_schema=True, metadata_only=True)


def test_searcher_refuses_a_generation_without_geometry_metadata(tmp_path: Path) -> None:
    index_path = tmp_path / "index.db"
    model = model_policy.EMBED_MODEL
    dim = model_policy.infer_embed_dim(model)
    conn = connections.open_db(index_path)
    try:
        chunk_projection.init_schema(conn, embed_dim=dim)
        metadata.set_meta(conn, "embedder_dim", str(dim))
        metadata.set_meta(conn, "embedder_model", model)
        metadata.set_meta(
            conn,
            "chunking_contract_version",
            str(CHUNKING_CONTRACT_VERSION),
        )
        metadata.set_meta(conn, "geometry_version", GEOMETRY_VERSION)
        metadata.set_meta(conn, "passage_counter_sha256", "a" * 64)
        metadata.set_meta(conn, "passage_total_tokens", "1024")
        conn.execute("DELETE FROM daecore_meta WHERE key = 'geometry_version'")
        conn.commit()
    finally:
        conn.close()

    with pytest.raises(errors.SchemaMismatchError, match="geometry_version"):
        SemanticSearcher(index_path, embedder_model=model)
