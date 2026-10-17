"""Copied passages preserve search scores and share vector ownership."""
from __future__ import annotations

import pytest

from daecore.config import SourceConfig
from daecore.retrieval.projection import CorpusProjector
from daecore.storage.index import chunk_projection, connections, vector_encoding
from daecore.storage.index.payloads import payloads
from daecore.storage.index.schema import PROJECTION_VERSION

pytestmark = pytest.mark.ci


@pytest.fixture
def index(tmp_path):
    conn = connections.open_db(tmp_path / 'index.db', encryption_key=b'a' * 32)
    chunk_projection.init_schema(conn, embed_dim=3)
    yield conn
    conn.close()


def _projected_chunk(path, text, *, heading='Heading'):
    chunks = [{
        'source': 'documents', 'source_path': path, 'section_path': heading,
        'workspace_id': 'workspace', 'content': text,
        'content_type': 'observation', 'content_types': ['observation'],
    }]
    CorpusProjector(
        projection_version=PROJECTION_VERSION,
        updated_at='2026-09-01T00:00:00Z',
    ).project_source(chunks, SourceConfig(name='documents', path='docs'))
    return chunks[0]


def _put(conn, path, text, *, heading='Heading', vector=(1.0, 0.0, 0.0)):
    return chunk_projection.insert_chunk(
        conn, chunk=_projected_chunk(path, text, heading=heading), embedding=vector, now_epoch=1,
    )


@pytest.mark.parametrize('missing', ['chunk_id', 'atom_id'])
def test_writer_refuses_dangling_search_occurrences(index, missing):
    from daecore_core import sqlcipher

    _put(index, 'docs/anchor.md', 'retained searchable content')
    index.commit()
    value = 'corp_' + 'a' * 64 if missing == 'chunk_id' else 999999
    with pytest.raises(sqlcipher.IntegrityError, match='FOREIGN KEY constraint failed'):
        index.execute(
            f'UPDATE chunk_search_atoms SET {missing}=?', (value,),
        )
        index.commit()
    index.rollback()
    assert index.execute('SELECT COUNT(*) FROM chunk_search_atoms').fetchone()[0] == 1
    assert not index.execute('PRAGMA foreign_key_check').fetchall()


def _vectors(conn, table='vec_chunks'):
    return payloads(conn).read(bytes(row[0]) for row in conn.execute(f'SELECT embedding_ref FROM {table}'))


def _lexical(conn, query='anchor'):
    from daecore.retrieval.lexical import retrieve
    from daecore.retrieval.selection import ChunkSelection

    conn.commit()
    found = retrieve(lambda: conn, None, [query], ChunkSelection())[0]
    from daecore.storage.index.payloads import read_texts

    references = [conn.execute('SELECT text_sha256 FROM search_atoms WHERE atom_id=?', (atom,)).fetchone()[0]
                  for atom, _, _ in found]
    return [(text, row[1]) for text, row in zip(read_texts(conn, references), found, strict=True)]


def test_copies_do_not_change_lexical_statistics_or_consume_candidates(index):
    _put(index, 'docs/a.md', 'anchor alpha alpha')
    _put(index, 'docs/b.md', 'anchor beta')
    before = _lexical(index)
    for number in range(60):
        _put(index, f'docs/copy-{number}.md', 'anchor alpha alpha', heading='anchor ' * number)
    assert _lexical(index) == before
    assert index.execute('SELECT count(*) FROM chunks').fetchone()[0] == 62
    assert index.execute('SELECT count(*) FROM vec_chunks').fetchone()[0] == 2


def test_exact_text_identity_preserves_whitespace_and_line_endings(index):
    texts = ['anchor\ntext', 'anchor\r\ntext', ' anchor\ntext ', 'anchor\ntext']
    for number, text in enumerate(texts):
        _put(index, f'docs/{number}.md', text)
    assert sorted(row[0] for row in _lexical(index)) == sorted(set(texts))


def test_deleting_an_occurrence_keeps_shared_text_until_its_last_reference(index):
    first = _put(index, 'docs/a.md', 'anchor text')
    second = _put(index, 'docs/b.md', 'anchor text')
    index.execute('DELETE FROM chunks WHERE rowid=?', (first,))
    assert len(_lexical(index)) == 1
    assert index.execute('SELECT count(*) FROM vec_chunks').fetchone()[0] == 1
    index.execute('DELETE FROM chunks WHERE rowid=?', (second,))
    assert _lexical(index) == []
    assert index.execute('SELECT count(*) FROM vec_chunks').fetchone()[0] == 0


def test_rolled_back_copy_and_deletion_restore_the_same_search_state(index):
    first = _put(index, 'docs/a.md', 'anchor text')
    index.commit()
    before = _lexical(index)
    index.execute('BEGIN')
    _put(index, 'docs/b.md', 'anchor text')
    index.execute('DELETE FROM chunks WHERE rowid=?', (first,))
    index.rollback()
    assert _lexical(index) == before
    assert index.execute('SELECT count(*) FROM chunks').fetchone()[0] == 1


def test_scoped_replacement_of_the_same_text_reuses_keyword_segments(index):
    _put(index, 'docs/a.md', 'anchor text')
    index.commit()
    ranking = _lexical(index)
    before = [tuple(row) for row in index.execute('SELECT name,page,reference FROM lexical_pages ORDER BY name,page')]
    revision = index.execute('SELECT revision FROM lexical_state').fetchone()[0]
    index.execute("DELETE FROM chunks WHERE source_path='docs/a.md'")
    _put(index, 'docs/a.md', 'anchor text')
    index.commit()
    assert [tuple(row) for row in index.execute('SELECT name,page,reference FROM lexical_pages ORDER BY name,page')] == before
    assert index.execute('SELECT revision FROM lexical_state').fetchone()[0] == revision
    assert _lexical(index) == ranking
    assert index.execute('SELECT count(*) FROM vec_chunks').fetchone()[0] == 1


def test_digest_collision_is_refused_without_rebinding(index, monkeypatch):
    from daecore.storage.index import search_atoms

    _put(index, 'docs/a.md', 'anchor original')
    digest = search_atoms.exact_text_sha256('anchor original')
    monkeypatch.setattr(search_atoms, 'exact_text_sha256', lambda _text: digest)
    index.commit()
    with pytest.raises(ValueError, match='different passage bytes'):
        _put(index, 'docs/b.md', 'anchor different')
    index.rollback()
    assert [row[0] for row in _lexical(index)] == ['anchor original']


def test_vector_replacement_and_rollback_preserve_shared_ownership(index):
    first = _put(index, 'docs/a.md', 'anchor text')
    _put(index, 'docs/b.md', 'anchor text')
    index.commit()
    index.execute('BEGIN')
    chunk_projection.recreate_vec_chunks(index, embed_dim=3)
    chunk_projection.insert_vector_batch(index, [(first, vector_encoding.pack_embedding([0.0, 1.0, 0.0]))])
    assert _vectors(index, 'chunk_vectors') == [
        vector_encoding.pack_embedding([0.0, 1.0, 0.0]),
    ] * 2
    index.rollback()
    assert _vectors(index, 'chunk_vectors') == [
        vector_encoding.pack_embedding([1.0, 0.0, 0.0]),
    ] * 2


def test_missing_text_reference_blocks_publication(index):
    from daecore.retrieval.build.state import BuildStateIntegrityError, _verify_search_integrity

    _put(index, 'docs/a.md', 'anchor text')
    index.execute('DELETE FROM chunk_search_atoms')
    with pytest.raises(BuildStateIntegrityError, match='missing or mismatched text reference'):
        _verify_search_integrity(index)


def test_explicit_repair_replaces_bad_shared_vector_and_rolls_back(index):
    import struct

    from daecore.storage.index.search_atoms import replace_chunk_vector, search_revision

    first = _put(index, 'docs/a.md', 'anchor text')
    _put(index, 'docs/b.md', 'anchor text')
    bad = struct.pack('<f', float('nan')) + bytes(3)
    index.execute('UPDATE vec_chunks SET embedding_ref=?', (payloads(index).stage(bad),))
    index.commit()
    before = search_revision(index)
    fixed = vector_encoding.pack_embedding([0.0, 1.0, 0.0])
    assert replace_chunk_vector(index, first, fixed)
    assert _vectors(index, 'chunk_vectors') == [fixed, fixed]
    assert search_revision(index) > before
    stable = search_revision(index)
    assert not replace_chunk_vector(index, first, fixed)
    assert search_revision(index) == stable
    index.rollback()
    assert _vectors(index) == [bad]
    assert search_revision(index) == before


@pytest.mark.parametrize('repetitions', [1, 513])
def test_vector_batch_cannot_replace_existing_shared_text(index, repetitions):
    first = _put(index, 'docs/a.md', 'anchor text')
    original = vector_encoding.pack_embedding([1.0, 0.0, 0.0])
    changed = vector_encoding.pack_embedding([0.0, 1.0, 0.0])
    assert chunk_projection.insert_vector_batch(index, [(first, changed)] * repetitions) == 0
    assert _vectors(index) == [original]


def test_vector_repair_does_not_read_a_damaged_replaced_object(index):
    from daecore.storage.index.search_atoms import replace_chunk_vector

    rowid = _put(index, 'docs/a.md', 'anchor text')
    index.commit()
    missing = bytes.fromhex('ff' * 32)
    index.execute('UPDATE vec_chunks SET embedding_ref=?', (missing,))
    fixed = vector_encoding.pack_embedding([0., 1., 0.])
    assert replace_chunk_vector(index, rowid, fixed)
    assert _vectors(index) == [fixed]
    index.rollback()
    assert _vectors(index) == [vector_encoding.pack_embedding([1., 0., 0.])]


@pytest.mark.parametrize('repair', [False, True])
def test_finite_peak_with_overflowing_components_is_refused(index, repair):
    import struct

    rowid = chunk_projection.stage_chunk(index, chunk=_projected_chunk('a.md', 'overflow guard'), now_epoch=1)
    # -128 is representable in a byte but not produced by the encoder. With
    # the largest finite peak it overflows during float32 reconstruction.
    corrupt = struct.pack('<f', 3.4028234663852886e38) + bytes([128, 0, 0])
    with pytest.raises(ValueError, match='non-finite'):
        if repair:
            from daecore.storage.index.search_atoms import replace_chunk_vector

            replace_chunk_vector(index, rowid, corrupt)
        else:
            chunk_projection.insert_vector_batch(index, [(rowid, vector_encoding.pack_embedding(corrupt))])
    assert index.execute('SELECT count(*) FROM vec_chunks').fetchone()[0] == 0


def test_wrong_reference_content_blocks_publication(index):
    from daecore.retrieval.build.state import BuildStateIntegrityError, _verify_search_integrity

    rowid = _put(index, 'docs/a.md', 'anchor text')
    changed = payloads(index).stage(b'changed')
    index.execute('UPDATE chunks SET content_ref_bytes=?,content_length=7 WHERE rowid=?', (changed, rowid))
    with pytest.raises(BuildStateIntegrityError, match='missing or mismatched text reference'):
        _verify_search_integrity(index)


def test_binder_refuses_missing_chunk_without_leaving_search_text(index):
    from daecore.storage.index.search_atoms import bind_chunk_text

    with pytest.raises(ValueError, match='persisted chunk'):
        bind_chunk_text(index, chunk_id='missing', content='anchor text')
    assert index.execute('SELECT count(*) FROM search_atoms').fetchone()[0] == 0


@pytest.mark.parametrize('assignment,parameters', [
    ('workspace_id=?', (None,)),
    ('workspace_id=?', ('another-workspace',)),
    ('source=?', ('another-source',)),
    ('invalid_at=?', ('2026-09-08T00:00:00Z',)),
    ('date=?', ('2026-09-08',)),
    ('corpus_date=?', ('2026-09-08T10:00:00Z',)),
    ('updated_at=?', ('2026-09-08T00:00:00.000000Z',)),
    ('content_types=?', (None,)),
    ('content_types=?', ('["decision"]',)),
    ('corpus_state=?, corpus_state_reason=?', ('sealed', 'superseded')),
])
def test_eligibility_projection_tracks_updates_and_rollback(index, assignment, parameters):
    from daecore.storage.index.search_atoms import search_integrity_faults

    rowid = _put(index, 'a.md', 'anchor current')
    index.commit()
    before = tuple(index.execute('SELECT * FROM search_occurrences').fetchone())
    index.execute(f'UPDATE chunks SET {assignment} WHERE rowid=?', (*parameters, rowid))
    assert tuple(index.execute('SELECT * FROM search_occurrences').fetchone()) != before
    assert search_integrity_faults(index) == []
    index.rollback()
    assert tuple(index.execute('SELECT * FROM search_occurrences').fetchone()) == before


def test_deferred_upsert_projects_the_preserved_facet_stamp(index):
    from daecore.storage.index.schema import FACET_STAMP_COLUMNS
    from daecore.storage.index.search_atoms import search_integrity_faults

    chunk = _projected_chunk('a.md', 'anchor classified')
    chunk_projection.insert_chunk(index, chunk=chunk, embedding=(1., 0., 0.), now_epoch=1)
    before = index.execute('SELECT content_types FROM chunks').fetchone()[0]
    for field in FACET_STAMP_COLUMNS:
        chunk[field] = None
    chunk_projection.stage_chunk(index, chunk=chunk, now_epoch=2, deferred_facets=True)
    assert index.execute('SELECT content_types FROM search_occurrences').fetchone()[0] == before
    assert search_integrity_faults(index) == []


_DATED = "SELECT corpus_date, json_extract(metadata, '$.corpus_date_basis') FROM chunks"


def test_a_deferred_upsert_keeps_the_preserved_dates_basis(index):
    from daecore.storage.index.schema import CORPUS_DATE_BASIS_KEY, FACET_STAMP_COLUMNS

    chunk = _projected_chunk('a.md', 'anchor dated')
    chunk.update({'corpus_date': '2026-10-06', CORPUS_DATE_BASIS_KEY: 'dated_in_document'})
    chunk_projection.insert_chunk(index, chunk=chunk, embedding=(1., 0., 0.), now_epoch=1)
    assert tuple(index.execute(_DATED).fetchone()) == ('2026-10-06', 'dated_in_document')
    for field in FACET_STAMP_COLUMNS:
        chunk[field] = None
    del chunk[CORPUS_DATE_BASIS_KEY]
    chunk_projection.stage_chunk(index, chunk=chunk, now_epoch=2, deferred_facets=True)
    assert tuple(index.execute(_DATED).fetchone()) == ('2026-10-06', 'dated_in_document')


def test_a_restamp_writes_the_dates_basis_with_the_date(index):
    _put(index, 'a.md', 'anchor restamped')
    chunk_id = index.execute('SELECT id FROM chunks').fetchone()[0]
    stamp = dict(content_type='decision', content_types=['decision'], facet_confidence=None,
                 facet_posteriors=None, classifier_version=None, tau_version=None, now_epoch=2)
    chunk_projection.update_chunk_classifier_stamp(
        index, chunk_id, corpus_date='2026-10-06T09:00:00Z', corpus_date_basis='last_committed', **stamp)
    assert tuple(index.execute(_DATED).fetchone()) == ('2026-10-06T09:00:00Z', 'last_committed')
    chunk_projection.update_chunk_classifier_stamp(
        index, chunk_id, corpus_date=None, corpus_date_basis=None, **stamp)
    assert tuple(index.execute(_DATED).fetchone()) == (None, None)


def test_binding_repairs_stale_eligibility_without_invalidating_vectors(index):
    from daecore.storage.index.search_atoms import (
        bind_chunk_text,
        search_integrity_faults,
        search_revision,
    )

    _put(index, 'a.md', 'anchor repaired')
    chunk_id = index.execute('SELECT id FROM chunks').fetchone()[0]
    index.execute("UPDATE chunk_search_atoms SET workspace_id='wrong-workspace'")
    index.commit()
    assert search_integrity_faults(index) == ['mismatched occurrence eligibility']
    before = search_revision(index, workspace_ids=['workspace'], include_memory=False, include_vectors=False)
    vectors = list(index.execute("SELECT scope,revision FROM search_scope_revisions WHERE scope LIKE 'vector%'").fetchall())
    bind_chunk_text(index, chunk_id=chunk_id, content='anchor repaired')
    assert search_integrity_faults(index) == []
    assert search_revision(index, workspace_ids=['workspace'], include_memory=False, include_vectors=False) > before
    assert list(index.execute("SELECT scope,revision FROM search_scope_revisions WHERE scope LIKE 'vector%'").fetchall()) == vectors
    unchanged = index.total_changes
    bind_chunk_text(index, chunk_id=chunk_id, content='anchor repaired')
    assert index.total_changes == unchanged


def test_schema_guard_rejects_a_named_trigger_that_does_not_maintain_eligibility(index):
    from daecore.storage.index.search_atoms import search_schema_faults

    index.execute('DROP TRIGGER chunks_search_eligibility_update')
    index.execute('CREATE TRIGGER chunks_search_eligibility_update AFTER UPDATE ON chunks BEGIN SELECT 1; END')
    assert search_schema_faults(index) == ['chunks_search_eligibility_update']


def test_schema_guard_requires_the_covering_text_identity_index(index):
    from daecore.storage.index.search_atoms import search_schema_faults

    index.execute('DROP INDEX search_atom_hash_lookup')
    assert search_schema_faults(index) == ['search_atom_hash_lookup']
    index.execute('CREATE INDEX search_atom_hash_lookup ON search_atoms(atom_id)')
    assert search_schema_faults(index) == ['search_atom_hash_lookup']
