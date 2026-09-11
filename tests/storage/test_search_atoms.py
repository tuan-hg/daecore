"""Copied passages preserve search scores and share vector ownership."""
from __future__ import annotations

import pytest

from daecore import storage
from daecore.config import SourceConfig
from daecore.retrieval.projection import CorpusProjector
from daecore.storage.schema import PROJECTION_VERSION


@pytest.fixture
def index():
    conn = storage.open_db(':memory:', encryption_key=b'a' * 32)
    storage.init_schema(conn, embed_dim=3)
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
        observed_at='2026-09-01T00:00:00Z', served_from='2026-09-01T00:00:00Z',
    ).project_source(chunks, SourceConfig(name='documents', path='docs'))
    return chunks[0]


def _put(conn, path, text, *, heading='Heading', vector=(1.0, 0.0, 0.0)):
    return storage.insert_chunk(
        conn, chunk=_projected_chunk(path, text, heading=heading), embedding=vector, now_epoch=1,
    )


def _lexical(conn, query='anchor'):
    from daecore.retrieval.lexical import retrieve
    from daecore.retrieval.selection import ChunkSelection

    conn.commit()
    found = retrieve(lambda: conn, None, [query], ChunkSelection())[0]
    return [(conn.execute('SELECT content FROM search_atoms WHERE atom_id=?', (atom,)).fetchone()[0], score)
            for atom, score, _ in found]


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
    assert index.execute('SELECT count(*) FROM vec_chunks').fetchone()[0] == 1


def test_digest_collision_is_refused_without_rebinding(index, monkeypatch):
    from daecore.storage import search_atoms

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
    storage.recreate_vec_chunks(index, embed_dim=3)
    storage.insert_chunk_vector(index, first, [0.0, 1.0, 0.0])
    assert [bytes(row[0]) for row in index.execute('SELECT embedding FROM chunk_vectors')] == [
        storage.pack_embedding([0.0, 1.0, 0.0]),
    ] * 2
    index.rollback()
    assert [bytes(row[0]) for row in index.execute('SELECT embedding FROM chunk_vectors')] == [
        storage.pack_embedding([1.0, 0.0, 0.0]),
    ] * 2


def test_missing_text_reference_blocks_publication(index):
    from daecore.retrieval.build.state import BuildStateIntegrityError, _verify_search_integrity

    _put(index, 'docs/a.md', 'anchor text')
    index.execute('DELETE FROM chunk_search_atoms')
    with pytest.raises(BuildStateIntegrityError, match='missing or mismatched text reference'):
        _verify_search_integrity(index)


def test_explicit_repair_replaces_bad_shared_vector_and_rolls_back(index):
    import struct

    from daecore.storage.search_atoms import replace_chunk_vector, search_revision

    first = _put(index, 'docs/a.md', 'anchor text')
    _put(index, 'docs/b.md', 'anchor text')
    index.execute('UPDATE vec_chunks SET embedding=?',
                  (struct.pack('<f', float('nan')) + bytes(3),))
    bad = bytes(index.execute('SELECT embedding FROM vec_chunks').fetchone()[0])
    index.commit()
    before = search_revision(index)
    fixed = storage.pack_embedding([0.0, 1.0, 0.0])
    assert replace_chunk_vector(index, first, fixed)
    assert [bytes(row[0]) for row in index.execute('SELECT embedding FROM chunk_vectors')] == [fixed, fixed]
    assert search_revision(index) > before
    stable = search_revision(index)
    assert not replace_chunk_vector(index, first, fixed)
    assert search_revision(index) == stable
    index.rollback()
    assert bytes(index.execute('SELECT embedding FROM vec_chunks').fetchone()[0]) == bad
    assert search_revision(index) == before


@pytest.mark.parametrize('repetitions', [1, 513])
def test_vector_batch_cannot_replace_existing_shared_text(index, repetitions):
    first = _put(index, 'docs/a.md', 'anchor text')
    original = storage.pack_embedding([1.0, 0.0, 0.0])
    changed = storage.pack_embedding([0.0, 1.0, 0.0])
    assert storage.insert_vector_batch(index, [(first, changed)] * repetitions) == 0
    assert bytes(index.execute('SELECT embedding FROM vec_chunks').fetchone()[0]) == original


def test_wrong_reference_content_blocks_publication(index):
    from daecore.retrieval.build.state import BuildStateIntegrityError, _verify_search_integrity

    rowid = _put(index, 'docs/a.md', 'anchor text')
    index.execute('UPDATE chunks SET content=? WHERE rowid=?', ('changed', rowid))
    with pytest.raises(BuildStateIntegrityError, match='missing or mismatched text reference'):
        _verify_search_integrity(index)


def test_binder_refuses_missing_chunk_without_leaving_search_text(index):
    from daecore.storage.search_atoms import bind_chunk_text

    with pytest.raises(ValueError, match='persisted chunk'):
        bind_chunk_text(index, chunk_id='missing', content='anchor text')
    assert index.execute('SELECT count(*) FROM search_atoms').fetchone()[0] == 0


@pytest.mark.parametrize('assignment,parameters', [
    ('workspace_id=?', (None,)),
    ('workspace_id=?', ('another-workspace',)),
    ('source=?', ('another-source',)),
    ('invalid_at=?', ('2026-09-08T00:00:00Z',)),
    ('served_to=?', ('2026-09-08T00:00:00Z',)),
    ('content_types=?', (None,)),
    ('content_types=?', ('["decision"]',)),
    ('corpus_state=?, corpus_state_reason=?', ('sealed', 'superseded')),
])
def test_eligibility_projection_tracks_updates_and_rollback(index, assignment, parameters):
    from daecore.storage.search_atoms import search_integrity_faults

    rowid = _put(index, 'a.md', 'anchor current')
    index.commit()
    before = tuple(index.execute('SELECT * FROM search_occurrences').fetchone())
    index.execute(f'UPDATE chunks SET {assignment} WHERE rowid=?', (*parameters, rowid))
    assert tuple(index.execute('SELECT * FROM search_occurrences').fetchone()) != before
    assert search_integrity_faults(index) == []
    index.rollback()
    assert tuple(index.execute('SELECT * FROM search_occurrences').fetchone()) == before


def test_deferred_upsert_projects_the_preserved_facet_stamp(index):
    from daecore.storage.schema import FACET_STAMP_COLUMNS
    from daecore.storage.search_atoms import search_integrity_faults

    chunk = _projected_chunk('a.md', 'anchor classified')
    storage.insert_chunk(index, chunk=chunk, embedding=(1., 0., 0.), now_epoch=1)
    before = index.execute('SELECT content_types FROM chunks').fetchone()[0]
    for field in FACET_STAMP_COLUMNS:
        chunk[field] = None
    storage.stage_chunk(index, chunk=chunk, now_epoch=2, deferred_facets=True)
    assert index.execute('SELECT content_types FROM search_occurrences').fetchone()[0] == before
    assert search_integrity_faults(index) == []


def test_binding_repairs_stale_eligibility_without_invalidating_vectors(index):
    from daecore.storage.search_atoms import (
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
    from daecore.storage.search_atoms import search_schema_faults

    index.execute('DROP TRIGGER chunks_search_eligibility_update')
    index.execute('CREATE TRIGGER chunks_search_eligibility_update AFTER UPDATE ON chunks BEGIN SELECT 1; END')
    assert search_schema_faults(index) == ['chunks_search_eligibility_update']


def test_schema_guard_requires_the_covering_text_identity_index(index):
    from daecore.storage.search_atoms import search_schema_faults

    index.execute('DROP INDEX search_atom_hash_lookup')
    assert search_schema_faults(index) == ['search_atom_hash_lookup']
    index.execute('CREATE INDEX search_atom_hash_lookup ON search_atoms(atom_id)')
    assert search_schema_faults(index) == ['search_atom_hash_lookup']
