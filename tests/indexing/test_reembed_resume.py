"""Interrupted vector work stays unpublished and resumes from durable batches."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

from daecore.retrieval import embedders, freshness
from daecore.retrieval.build import reembed
from daecore.retrieval.build import reembed as reembed_module
from daecore.retrieval.build.state import BuildStateIntegrityError
from daecore.storage.index import chunk_projection, connections, metadata, pointer
from daecore.storage.index import generations as gens
from tests.indexing import test_indexer as indexer_tests

pytestmark = pytest.mark.usefixtures('generation_publication_authority')


@pytest.fixture
def operation(tmp_path, monkeypatch):
    case = indexer_tests.ReembedOnlyTests()
    with case.controlled_identity():
        base = tmp_path / 'index.db'
        texts = case._seed_real_index(base, dim=4, n=6, embedder_model='old/model')
        config = case._build_minimal_config(tmp_path, base)
        monkeypatch.setattr(freshness, '_reembed_content_drift', lambda _: None)
        monkeypatch.setattr(embedders, 'EMBED_BATCH_SIZE', 2)
        yield config, base, texts


def _vectors(path):
    conn = connections.open_db_readonly(path, allow_wal=True)
    try:
        rows = conn.execute(
            'SELECT a.text_sha256, v.embedding_ref FROM search_atoms a '
            'JOIN vec_chunks v ON v.rowid=a.atom_id ORDER BY a.atom_id'
        ).fetchall()
        from daecore.storage.index.payloads import read_texts

        return dict(zip(read_texts(conn, (row[0] for row in rows)),
                        conn.payloads.read(row[1] for row in rows), strict=True))
    finally:
        conn.close()


def _checkpoint(path):
    conn = connections.open_db_readonly(path, allow_wal=True)
    try:
        return json.loads(metadata.get_meta(conn, 'reembed_checkpoint'))
    finally:
        conn.close()


class Embedder:
    def __init__(self, *, fail_call=None, before_batch=None):
        self.calls = []
        self.fail_call = fail_call
        self.before_batch = before_batch

    def embed(self, texts, **kwargs):
        self.calls.append(list(texts))
        if self.before_batch:
            self.before_batch()
        if len(self.calls) == self.fail_call:
            raise RuntimeError('model interrupted')
        return [np.full(768, int(text.rsplit(' ', 1)[-1]) + 1, dtype=np.float32) for text in texts]


def test_failed_initialization_restores_copied_vectors(operation, monkeypatch):
    config, base, texts = operation
    original = _vectors(base)

    def interrupt(*args, **kwargs):
        raise RuntimeError('checkpoint interrupted')

    with monkeypatch.context() as injected:
        injected.setattr(reembed, 'write_checkpoint', interrupt)
        with pytest.raises(RuntimeError, match='checkpoint interrupted'):
            reembed_module.reembed_index(config)
    target = pointer.generation_path(base, 1)
    assert _vectors(target) == original
    assert _vectors(base) == original
    assert pointer.read_pointer(base) is None
    conn = connections.open_db_readonly(target, allow_wal=True)
    try:
        assert metadata.get_meta(conn, 'reembed_checkpoint') is None
    finally:
        conn.close()
    monkeypatch.setattr(embedders, 'make_embedder', lambda **_: Embedder())
    result = reembed_module.reembed_index(config)
    assert result['cached'] == 0 and result['embedded'] == len(texts)


def test_resume_embeds_only_missing_texts_and_preserves_occurrences(operation, monkeypatch):
    config, base, texts = operation
    from tests._helpers.chunks import make_chunk, project_chunks

    conn = connections.open_db(base)
    metadata.set_meta(conn, 'resumable_build_receipt', 'inherited full-build attestation')
    duplicate = project_chunks([make_chunk(
        texts[0], source='lessons', source_path='other-copy.md',
    )], source_name='lessons')[0]
    chunk_projection.stage_chunk(conn, chunk=duplicate, now_epoch=0)
    conn.commit()
    tables = ('chunks', 'chunk_parents', 'chunk_search_atoms', 'search_atoms', 'lexical_documents', 'lexical_terms', 'lexical_files', 'lexical_pages')
    before = {name: [tuple(row) for row in conn.execute(f'SELECT * FROM {name} ORDER BY 1')]
              for name in tables}
    conn.close()
    original = _vectors(base)
    candidate = pointer.generation_path(base, 1)

    def prove_no_write_lock_during_inference():
        writer = connections.open_db(candidate)
        try:
            writer.execute('BEGIN IMMEDIATE')
            writer.rollback()
        finally:
            writer.close()

    model = Embedder(fail_call=2, before_batch=prove_no_write_lock_during_inference)
    monkeypatch.setattr(embedders, 'make_embedder', lambda **_: model)
    with pytest.raises(RuntimeError, match='model interrupted'):
        reembed_module.reembed_index(config)
    saved = _vectors(candidate)
    assert len(saved) == 2
    assert _vectors(base) == original
    assert pointer.read_pointer(base) is None
    assert not _checkpoint(candidate)['ready']

    resumed = Embedder(before_batch=prove_no_write_lock_during_inference)
    monkeypatch.setattr(embedders, 'make_embedder', lambda **_: resumed)
    result = reembed_module.reembed_index(config)
    assert result['cached'] == 2 and result['embedded'] == 4 and result['chunk_count'] == 7
    assert {t for batch in resumed.calls for t in batch} == set(texts) - saved.keys()
    assert pointer.resolve_index_path(base) == candidate
    assert not list(base.parent.glob('*.quarantined-*'))
    final = _vectors(base)
    assert final.keys() == set(texts)
    from daecore.storage.index.vector_encoding import unpack_embedding

    for text, blob in final.items():
        np.testing.assert_array_equal(unpack_embedding(blob),
                                      np.full(768, int(text.rsplit(' ', 1)[-1]) + 1))
    conn = connections.open_db_readonly(base)
    try:
        assert metadata.get_meta(conn, 'resumable_build_receipt') is None
        for name in tables:
            assert [tuple(row) for row in conn.execute(f'SELECT * FROM {name} ORDER BY 1')] == before[name]
    finally:
        conn.close()


@pytest.mark.parametrize('failure', ['metadata', 'publication'])
def test_completed_vectors_resume_without_loading_model(operation, monkeypatch, failure):
    config, base, texts = operation
    original = _vectors(base)
    model = Embedder()
    with monkeypatch.context() as injected:
        injected.setattr(embedders, 'make_embedder', lambda **_: model)
        if failure == 'metadata':
            set_meta = metadata.set_meta

            def fail_metadata(conn, key, value):
                if key == 'embedder_model':
                    raise RuntimeError('metadata interrupted')
                return set_meta(conn, key, value)

            injected.setattr(metadata, 'set_meta', fail_metadata)
        else:
            def fail_publication(*args, **kwargs):
                raise RuntimeError('publication interrupted')

            injected.setattr(gens, 'commit_generation', fail_publication)
        with pytest.raises(RuntimeError, match='interrupted'):
            reembed_module.reembed_index(config)
    target = pointer.generation_path(base, 1)
    saved = _vectors(target)
    assert len(saved) == len(texts)
    assert _vectors(base) == original
    assert _checkpoint(target)['ready'] is (failure == 'publication')

    def forbidden_load(**kwargs):
        pytest.fail('completed vectors must not load a model again')

    monkeypatch.setattr(embedders, 'make_embedder', forbidden_load)
    result = reembed_module.reembed_index(config)
    assert result['cached'] == len(texts) and result['embedded'] == 0
    assert _vectors(base) == saved
    assert _checkpoint(target)['ready']


@pytest.mark.parametrize('change', ['source', 'configuration', 'embedding'])
def test_changed_inputs_cannot_resume_old_vectors(operation, monkeypatch, change):
    config, base, texts = operation
    monkeypatch.setattr(embedders, 'make_embedder', lambda **_: Embedder(fail_call=2))
    with pytest.raises(RuntimeError, match='model interrupted'):
        reembed_module.reembed_index(config)
    target = pointer.generation_path(base, 1)
    saved = _vectors(target)
    if change == 'source':
        from daecore.storage.index.search_atoms import advance_search_revision

        conn = connections.open_db(base)
        advance_search_revision(conn)
        conn.commit()
        conn.close()
    elif change == 'configuration':
        config = replace(config, is_global=True, registry_signature='changed')
    else:
        from daecore.retrieval.build import identity

        monkeypatch.setattr(identity, 'embedding_semantic_sha256_for_config', lambda *a, **k: 'f' * 64)
    model = Embedder()
    monkeypatch.setattr(embedders, 'make_embedder', lambda **_: model)
    result = reembed_module.reembed_index(config)
    assert result['cached'] == 0 and result['embedded'] == len(texts)
    assert len([t for batch in model.calls for t in batch]) == len(texts)
    quarantined = [p for p in base.parent.glob('*.quarantined-*') if not p.name.endswith(('-wal', '-shm'))]
    assert len(quarantined) == 1
    assert _vectors(quarantined[0]) == saved


@pytest.mark.parametrize('change_at', ['inference', 'activation'])
def test_source_changes_prevent_publication(operation, monkeypatch, change_at):
    config, base, _ = operation
    from daecore.storage.index.search_atoms import advance_search_revision

    def change_source():
        conn = connections.open_db(base)
        advance_search_revision(conn)
        conn.commit()
        conn.close()

    model = Embedder(before_batch=change_source if change_at == 'inference' else None)
    monkeypatch.setattr(embedders, 'make_embedder', lambda **_: model)

    def activate(*args, source_drift_validator, **kwargs):
        change_source()
        drift = source_drift_validator()
        assert drift is not None
        raise reembed.ReembedSourceChanged(drift)

    with pytest.raises(reembed.ReembedSourceChanged, match='index changed'):
        reembed_module.reembed_index(config, generation_activator=activate if change_at == 'activation' else None)
    assert pointer.read_pointer(base) is None
    assert pointer.generation_path(base, 1).exists()


@pytest.mark.parametrize('bad_output', ['count', 'dimension', 'nonfinite'])
def test_invalid_batch_saves_no_partial_vectors(operation, monkeypatch, bad_output):
    config, base, _ = operation

    class InvalidEmbedder(Embedder):
        def embed(self, texts, **kwargs):
            outputs = super().embed(texts, **kwargs)
            if len(self.calls) == 2:
                if bad_output == 'count':
                    outputs.pop()
                elif bad_output == 'dimension':
                    outputs[-1] = np.ones(4, dtype=np.float32)
                else:
                    outputs[-1][0] = np.nan
            return outputs

    monkeypatch.setattr(embedders, 'make_embedder', lambda **_: InvalidEmbedder())
    # Payload geometry is checked before references or sign codes publish.
    expected_error = ValueError if bad_output == 'dimension' else BuildStateIntegrityError
    with pytest.raises(expected_error):
        reembed_module.reembed_index(config)
    assert len(_vectors(pointer.generation_path(base, 1))) == 2
    assert len(_vectors(base)) == 6
    assert pointer.read_pointer(base) is None


@pytest.mark.parametrize('batch_size', [2, 6])
def test_process_death_keeps_committed_batch_for_resume(operation, monkeypatch, batch_size):
    from unittest.mock import Mock

    config, base, texts = operation
    # Prepare the same candidate through the public operation, before inference.
    monkeypatch.setattr(embedders, 'make_embedder', lambda **_: Embedder(fail_call=1))
    with pytest.raises(RuntimeError, match='model interrupted'):
        reembed_module.reembed_index(config)
    target = pointer.generation_path(base, 1)
    child = r'''
import sys
from daecore.security import key_material
from daecore.storage.index import connections
from daecore.retrieval.build.vectors import embed_missing_texts
key_material.provisioning_order = tuple
class Embedder:
    def embed(self, texts, **kwargs):
        return [[int(text.rsplit(' ', 1)[-1]) + 1.0] * 768 for text in texts]
connection = connections.open_db(sys.argv[1])
embed_missing_texts(connection, Embedder(), batch_size=int(sys.argv[2]), include_memory=True)
raise AssertionError('armed process should have exited before cleanup')
'''
    env = dict(os.environ, DAECORE_CRASHPOINT='drill:build-embed-batch-committed')
    done = subprocess.run([sys.executable, '-c', child, str(target), str(batch_size)], env=env,
                          capture_output=True, text=True, timeout=30)
    assert done.returncode == 97, done.stdout + done.stderr
    saved = _vectors(target)
    assert len(saved) == batch_size
    assert pointer.read_pointer(base) is None
    model = Embedder()
    load = Mock(return_value=model)
    monkeypatch.setattr(embedders, 'make_embedder', load)
    result = reembed_module.reembed_index(config)
    assert result['cached'] == batch_size and result['embedded'] == len(texts) - batch_size
    if batch_size == len(texts):
        load.assert_not_called()
    assert {t for batch in model.calls for t in batch} == set(texts) - saved.keys()
    assert all(_vectors(base)[text] == blob for text, blob in saved.items())
