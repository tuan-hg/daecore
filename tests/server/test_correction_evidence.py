"""Correction evidence is checked in one current read snapshot, without builds."""
from __future__ import annotations

import json
from contextlib import closing

import pytest

from daecore import storage
from daecore.memory.invocations import new_mutation_key
from daecore.server.lifecycle import get_context
from daecore.server.tools import correction
from daecore.storage import index_generations as gens
from tests._helpers.chunks import make_chunk, project_chunks
from tests._helpers.evidence_ids import corp_ref
from tests._helpers.serving_index import create_index
from tests._server_test_helpers import _BASIC_TOML, configured_server, text_of


@pytest.fixture
def correction_store(tmp_path):
    base = tmp_path / 'index.db'
    configured_server(_BASIC_TOML + f'\n[index]\npath = "{base.as_posix()}"\n')
    serving = get_context()
    store = serving.memory_store()
    target = store.remember('A valid target for an evidence note.', content_types=['observation']).record
    return serving, store, target


def test_an_absent_reference_never_schedules_an_index_build(correction_store, monkeypatch):
    serving, store, target = correction_store
    builds = []
    monkeypatch.setattr(serving, 'rebuild', lambda: builds.append(True))
    result = json.loads(text_of(correction.annotate_memory(target.id, 'A supporting note.', idempotency_key=new_mutation_key(), model='claude-test', citations=[{'target_id': corp_ref('missing')}])))
    serving.close()
    assert not builds, 'validating an exact reference started a full index build'
    assert result['ok'] is False and result['code'] == 'citation_lookup_failed'
    assert result['retryable'] is True


def test_an_unprepared_citation_target_is_a_typed_error_before_any_index_read(correction_store, monkeypatch):
    from daecore.memory.citations import CitationError, CitationInput
    from daecore.server.tools._evidence import corpus_citation_resolver

    serving, _, _ = correction_store
    monkeypatch.setattr(serving, 'searcher', lambda **_: pytest.fail('undeclared target opened the index'))
    resolve = corpus_citation_resolver((CitationInput(corp_ref('declared')),))
    with pytest.raises(CitationError) as refused:
        resolve(corp_ref('undeclared'))
    assert refused.value.code == 'invalid_citation' and not refused.value.retryable


@pytest.mark.usefixtures('generation_publication_authority')
def test_a_citation_list_reads_one_generation_and_reuses_duplicate_targets(correction_store, monkeypatch):
    from contextlib import contextmanager

    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    serving, store, target = correction_store
    path = gens.begin_generation(serving.config().index_path)
    create_index(path)
    chunks = [project_chunks([make_chunk(f'Corpus evidence number {i}', source_path=f'docs/{i}.md')])[0]
              for i in range(3)]
    with closing(storage.open_db(path)) as conn:
        for chunk in chunks:
            storage.insert_chunk(conn, chunk=chunk, embedding=[1.0] + [0.0] * 767, now_epoch=1)
        conn.commit()
        refs = [row['id'] for row in conn.execute('SELECT id FROM chunks')]
    with operation_scope('daecore.cli.refresh', initiator=Initiator.INTERNAL):
        gens.commit_generation(serving.config().index_path, path)
    searcher = serving.searcher(allow_build=False)
    snapshots = []
    original = searcher.read_snapshot

    @contextmanager
    def counted(**kwargs):
        snapshots.append(True)
        with original(**kwargs) as value:
            yield value

    monkeypatch.setattr(searcher, 'read_snapshot', counted)
    result = json.loads(text_of(correction.annotate_memory(
        target.id, 'A note with several sources.', idempotency_key=new_mutation_key(), model='claude-test',
        citations=[{'target_id': ref} for ref in [*refs, refs[0]]],
    )))
    assert result['ok'] is True
    assert len(snapshots) == 1
    assert len(store.get(target.id).metadata['annotations'][0]['citations']) == 3


@pytest.mark.usefixtures('generation_publication_authority')
@pytest.mark.parametrize('retained', [True, False])
def test_reference_validation_retries_a_retired_reader(correction_store, monkeypatch, retained):
    serving, store, target = correction_store
    base = serving.config().index_path
    chunk = project_chunks([make_chunk('Current corpus evidence', source='docs', source_path='docs/proof.md', section_path='Proof', workspace_id='ws-test')], source_name='docs')[0]

    def publish(include):
        from daecore.operations.contract import Initiator
        from daecore.operations.runtime import operation_scope

        path = gens.begin_generation(base)
        create_index(path)
        if include:
            with closing(storage.open_db(path)) as conn:
                storage.insert_chunk(conn, chunk=chunk, embedding=[1.0] + [0.0] * 767, now_epoch=1)
                conn.commit()
        with operation_scope('daecore.cli.refresh', initiator=Initiator.INTERNAL):
            gens.commit_generation(base, path)
        if include:
            with closing(storage.open_db_readonly(path, allow_wal=True)) as conn:
                return conn.execute('SELECT id FROM chunks WHERE memory_id IS NULL').fetchone()[0]

    reference = publish(True)
    from daecore.memory import reference as reference_module

    original = reference_module.resolve_evidence_reference
    calls = []

    def flip_between_reads(*args, **kwargs):
        calls.append(True)
        value = original(*args, **kwargs)
        if len(calls) == 1:
            publish(retained)
            serving.searcher(allow_build=False)  # A sibling request retires the old reader.
        return value

    monkeypatch.setattr(reference_module, 'resolve_evidence_reference', flip_between_reads)
    result = json.loads(text_of(correction.annotate_memory(target.id, 'A supporting note.', idempotency_key=new_mutation_key(), model='claude-test', citations=[{'target_id': reference}])))
    assert len(calls) >= 2, 'the retired reader was not retried'
    assert result['ok'] is retained
    if retained:
        events = store.list_events()
        assert any(
            reference in [entry.get('target_id') for entry in (event.metadata or {}).get('citations') or []]
            for event in events
        )
    else:
        assert result['code'] == 'citation_target_unavailable'
