"""Correction evidence is checked in one current read snapshot, without builds."""
from __future__ import annotations

from contextlib import closing

import pytest

from daecore.server.lifecycle import get_context
from daecore.server.tools import correction
from daecore.storage.index import chunk_projection, connections
from daecore.storage.index import generations as gens
from tests._helpers.chunks import make_chunk, project_chunks, write_source_document
from tests._helpers.evidence_ids import corp_ref, shown, stored
from tests._helpers.memory_revisions import correction_arguments, tool_revision_arguments
from tests._helpers.replies import shown_packet
from tests._helpers.serving_index import create_index
from tests._server_test_helpers import _BASIC_TOML, configured_server


@pytest.fixture
def correction_store(tmp_path):
    configured_server(_BASIC_TOML)
    serving = get_context()
    store = serving.memory_store()
    target = store.remember('A valid target for an evidence note.').record
    return serving, store, target


@pytest.mark.usefixtures('generation_publication_authority')
@pytest.mark.parametrize('kind', ['passage', 'document', 'heading'])
@pytest.mark.parametrize('access', ['disabled', 'missing', 'unregistered'])
def test_citations_do_not_copy_retained_text_from_an_ineligible_workspace(correction_store, kind, access):
    from dataclasses import replace

    from daecore.documents.identity import document_id, heading_id
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope
    from daecore.workspace.registry import load_registry, save_registry

    serving, store, target = correction_store
    path = gens.begin_generation(serving.config().index_path)
    create_index(path)
    chunk = project_chunks([make_chunk('Private disabled source words.', workspace_id='ws-test',
                                       source_path='docs/private.md')])[0]
    with closing(connections.open_db(path)) as conn:
        chunk_projection.insert_chunk(conn, chunk=chunk, embedding=[1.0] + [0.0] * 767, now_epoch=1)
        write_source_document(conn, workspace_id='ws-test', source_path='docs/private.md',
                              text='# Private\n\nPrivate disabled source words.\n')
        conn.commit()
        passage = conn.execute('SELECT id FROM chunks WHERE memory_id IS NULL').fetchone()[0]
    with operation_scope('daecore.cli.refresh', initiator=Initiator.INTERNAL):
        gens.commit_generation(serving.config().index_path, path)
    reference = {'passage': passage, 'document': document_id('ws-test', 'docs/private.md'),
                 'heading': heading_id('ws-test', 'docs/private.md', ('Private',), 0)}[kind]
    # The retained source is a real, otherwise-citable indexed target.
    from daecore.memory.records.citations import CitationInput
    from daecore.server.tools._evidence import corpus_citation_resolver
    assert corpus_citation_resolver((CitationInput(reference),))(reference) is not None
    citation = {'target_id': reference, 'target_quote': 'Private disabled source words.'}
    allowed = shown_packet(correction.annotate_memory(
        target.id, content='This citation is allowed while its workspace serves.', model='claude-test',
        citations=[citation],
        **tool_revision_arguments(target.id),
    ))
    assert allowed['ok'] is True
    registry = load_registry()
    entries = () if access == 'unregistered' else tuple(
        replace(entry, disabled=True) if access == 'disabled'
        else replace(entry, availability='missing', missing_since=1.0,
                     availability_revision=entry.availability_revision + 1)
        for entry in registry.workspaces
    )
    save_registry(replace(registry, workspaces=entries))
    before = store.get(target.id).to_dict()
    result = shown_packet(correction.annotate_memory(
        target.id, content='A note referencing a disabled source.', model='claude-test',
        citations=[citation],
        **tool_revision_arguments(target.id),
    ))
    assert result['ok'] is False and result['code'] == 'citation_target_unavailable'
    assert store.get(target.id).to_dict() == before


def test_an_absent_reference_never_schedules_an_index_build(correction_store, monkeypatch):
    serving, store, target = correction_store
    builds = []
    monkeypatch.setattr(serving.index_rebuilds, 'rebuild', lambda: builds.append(True))
    result = shown_packet(correction.annotate_memory(target.id, content='A supporting note.', model='claude-test', citations=[{'target_id': corp_ref('missing')}],
        **tool_revision_arguments(target.id),
    ))
    serving.close()
    assert not builds, 'validating an exact reference started a full index build'
    assert result['ok'] is False and result['code'] == 'citation_lookup_failed'
    assert result['retryable'] is True


def test_an_unprepared_citation_target_is_a_typed_error_before_any_index_read(correction_store, monkeypatch):
    from daecore.memory.records.citations import CitationError, CitationInput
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
    with closing(connections.open_db(path)) as conn:
        for chunk in chunks:
            chunk_projection.insert_chunk(conn, chunk=chunk, embedding=[1.0] + [0.0] * 767, now_epoch=1)
            write_source_document(
                conn, workspace_id=chunk['workspace_id'], source_path=chunk['source_path'],
                text=f"{chunk['content']}\n",
            )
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
    result = shown_packet(correction.annotate_memory(
        target.id, content='A note with several sources.', model='claude-test',
        citations=[{'target_id': ref} for ref in [*refs, refs[0]]],
        **tool_revision_arguments(target.id),
    ))
    assert result['ok'] is True
    assert len(snapshots) == 1
    assert len(store.get(target.id).metadata['annotations'][0]['citations']) == 3


@pytest.mark.usefixtures('generation_publication_authority')
def test_a_document_handle_cites_its_file_its_heading_or_a_records_file_whole(correction_store):
    import hashlib

    from daecore.documents.identity import document_id, heading_id
    from daecore.documents.locators import locator_from_binding
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope
    from daecore.storage.index.document_writers import IndexedDocument, write_document

    serving, store, target = correction_store
    base = serving.config().index_path
    path = gens.begin_generation(base)
    create_index(path)
    records_bytes = b'{"id": 1}\n'
    with closing(connections.open_db(path)) as conn:
        write_source_document(
            conn, workspace_id='ws-test', source_path='docs/guide.md',
            text='# Guide\n\nIntro words.\n\n## Install\n\nRun the installer.\n',
        )
        write_document(conn, IndexedDocument(
            workspace_id='ws-test', source_path='data/records.jsonl', corpus_state='live',
            input_sha256=hashlib.sha256(records_bytes).hexdigest(), outline=None,
            record_units=('{"id": 1}',),
        ))
        conn.commit()
    with operation_scope('daecore.cli.refresh', initiator=Initiator.INTERNAL):
        gens.commit_generation(base, path)
    guide = document_id('ws-test', 'docs/guide.md')
    install = heading_id('ws-test', 'docs/guide.md', ('Guide', 'Install'), 0)
    records = document_id('ws-test', 'data/records.jsonl')

    def annotate(content, citations):
        return shown_packet(correction.annotate_memory(
            target.id, content=content, model='claude-test', citations=citations,
            **tool_revision_arguments(target.id),
        ))

    assert annotate('The guide and its records.', [
        {'target_id': guide}, {'target_id': install, 'target_quote': 'Run the installer.'},
        {'target_id': records},
    ])['ok'] is True
    whole, heading, data = store.get(target.id).metadata['annotations'][0]['citations']
    assert [entry['target_id'] for entry in (whole, heading, data)] == [guide, install, records]
    located = [
        locator_from_binding(entry['target_binding'], quote=entry['target_quote'], span=entry['target_span'])
        for entry in (whole, heading, data)
    ]
    assert [(locator.path, locator.cited) for locator in located] == [
        ('docs/guide.md', 'file'), ('docs/guide.md', 'section'), ('data/records.jsonl', 'file'),
    ]
    assert located[1].heading.path == ('Guide', 'Install')
    assert located[2].file_fingerprint == hashlib.sha256(records_bytes).digest()

    # A records file keeps no document text, so it cannot be quoted.
    refused = annotate('Quoting the records.', [{'target_id': records, 'target_quote': '"id"'}])
    assert (refused['ok'], refused['code']) == (False, 'invalid_citation')


@pytest.mark.usefixtures('generation_publication_authority')
def test_a_citation_batch_loads_one_document_for_all_its_heading_targets(correction_store, monkeypatch):
    from daecore.documents import identity
    from daecore.memory.records.citations import CitationInput
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope
    from daecore.server.tools._evidence import corpus_citation_resolver
    from daecore.storage.index import document_state as documents

    serving, _store, _target = correction_store
    path = gens.begin_generation(serving.config().index_path)
    create_index(path)
    body = '\n'.join(f'# Heading {number}\n\nPassage {number}.\n' for number in range(32))
    with closing(connections.open_db(path)) as conn:
        write_source_document(conn, workspace_id='ws-test', source_path='many.md', text=body)
        conn.commit()
    with operation_scope('daecore.cli.refresh', initiator=Initiator.INTERNAL):
        gens.commit_generation(serving.config().index_path, path)
    read = documents.read_document_by_id
    loaded = []

    def counted(conn, reference, **options):
        loaded.append(reference)
        return read(conn, reference, **options)

    monkeypatch.setattr(documents, 'read_document_by_id', counted)
    targets = [identity.heading_id('ws-test', 'many.md', (f'Heading {number}',), 0) for number in range(32)]
    resolve = corpus_citation_resolver(tuple(CitationInput(reference) for reference in targets))
    assert [resolve(reference)['entry'] for reference in targets] == list(range(1, 33))
    assert loaded == [identity.document_id('ws-test', 'many.md')]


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
            with closing(connections.open_db(path)) as conn:
                chunk_projection.insert_chunk(conn, chunk=chunk, embedding=[1.0] + [0.0] * 767, now_epoch=1)
                write_source_document(
                    conn, workspace_id='ws-test', source_path='docs/proof.md',
                    text='# Proof\n\nCurrent corpus evidence\n',
                )
                conn.commit()
        with operation_scope('daecore.cli.refresh', initiator=Initiator.INTERNAL):
            gens.commit_generation(base, path)
        if include:
            with closing(connections.open_db_readonly(path, allow_wal=True)) as conn:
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
    result = shown_packet(correction.annotate_memory(target.id, content='A supporting note.', model='claude-test', citations=[{'target_id': reference}],
        **tool_revision_arguments(target.id),
    ))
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


@pytest.mark.usefixtures('generation_publication_authority')
def test_a_replacement_carries_a_document_citation_as_it_was_made(correction_store):
    """Carry-over judges a stored document citation in the published index, keeping its binding."""
    from daecore.documents.identity import document_id
    from daecore.memory.records.citations import CitationInput
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope
    from daecore.server.tools._evidence import corpus_citation_resolver, judge_document_citations

    serving, store, _target = correction_store
    path = gens.begin_generation(serving.config().index_path)
    create_index(path)
    with closing(connections.open_db(path)) as conn:
        write_source_document(conn, workspace_id='ws-test', source_path='docs/pool.md',
                              text='# Pool\n\nThe pool size was measured at ten.\n')
        conn.commit()
    with operation_scope('daecore.cli.refresh', initiator=Initiator.INTERNAL):
        gens.commit_generation(serving.config().index_path, path)
    pool = document_id('ws-test', 'docs/pool.md')
    cited = (CitationInput(pool, target_quote='The pool size was measured at ten.'),)
    target = store.remember('The pool size is ten.', citations=cited,
                            corpus_resolver=corpus_citation_resolver(cited)).record
    assert judge_document_citations(target.citations) == ['current']

    result = shown_packet(correction.correct_memory(
        operation='replace', correction_reason='Load matters.', model='claude-test',
        new_content='The pool size is ten under load.',
        **correction_arguments(target.id, 'The pool size is ten under load.'),
    ))

    assert result['ok'] is True and result['citations_carried'] == [shown(pool)], result
    (made,), (carried,) = target.citations, store.get(stored(store, result['id'])).citations
    assert (carried['target_id'], carried['target_binding']) == (pool, made['target_binding'])


def test_an_unreadable_index_refuses_a_carrying_correction_as_retryable(correction_store, monkeypatch):
    """Carry-over never drops a document citation it could not judge."""
    from daecore.memory.records.citations import CitationInput
    from tests._helpers.document_targets import document_target

    serving, store, _target = correction_store
    pool = corp_ref('pool')
    served = {pool: document_target(pool, '# Pool\n\nThe pool size was measured at ten.\n', scope='ws-test',
                                    near='The pool size was measured at ten.')}
    target = store.remember('The pool size is ten.', citations=(CitationInput(pool),),
                            corpus_resolver=served.get).record

    def locked(*, allow_build):
        raise OSError('index is locked')

    monkeypatch.setattr(serving, 'searcher', locked)
    replacement = 'The pool size is ten under load.'
    result = shown_packet(correction.correct_memory(
        operation='replace', correction_reason='Load matters.', model='claude-test', new_content=replacement,
        **correction_arguments(target.id, replacement),
    ))

    assert (result['ok'], result['code'], result['retryable']) == (False, 'citation_lookup_failed', True)
    assert store.get(target.id).is_current
    assert not [record for record in store.list_records() if record.content == replacement and record.is_current]
