"""Correction evidence is checked in one current read snapshot, without builds."""
from __future__ import annotations

from contextlib import closing

import pytest

from daecore.server.lifecycle import get_context
from daecore.server.tools import citations, correction, memory
from daecore.storage.index import chunk_projection, connections
from daecore.storage.index.generations import candidates, publication
from tests._helpers.chunks import (
    make_chunk,
    project_chunks,
    write_records_document,
    write_source_document,
)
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
    target = store.remember('A memory that new evidence supports.').record
    return serving, store, target


def _cite(store, record, added):
    """Add citations to one memory through the real tool, after reading its tokens."""
    return shown_packet(citations.update_citations(
        record.id, model='claude-test',
        add=added, **tool_revision_arguments(record.id),
    ))


@pytest.mark.usefixtures('generation_publication_authority')
@pytest.mark.parametrize('kind', ['passage', 'document', 'heading'])
@pytest.mark.parametrize('access', ['disabled', 'missing', 'unregistered'])
def test_citations_do_not_copy_retained_text_from_an_ineligible_workspace(correction_store, kind, access):
    from dataclasses import replace

    from daecore.documents.identity import document_id, heading_id
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope
    from daecore.workspace.registry import load_registry
    from tests._helpers.workspace_registry import save_registry

    serving, store, target = correction_store
    path = candidates.begin_generation(serving.config().index_path)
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
        publication.commit_generation(serving.config().index_path, path)
    reference = {'passage': passage, 'document': document_id('ws-test', 'docs/private.md'),
                 'heading': heading_id('ws-test', 'docs/private.md', ('Private',), 0)}[kind]
    # The retained source is a real, otherwise-citable indexed target.
    from daecore.memory.records.citations import CitationInput
    from daecore.server.tools._evidence import corpus_citation_resolver
    assert corpus_citation_resolver((CitationInput(reference),))(reference) is not None
    citation = {'target_id': reference, 'target_quote': 'Private disabled source words.'}
    assert _cite(store, target, [citation])['ok'] is True, 'allowed while its workspace serves'
    other = store.remember('Another memory the same source could support.').record
    registry = load_registry()
    entries = () if access == 'unregistered' else tuple(
        replace(entry, disabled=True) if access == 'disabled'
        else replace(entry, availability='missing', missing_since=1.0,
                     availability_revision=entry.availability_revision + 1)
        for entry in registry.workspaces
    )
    save_registry(replace(registry, workspaces=entries))
    before = store.get(other.id).to_dict()
    result = _cite(store, other, [citation])
    assert result['ok'] is False and result['code'] == 'not_found'
    assert store.get(other.id).to_dict() == before


def test_an_absent_reference_never_schedules_an_index_build(correction_store, monkeypatch):
    serving, store, target = correction_store
    builds = []
    monkeypatch.setattr(serving.index_rebuilds, 'rebuild', lambda: builds.append(True))
    result = _cite(store, target, [{'target_id': corp_ref('missing')}])
    serving.close()
    assert not builds, 'validating an exact reference started a full index build'
    assert result['ok'] is False and result['code'] == 'citation_lookup_failed'
    assert result['retryable'] is True


def test_a_stale_citation_change_is_refused_as_changed_before_any_source_is_read(correction_store, monkeypatch):
    serving, store, target = correction_store
    arguments = tool_revision_arguments(target.id)
    store.remember('Evidence saved after the read.')
    _cite(store, target, [{'target_id': store.remember('More evidence.').record.id}])
    monkeypatch.setattr(serving, 'searcher', lambda **_: pytest.fail('a stale call read the source index'))

    result = shown_packet(citations.update_citations(
        target.id, model='claude-test', add=[{'target_id': corp_ref('passage')}], **arguments))

    assert (result['ok'], result['code']) == (False, 'memory_changed')


def test_a_citation_change_counts_the_memorys_citations(correction_store):
    _serving, store, target = correction_store
    evidence = store.remember('Supporting evidence.').record

    result = _cite(store, target, [{'target_id': evidence.id}])

    assert result['ok'] and result['active_citations'] == 1


def test_an_unprepared_citation_target_is_a_typed_error_before_any_index_read(correction_store, monkeypatch):
    from daecore.memory.records.citations import CitationError, CitationInput
    from daecore.server.tools._evidence import corpus_citation_resolver

    serving, _, _ = correction_store
    monkeypatch.setattr(serving, 'searcher', lambda **_: pytest.fail('undeclared target opened the index'))
    resolve = corpus_citation_resolver((CitationInput(corp_ref('declared')),))
    with pytest.raises(CitationError) as refused:
        resolve(corp_ref('undeclared'))
    assert refused.value.code == 'citation_lookup_failed' and not refused.value.retryable


@pytest.mark.usefixtures('generation_publication_authority')
def test_a_citation_list_reads_one_generation_and_reuses_duplicate_targets(correction_store, monkeypatch):
    from contextlib import contextmanager

    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    serving, store, target = correction_store
    path = candidates.begin_generation(serving.config().index_path)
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
        publication.commit_generation(serving.config().index_path, path)
    searcher = serving.searcher(allow_build=False)
    snapshots = []
    original = searcher.read_snapshot

    @contextmanager
    def counted(**kwargs):
        snapshots.append(True)
        with original(**kwargs) as value:
            yield value

    monkeypatch.setattr(searcher, 'read_snapshot', counted)
    # A file named by its path is read in the same snapshot as the ids.
    result = _cite(store, target, [
        *({'target_id': ref, 'target_quote': 'Corpus evidence number'} for ref in [*refs, refs[0]]),
        {'target_path': f"{chunks[0]['source_path']}", 'target_quote': 'Corpus evidence number 0'}])
    assert result['ok'] is True
    assert len(snapshots) == 1
    assert len(store.get(target.id).citations) == 4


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
    path = candidates.begin_generation(base)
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
        publication.commit_generation(base, path)
    guide = document_id('ws-test', 'docs/guide.md')
    install = heading_id('ws-test', 'docs/guide.md', ('Guide', 'Install'), 0)
    records = document_id('ws-test', 'data/records.jsonl')

    assert _cite(store, target, [
        {'target_id': guide, 'target_quote': 'Intro words.'}, {'target_id': install, 'target_quote': 'Run the installer.'},
        {'target_id': records},
    ])['ok'] is True
    whole, heading, data = store.get(target.id).citations
    assert [entry['target_id'] for entry in (whole, heading, data)] == [guide, install, records]
    located = [
        locator_from_binding(entry['target_binding'], quote=entry['target_quote'], span=entry['target_span'])
        for entry in (whole, heading, data)
    ]
    # Quoted words bind in the section that holds them, whichever handle names their file; a records file has no
    # text to quote and is cited whole.
    assert [(locator.path, locator.cited) for locator in located] == [
        ('docs/guide.md', 'section'), ('docs/guide.md', 'section'), ('data/records.jsonl', 'file'),
    ]
    assert (located[0].heading.path, located[1].heading.path) == (('Guide',), ('Guide', 'Install'))
    assert located[2].file_fingerprint == hashlib.sha256(records_bytes).digest()

    # A records file is cited as a whole, so it cannot be quoted.
    refused = _cite(store, target, [{'target_id': records, 'target_quote': '"id"'}])
    assert (refused['ok'], refused['code'], refused['field']) == (False, 'invalid_request', 'add[0].target_quote')


def _publish_guide(serving, text):
    """Publish an index generation holding one guide with ``text``, and a notes file beside it."""
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    base = serving.config().index_path
    path = candidates.begin_generation(base)
    create_index(path)
    with closing(connections.open_db(path)) as conn:
        write_source_document(conn, workspace_id='ws-test', source_path='docs/guide.md', text=text)
        write_source_document(conn, workspace_id='ws-test', source_path='docs/notes.md', text='# Notes\n\nKept.\n')
        conn.commit()
    with operation_scope('daecore.cli.refresh', initiator=Initiator.INTERNAL):
        publication.commit_generation(base, path)


@pytest.mark.usefixtures('generation_publication_authority')
def test_a_citation_names_an_indexed_file_by_its_path_as_explore_link_reads_one(correction_store):
    from daecore.documents.identity import document_id, heading_id

    serving, store, target = correction_store
    _publish_guide(serving, '# Guide\n\n## Install\n\nRun the installer.\n')
    install = heading_id('ws-test', 'docs/guide.md', ('Guide', 'Install'), 0)

    cited = _cite(store, target, [
        {'target_path': 'docs/guide.md#Install', 'target_quote': 'Run the installer.'},
        {'target_path': 'notes.md', 'target_quote': 'Kept.'},
        # Folders that do not match still find the one file of that name, as explore_link does.
        {'target_path': 'elsewhere/guide.md', 'target_quote': 'Guide'},
    ])

    assert cited['ok'] is True, cited
    # Stored and judged as citations given by id: the heading's id and each file's.
    assert [entry['target_id'] for entry in store.get(target.id).citations] == [
        install, document_id('ws-test', 'docs/notes.md'), document_id('ws-test', 'docs/guide.md')]


def _publish_data_files(serving, *paths):
    """Publish an index generation holding one data file at each path."""
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    base = serving.config().index_path
    generation = candidates.begin_generation(base)
    create_index(generation)
    with closing(connections.open_db(generation)) as conn:
        for path in paths:
            write_records_document(conn, workspace_id='ws-test', source_path=path)
        conn.commit()
    with operation_scope('daecore.cli.refresh', initiator=Initiator.INTERNAL):
        publication.commit_generation(base, generation)


@pytest.mark.usefixtures('generation_publication_authority')
def test_a_data_file_is_cited_by_its_path_the_end_of_its_path_or_its_filename(correction_store):
    from daecore.documents.identity import document_id
    from daecore.server.tools.explore import explore_link

    serving, store, target = correction_store
    _publish_data_files(serving, 'reports/run-a/results.json')

    cited = _cite(store, target, [{'target_path': path} for path in (
        'reports/run-a/results.json', 'Reports/Run-A/Results.json', 'run-a/results.json', 'results.json',
        './results.json',
    )])

    assert cited['ok'] is True, cited
    assert [entry['target_id'] for entry in store.get(target.id).citations] == [
        document_id('ws-test', 'reports/run-a/results.json')]
    # Browsing still finds it through a wrong folder, so the caller can learn its path.
    assert shown_packet(explore_link('run-b/results.json', workspaces=['test']))['ok']


@pytest.mark.usefixtures('generation_publication_authority')
@pytest.mark.parametrize(('indexed', 'written'), [
    pytest.param(['run-a/results.json'], 'run-c/results.json', id='one-namesake'),
    pytest.param(['run-a/results.json', 'run-b/results.json'], 'run-c/results.json', id='two-namesakes'),
    pytest.param(['run-a/results.json'], 'run-c/results.json#id', id='with-a-heading'),
    pytest.param(['run-a/results.json'], '../results.json', id='outside-the-workspace'),
])
def test_a_wrong_folder_never_cites_a_data_file_of_the_same_name(correction_store, indexed, written):
    """A data file is cited without a quote, so nothing else would show that it is the wrong one."""
    serving, store, target = correction_store
    _publish_data_files(serving, *indexed)
    before = store.get(target.id).to_dict()

    refused = _cite(store, target, [{'target_path': written}])

    assert (refused['ok'], refused.get('code')) == (False, 'not_indexed'), refused
    assert written.partition('#')[0] in refused['error'], refused
    assert store.get(target.id).to_dict() == before


@pytest.mark.usefixtures('generation_publication_authority')
@pytest.mark.parametrize(('citation', 'code', 'field'), [
    ({'target_id': 'doc_' + '0' * 16, 'target_path': 'docs/guide.md'}, 'invalid_request', 'add[0]'),
    ({'target_quote': 'Run the installer.'}, 'invalid_request', 'add[0]'),
    # A file must be there before its words are asked for.
    ({'target_path': 'src/app.py'}, 'not_indexed', 'add[0].target_path'),
    ({'target_path': '/nowhere/app.py'}, 'not_indexed', 'add[0].target_path'),
    ({'target_path': 'docs/guide.md#Uninstall'}, 'not_found', None),
])
def test_a_path_that_names_no_single_indexed_target_is_refused(correction_store, citation, code, field):
    serving, store, target = correction_store
    _publish_guide(serving, '# Guide\n\n## Install\n\nRun the installer.\n')
    before = store.get(target.id).to_dict()

    refused = _cite(store, target, [citation])

    assert (refused['ok'], refused['code'], refused.get('field')) == (False, code, field), refused
    assert field is not None or refused['error'].startswith('add[0]: ')
    assert store.get(target.id).to_dict() == before


@pytest.mark.usefixtures('generation_publication_authority')
def test_absolute_citations_cannot_fall_back_to_a_suffix_or_filename(correction_store):
    from pathlib import Path

    from daecore.documents.identity import heading_id
    from daecore.server.tools.explore import explore_link
    from daecore.workspace.registry import load_registry

    serving, store, target = correction_store
    root = Path(load_registry().get('ws-test').root_path)
    _publish_guide(serving, '# Guide\n\n## Install\n\nRun the installer.\n')
    before = store.get(target.id).to_dict()
    for written in (root / 'missing' / 'guide.md', root / 'missing' / 'docs' / 'guide.md',
                    root / 'docs' / 'GUIDE.md', 'Z:/../docs/guide.md'):
        refused = _cite(store, target, [{'target_path': f'{written}#Install', 'target_quote': 'Run the installer.'}])
        assert (refused['ok'], refused.get('code')) == (False, 'not_indexed'), refused
        assert store.get(target.id).to_dict() == before
    # Flexible document discovery can still help the caller find the actual path.
    assert shown_packet(explore_link(str(root / 'missing' / 'guide.md'), workspaces=['test']))['ok']
    valid = _cite(store, target, [{'target_path': f'{root}/docs/guide.md#Install', 'target_quote': 'Run the installer.'}])
    assert valid['ok'], valid
    edge, = store.get(target.id).citations
    assert edge['target_id'] == heading_id('ws-test', 'docs/guide.md', ('Guide', 'Install'), 0)


@pytest.mark.usefixtures('generation_publication_authority')
def test_a_stale_call_citing_a_path_is_refused_as_changed_before_the_index_is_read(correction_store, monkeypatch):
    serving, store, target = correction_store
    _publish_guide(serving, '# Guide\n\n## Install\n\nRun the installer.\n')
    arguments = tool_revision_arguments(target.id)
    _cite(store, target, [{'target_id': store.remember('Evidence saved after the read.').record.id}])
    monkeypatch.setattr(serving, 'searcher', lambda **_: pytest.fail('a stale call read the source index'))

    result = shown_packet(citations.update_citations(
        target.id, model='claude-test', add=[{'target_path': 'docs/guide.md'}], **arguments))

    assert (result['ok'], result['code']) == (False, 'memory_changed')


@pytest.mark.usefixtures('generation_publication_authority')
def test_remember_correct_memory_and_an_edit_each_cite_a_file_by_its_path(correction_store):
    from daecore.documents.identity import document_id, heading_id

    serving, store, _target = correction_store
    _publish_guide(serving, '# Guide\n\n## Install\n\nRun the installer.\n')

    saved = shown_packet(memory.remember('The installer is documented.', model='claude-test',
                                         citations=[{'target_path': 'docs/guide.md', 'target_quote': 'Run the installer.'}]))
    assert saved['ok'] is True, saved
    saved_id = stored(store, saved['id'])
    assert [entry['target_id'] for entry in store.get(saved_id).citations] == [document_id('ws-test', 'docs/guide.md')]

    replacement = 'The installer and its notes are documented.'
    corrected = shown_packet(correction.correct_memory(
        operation='replace', correction_reason='Notes too.', model='claude-test', new_content=replacement,
        citations=[{'target_path': 'docs/notes.md', 'target_quote': 'Kept.'}], **correction_arguments(saved_id, replacement)))
    assert corrected['ok'] is True, corrected
    replacement_id = stored(store, corrected['id'])
    (made,) = store.get(replacement_id).citations
    assert made['target_id'] == document_id('ws-test', 'docs/notes.md')

    edited = shown_packet(citations.update_citations(
        replacement_id, model='claude-test', edit=[{'edge_id': made['edge_id'], 'target_path': 'docs/guide.md#Install',
                                         'target_quote': 'Run the installer.'}],
        **tool_revision_arguments(replacement_id)))
    assert edited['ok'] is True, edited
    assert [entry['target_id'] for entry in store.get(replacement_id).citations] == [
        heading_id('ws-test', 'docs/guide.md', ('Guide', 'Install'), 0)]


def _publish_two_readmes(serving):
    """Register a second workspace and publish a README.md in each; returns the workspace homes."""
    import os
    from pathlib import Path

    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope
    from daecore.workspace.registry import WorkspaceEntry
    from tests._helpers.workspace_registry import register_workspace

    home = Path(os.environ['DAECORE_HOME'])
    other = home / 'other'
    other.mkdir()
    register_workspace(WorkspaceEntry(workspace_id='ws-other', display_name='other', root_path=str(other)))
    base = serving.config().index_path
    path = candidates.begin_generation(base)
    create_index(path)
    with closing(connections.open_db(path)) as conn:
        for workspace in ('ws-test', 'ws-other'):
            write_source_document(conn, workspace_id=workspace, source_path='README.md', text='# Readme\n\nHello.\n')
        conn.commit()
    with operation_scope('daecore.cli.refresh', initiator=Initiator.INTERNAL):
        publication.commit_generation(base, path)
    return home / 'workspace', other


@pytest.mark.usefixtures('generation_publication_authority')
def test_a_relative_path_is_read_in_the_callers_own_workspace(correction_store):
    from daecore.documents.identity import document_id
    from daecore.server.attribution import CWD_META_KEY
    from tests._helpers.mcp_context import request_context

    serving, store, target = correction_store
    own, other = _publish_two_readmes(serving)

    def cite(written, cwd):
        ctx, _ = request_context('codex', meta={CWD_META_KEY: cwd} if cwd else None)
        return shown_packet(citations.update_citations(
            target.id, model='claude-test', add=[{'target_path': written, 'target_quote': 'Hello.'}], ctx=ctx,
            **tool_revision_arguments(target.id)))

    # Both workspaces hold README.md: the caller's own is meant, and an absolute path names the other.
    assert cite('README.md', str(own))['ok'] is True
    assert cite(str(other / 'README.md'), str(own))['ok'] is True
    assert [entry['target_id'] for entry in store.get(target.id).citations] == [
        document_id('ws-test', 'README.md'), document_id('ws-other', 'README.md')]

    # A caller outside every workspace reads it in all of them, and is told the fix that works.
    outside = cite('README.md', None)
    assert (outside['ok'], outside['code']) == (False, 'ambiguous_name'), outside
    assert outside['error'].startswith('add[0]: ') and 'absolute' in outside['error']


@pytest.mark.usefixtures('generation_publication_authority')
def test_a_relative_path_finds_nothing_once_the_callers_workspace_stops_serving(correction_store):
    from dataclasses import replace

    from daecore.memory.records.citations import CitationError, CitationInput
    from daecore.server.tools._evidence import corpus_citation_resolver
    from daecore.workspace.registry import load_registry
    from tests._helpers.workspace_registry import save_registry

    serving, _store, _target = correction_store
    _publish_two_readmes(serving)
    # The caller's workspace stops serving after its call began; another workspace still holds a README.md.
    registry = load_registry()
    save_registry(replace(registry, workspaces=tuple(
        replace(entry, availability='missing', missing_since=1.0, availability_revision=entry.availability_revision + 1)
        if entry.workspace_id == 'ws-test' else entry for entry in registry.workspaces)))
    citation = CitationInput(None, entry='add[0]', target_path='README.md')

    with pytest.raises(CitationError) as refused:
        corpus_citation_resolver((citation,), home='ws-test')(('path', 'README.md'))

    assert refused.value.code == 'not_indexed'


@pytest.mark.usefixtures('generation_publication_authority')
def test_a_file_whose_name_holds_a_hash_is_found_whole_before_a_heading_is_read(correction_store):
    from daecore.documents.identity import document_id, heading_id
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    serving, store, target = correction_store
    base = serving.config().index_path
    path = candidates.begin_generation(base)
    create_index(path)
    with closing(connections.open_db(path)) as conn:
        write_source_document(conn, workspace_id='ws-test', source_path='docs/release.md',
                              text='# Release\n\n## draft.md\n\nNotes.\n')
        write_source_document(conn, workspace_id='ws-test', source_path='docs/release.md#draft.md',
                              text='# Draft\n\nWords.\n')
        conn.commit()
    with operation_scope('daecore.cli.refresh', initiator=Initiator.INTERNAL):
        publication.commit_generation(base, path)

    cited = _cite(store, target, [{'target_path': 'docs/release.md#draft.md', 'target_quote': 'Words.'},
                                  {'target_path': 'docs/release.md#Release', 'target_quote': 'Notes.'}])

    assert cited['ok'] is True, cited
    assert [entry['target_id'] for entry in store.get(target.id).citations] == [
        document_id('ws-test', 'docs/release.md#draft.md'), heading_id('ws-test', 'docs/release.md', ('Release',), 0)]


@pytest.mark.usefixtures('generation_publication_authority')
def test_renewing_a_document_citation_binds_it_to_the_document_as_it_reads_now(correction_store, monkeypatch):
    from daecore.documents.identity import document_id, heading_id
    from daecore.storage.index import document_reads

    serving, store, target = correction_store
    _publish_guide(serving, '# Guide\n\n## Install\n\nRun the installer.\n')
    install = heading_id('ws-test', 'docs/guide.md', ('Guide', 'Install'), 0)
    guide, notes = document_id('ws-test', 'docs/guide.md'), document_id('ws-test', 'docs/notes.md')
    assert _cite(store, target, [{'target_id': install, 'target_quote': 'Run the installer.'},
                                 {'target_id': notes, 'target_quote': 'Kept.'}])['ok'] is True
    made, _notes = store.get(target.id).citations
    read, reader = [], document_reads.read_document_by_id

    def recorded(connection, doc_id, **options):
        read.append(doc_id)
        return reader(connection, doc_id, **options)

    monkeypatch.setattr(document_reads, 'read_document_by_id', recorded)

    # The section changes around the quoted words, which still occur once.
    _publish_guide(serving, '# Guide\n\n## Install\n\nFirst download it. Run the installer.\n')
    renewed = shown_packet(citations.update_citations(
        target.id, model='claude-test', renew=[made['edge_id']], **tool_revision_arguments(target.id)))

    assert renewed['ok'] is True and renewed['reasserted'] == [shown(made['edge_id'])]
    assert (renewed['added'], renewed['removed'], renewed['active_citations']) == ([], [], 2)
    # Only the renewed citation's source was read, not every document the memory cites.
    assert set(read) == {guide}
    (now,) = [entry for entry in store.get(target.id).citations if entry['edge_id'] == made['edge_id']]
    assert (now['edge_id'], now['target_quote']) == (made['edge_id'], made['target_quote'])
    assert now['target_binding'] != made['target_binding'], 'the citation now records the section as it reads'

    # Quoted words that occur twice cannot stay bound: the renewal refuses and names the citation's quote.
    _publish_guide(serving, '# Guide\n\n## Install\n\nRun the installer. If it fails, Run the installer.\n')
    refused = shown_packet(citations.update_citations(
        target.id, model='claude-test', renew=[made['edge_id']], **tool_revision_arguments(target.id)))
    assert (refused['ok'], refused['code']) == (False, 'ambiguous_quote')
    assert refused['error'].startswith('renew[0]: ') and 'field' not in refused
    assert now in store.get(target.id).citations


@pytest.mark.usefixtures('generation_publication_authority')
def test_renewing_quoted_words_the_document_respaced_pairs_the_old_id_with_the_new(correction_store):
    from daecore.documents.identity import heading_id

    serving, store, target = correction_store
    _publish_guide(serving, '# Guide\n\n## Install\n\nRun the installer.\n')
    install = heading_id('ws-test', 'docs/guide.md', ('Guide', 'Install'), 0)
    assert _cite(store, target, [{'target_id': install, 'target_quote': 'Run the installer.'}])['ok'] is True
    (made,) = store.get(target.id).citations

    # The quoted words are respaced; a document quote is kept as the document spaces it.
    _publish_guide(serving, '# Guide\n\n## Install\n\nRun  the installer.\n')
    renewed = shown_packet(citations.update_citations(
        target.id, model='claude-test', renew=[made['edge_id']], **tool_revision_arguments(target.id)))

    (now,) = store.get(target.id).citations
    assert renewed['ok'] is True and now['target_quote'] == 'Run  the installer.'
    assert renewed['edited'] == [{'from': shown(made['edge_id']), 'to': shown(now['edge_id'])}]
    assert renewed['reasserted'] == []


def _publish_passage(serving, text, *, document=None, source_map=None):
    """Publish a generation whose one file, ``document`` or else ``text`` alone, is indexed as one passage of
    ``text``, returning the passage's id."""
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    base = serving.config().index_path
    path = candidates.begin_generation(base)
    create_index(path)
    chunk = project_chunks([make_chunk(text, source_path='docs/runbook.md', section_path='',
                                       source_map=source_map)])[0]
    with closing(connections.open_db(path)) as conn:
        chunk_projection.insert_chunk(conn, chunk=chunk, embedding=[1.0] + [0.0] * 767, now_epoch=1)
        write_source_document(conn, workspace_id=chunk['workspace_id'], source_path='docs/runbook.md',
                              text=document or f'{text}\n')
        conn.commit()
        (passage,) = [row['id'] for row in conn.execute('SELECT id FROM chunks')]
    with operation_scope('daecore.cli.refresh', initiator=Initiator.INTERNAL):
        publication.commit_generation(base, path)
    return passage


@pytest.mark.usefixtures('generation_publication_authority')
def test_a_quote_binds_only_inside_the_passage_its_source_map_places(correction_store):
    serving, store, target = correction_store
    passage = _publish_passage(serving, 'Restart the worker after each deploy.', document=(
        '# Runbook\n\nRestart the worker after each deploy.\n\n## Later\n\nDrain the queue first.\n'))

    # The file holds these words once, but outside the cited passage.
    refused = _cite(store, target, [{'target_id': passage, 'target_quote': 'Drain the queue first.'}])
    assert (refused['ok'], refused['code']) == (False, 'quote_not_found')
    assert 'does not occur in the cited passage' in refused['error']
    bound = _cite(store, target, [{'target_id': passage, 'target_quote': 'Restart the worker'}])
    assert bound['ok'] is True
    (made,) = store.get(target.id).citations
    assert made['target_binding']['heading']['path'] == ['Runbook']


@pytest.mark.usefixtures('generation_publication_authority')
def test_a_quote_binds_only_on_the_passages_own_runs(correction_store):
    """The passage leaves out the quote markers between its paragraphs, so a quote through them is not its own."""
    serving, store, target = correction_store
    document = '# Runbook\n\n> Restart the worker.\n>\n> Drain the queue first.\n'
    first, second = document.index('Restart the worker.'), document.index('Drain the queue first.')
    passage = _publish_passage(serving, 'Restart the worker.\n\nDrain the queue first.', document=document,
                               source_map=[[0, 19, first, first + 19], [21, 43, second, second + 22]])

    refused = _cite(store, target, [{'target_id': passage, 'target_quote': 'worker.\n>\n> Drain'}])
    assert (refused['ok'], refused['code']) == (False, 'quote_not_found')
    assert _cite(store, target, [{'target_id': passage, 'target_quote': 'Drain the queue first.'}])['ok'] is True


@pytest.mark.usefixtures('generation_publication_authority')
def test_a_line_the_decoder_wrote_places_a_passage_but_never_binds_a_quote(correction_store):
    """A page's links line lies in its document, but the decoder wrote it: a passage holding it is cited by its place,
    and a quote binds only on the passage's own words."""
    serving, store, target = correction_store
    document = '# Page 1\n\nThe report lists the totals.\n\nLinks: guide.pdf\n'
    words, line = 'The report lists the totals.', 'Links: guide.pdf'
    at, start = document.index(words), document.index(line)
    gap = start - at - len(words)
    passage = _publish_passage(serving, f'{words}\n\n{line}', document=document, source_map=[
        [0, len(words) + gap, at, start], [len(words) + gap, len(words) + gap + len(line), start, start + len(line),
                                           'generated']])
    refused = _cite(store, target, [{'target_id': passage, 'target_quote': line}])
    assert (refused['ok'], refused['code']) == (False, 'quote_not_found')
    assert _cite(store, target, [{'target_id': passage, 'target_quote': 'lists the totals.'}])['ok'] is True

    # The last piece of a long links line holds no words of its own, so nothing in it can be quoted or cited:
    # the refusal sends the agent to the file or a heading.
    alone = _publish_passage(serving, line, document=document,
                             source_map=[[0, len(line), start, start + len(line), 'generated']])
    refused = _cite(store, target, [{'target_id': alone, 'target_quote': 'guide.pdf'}])
    assert (refused['ok'], refused['code']) == (False, 'quote_not_found')
    refused = _cite(store, target, [{'target_id': alone}])
    assert (refused['ok'], refused['code'], refused['field']) == (False, 'quote_required', 'add[0].target_quote')
    assert 'has no words to quote' in refused['error']


@pytest.mark.usefixtures('generation_publication_authority')
def test_no_quote_of_a_native_file_or_heading_binds_to_a_line_its_decoder_wrote(correction_store):
    """A PDF page's heading and links line are the decoder's: cited by the file or by the page's heading, neither is
    quoted, and the author's own 'Page 1' is the one place those words bind."""
    import hashlib

    from daecore.document_extraction.identity import package_identity
    from daecore.documents.identity import document_id, heading_id
    from daecore.documents.native.builder import NativeBuilder
    from daecore.documents.native.check import read_native
    from daecore.documents.outline import explicit_text_outline
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope
    from daecore.storage.index.document_writers import IndexedDocument, write_document

    serving, store, target = correction_store
    builder = NativeBuilder('pdf')
    builder.heading('Page 1', 1, {'page': 1}, role='page')
    builder.block('paragraph', ['Page 1 of the report lists the totals.'], {'page': 1})
    builder.block('paragraph', ['Links: ', ('link', 'guide.pdf', 'guide.pdf')], {'page': 1}, role='links')
    digest = hashlib.sha256(b'the report').digest()
    outline = explicit_text_outline(read_native(builder.finish(), format='pdf', input_digest=digest, stem='report'))
    base = serving.config().index_path
    path = candidates.begin_generation(base)
    create_index(path)
    with closing(connections.open_db(path)) as conn:
        write_document(conn, IndexedDocument(
            workspace_id='ws-test', source_path='docs/report.pdf', corpus_state='live', input_sha256=digest.hex(),
            outline=outline, extraction={
                'format': 'pdf', **package_identity('pdf'), 'sections': [], 'omissions': [], 'omission_notes': []},
        ))
        conn.commit()
    with operation_scope('daecore.cli.refresh', initiator=Initiator.INTERNAL):
        publication.commit_generation(base, path)
    report = document_id('ws-test', 'docs/report.pdf')
    page = heading_id('ws-test', 'docs/report.pdf', ('Page 1',), 0)

    for cited in (report, page):
        for words in ('Links: guide.pdf', 'Page 1\n\nPage 1 of'):
            refused = _cite(store, target, [{'target_id': cited, 'target_quote': words}])
            assert (refused['ok'], refused['code']) == (False, 'quote_not_found'), (cited, words)
            assert "only where the file's reader wrote it" in refused['error']
    assert _cite(store, target, [{'target_id': report, 'target_quote': 'Page 1'}])['ok'] is True
    (made,) = store.get(target.id).citations
    assert made['target_span'][0] == outline.text.encode().index(b'Page 1 of')


@pytest.mark.usefixtures('generation_publication_authority')
def test_a_quoted_passage_reindexed_under_a_new_id_renews_in_the_text_that_holds_it(correction_store):
    from daecore.documents.identity import document_id

    serving, store, target = correction_store
    first = _publish_passage(serving, 'Restart the worker after each deploy.')
    assert _cite(store, target, [{'target_id': first, 'target_quote': 'Restart the worker'}])['ok'] is True
    (made,) = store.get(target.id).citations

    # The passage changes, so it is indexed again under a new id; its quoted words are still there.
    second = _publish_passage(serving, 'Restart the worker after each deploy. Restart the worker first.')
    assert second != first
    refused = shown_packet(citations.update_citations(
        target.id, model='claude-test', renew=[made['edge_id']], **tool_revision_arguments(target.id)))
    assert (refused['ok'], refused['code']) == (False, 'ambiguous_quote'), 'the words occur twice in the file'

    _publish_passage(serving, 'Always: Restart the worker after each deploy.')
    renewed = shown_packet(citations.update_citations(
        target.id, model='claude-test', renew=[made['edge_id']], **tool_revision_arguments(target.id)))

    assert renewed['ok'] is True and renewed['reasserted'] == [shown(made['edge_id'])], (renewed.get('code'), renewed.get('error'))
    (now,) = store.get(target.id).citations
    assert (now['edge_id'], now['target_quote']) == (made['edge_id'], made['target_quote'])
    assert now['target_id'] == document_id('ws-test', 'docs/runbook.md')


@pytest.mark.usefixtures('generation_publication_authority')
def test_a_renewed_passage_citation_stays_in_the_section_that_held_its_words(correction_store):
    from daecore.documents.identity import heading_id

    serving, store, target = correction_store
    first = _publish_passage(serving, 'Restart the worker after each deploy.', document=(
        '# Runbook\n\nRestart the worker after each deploy.\n\n# Later\n\nDrain the queue first.\n'))
    assert _cite(store, target, [{'target_id': first, 'target_quote': 'Restart the worker'}])['ok'] is True
    (made,) = store.get(target.id).citations

    def renew():
        return shown_packet(citations.update_citations(
            target.id, model='claude-test', renew=[made['edge_id']], **tool_revision_arguments(target.id)))

    # The passage is indexed again under a new id, and its words now lie only under another heading.
    _publish_passage(serving, 'Drain the queue first.', document=(
        '# Runbook\n\nDrain the queue first.\n\n# Later\n\nRestart the worker after each deploy.\n'))
    refused = renew()
    assert (refused['ok'], refused['code']) == (False, 'quote_not_found'), refused.get('error')
    assert 'does not occur in the section that held the quoted words' in refused['error']
    assert [entry['target_id'] for entry in store.get(target.id).citations] == [made['target_id']]

    _publish_passage(serving, 'Always: Restart the worker after each deploy.', document=(
        '# Runbook\n\nAlways: Restart the worker after each deploy.\n\n# Later\n\nDrain the queue first.\n'))
    renewed = renew()
    assert renewed['ok'] is True, (renewed.get('code'), renewed.get('error'))
    (now,) = store.get(target.id).citations
    assert (now['edge_id'], now['target_binding']['heading']['path']) == (made['edge_id'], ['Runbook'])
    assert now['target_id'] == heading_id('ws-test', 'docs/runbook.md', ('Runbook',), 0)

    # Renewed once, the citation names the heading; a later renewal still keeps the words in it.
    _publish_passage(serving, 'Drain the queue first.', document=(
        '# Runbook\n\nDrain the queue first.\n\n# Later\n\nAlways: Restart the worker after each deploy.\n'))
    again = renew()
    assert (again['ok'], again['code']) == (False, 'quote_not_found'), again.get('error')


@pytest.mark.usefixtures('generation_publication_authority')
def test_a_renewed_heading_citation_finds_its_heading_by_its_words_when_renamed(correction_store):
    from daecore.documents.identity import heading_id

    serving, store, target = correction_store
    _publish_passage(serving, 'Restart the worker after each deploy.', document=(
        '# Runbook\n\nRestart the worker after each deploy.\n\n# Later\n\nDrain the queue first.\n'))
    runbook = heading_id('ws-test', 'docs/runbook.md', ('Runbook',), 0)
    assert _cite(store, target, [{'target_id': runbook, 'target_quote': 'Restart the worker'}])['ok'] is True
    (made,) = store.get(target.id).citations

    def renew():
        return shown_packet(citations.update_citations(
            target.id, model='claude-test', renew=[made['edge_id']], **tool_revision_arguments(target.id)))

    # The file changes elsewhere: the heading still holds the words.
    _publish_passage(serving, 'Restart the worker after each deploy.', document=(
        '# Runbook\n\nRestart the worker after each deploy.\n\n# Later\n\nDrain the queue first, then check.\n'))
    first = renew()
    assert first['ok'] is True, (first.get('code'), first.get('error'))
    # Renamed with its words unchanged, the heading is the same section, named by its new title.
    _publish_passage(serving, 'Restart the worker after each deploy.', document=(
        '# Operations\n\nRestart the worker after each deploy.\n\n# Later\n\nDrain the queue first, then check.\n'))
    second = renew()
    assert second['ok'] is True, (second.get('code'), second.get('error'))
    (now,) = store.get(target.id).citations
    assert (now['target_id'], now['target_binding']['heading']['path']) == (
        heading_id('ws-test', 'docs/runbook.md', ('Operations',), 0), ['Operations'])


@pytest.mark.usefixtures('generation_publication_authority')
def test_a_renewed_citation_of_the_whole_file_finds_its_words_anywhere_in_it(correction_store):
    from daecore.documents.identity import document_id

    serving, store, target = correction_store
    _publish_passage(serving, 'Restart the worker after each deploy.', document=(
        '# Runbook\n\nRestart the worker after each deploy.\n\n# Later\n\nDrain the queue first.\n'))
    whole = document_id('ws-test', 'docs/runbook.md')
    assert _cite(store, target, [{'target_id': whole, 'target_quote': 'Restart the worker'}])['ok'] is True
    (made,) = store.get(target.id).citations
    assert made['target_binding']['heading']['path'] == ['Runbook']

    # The words move under another heading: a citation of the file still holds them.
    _publish_passage(serving, 'Drain the queue first.', document=(
        '# Runbook\n\nDrain the queue first.\n\n# Later\n\nRestart the worker after each deploy.\n'))
    renewed = shown_packet(citations.update_citations(
        target.id, model='claude-test', renew=[made['edge_id']], **tool_revision_arguments(target.id)))
    assert renewed['ok'] is True, (renewed.get('code'), renewed.get('error'))
    (now,) = store.get(target.id).citations
    assert (now['target_id'], now['target_binding']['heading']['path']) == (whole, ['Later'])


@pytest.mark.usefixtures('generation_publication_authority')
def test_an_ambiguous_id_is_refused_for_the_citation_that_names_it(correction_store, monkeypatch):
    from daecore.evidence_identity import resolve as resolve_id
    from daecore.memory import reference

    serving, store, target = correction_store
    passage = _publish_passage(serving, 'Restart the worker after each deploy.')
    ambiguous = 'corp_' + 'a' * 8
    resolve = reference.resolve_evidence_reference

    def several(ref, **kwargs):
        if ref == ambiguous:
            return resolve_id(ref, ('corp_' + 'a' * 64, 'corp_' + 'a' * 63 + 'b'))
        return resolve(ref, **kwargs)

    monkeypatch.setattr(reference, 'resolve_evidence_reference', several)
    refused = _cite(store, target, [{'target_id': passage, 'target_quote': 'Restart the worker'}, {'target_id': ambiguous}])

    assert (refused['ok'], refused['code']) == (False, 'ambiguous_id')
    assert refused['error'].startswith('add[1]: '), refused['error']


@pytest.mark.usefixtures('generation_publication_authority')
def test_a_citation_batch_loads_one_document_for_all_its_heading_targets(correction_store, monkeypatch):
    from daecore.documents import identity
    from daecore.memory.records.citations import CitationInput
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope
    from daecore.server.tools._evidence import corpus_citation_resolver
    from daecore.storage.index import document_reads as documents

    serving, _store, _target = correction_store
    path = candidates.begin_generation(serving.config().index_path)
    create_index(path)
    body = '\n'.join(f'# Heading {number}\n\nPassage {number}.\n' for number in range(32))
    with closing(connections.open_db(path)) as conn:
        write_source_document(conn, workspace_id='ws-test', source_path='many.md', text=body)
        conn.commit()
    with operation_scope('daecore.cli.refresh', initiator=Initiator.INTERNAL):
        publication.commit_generation(serving.config().index_path, path)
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

        path = candidates.begin_generation(base)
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
            publication.commit_generation(base, path)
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
    result = _cite(store, target, [{'target_id': reference, 'target_quote': 'Current corpus evidence'}])
    assert len(calls) >= 2, 'the retired reader was not retried'
    assert result['ok'] is retained
    if retained:
        assert [entry['target_id'] for entry in store.get(target.id).citations] == [reference]
    else:
        assert result['code'] == 'not_found'


@pytest.mark.usefixtures('generation_publication_authority')
def test_a_replacement_carries_a_document_citation_as_it_was_made(correction_store):
    """Carry-over judges a stored document citation in the published index, keeping its binding."""
    from daecore.documents.identity import document_id
    from daecore.memory.records.citations import CitationInput
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope
    from daecore.server.tools._evidence import corpus_citation_resolver, judge_document_citations

    serving, store, _target = correction_store
    path = candidates.begin_generation(serving.config().index_path)
    create_index(path)
    with closing(connections.open_db(path)) as conn:
        write_source_document(conn, workspace_id='ws-test', source_path='docs/pool.md',
                              text='# Pool\n\nThe pool size was measured at ten.\n')
        conn.commit()
    with operation_scope('daecore.cli.refresh', initiator=Initiator.INTERNAL):
        publication.commit_generation(serving.config().index_path, path)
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
                                    words='The pool size was measured at ten.')}
    target = store.remember('The pool size is ten.', citations=(CitationInput(pool, target_quote='measured at ten'),),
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
