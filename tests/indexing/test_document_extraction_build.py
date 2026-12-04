"""Document source locations survive real full/delta publication and recovery."""
from __future__ import annotations

import json
import zipfile
from contextlib import closing

import pytest

from daecore.config import Config, LiveReindexConfig, SourceConfig
from daecore.documents.locators import LocatorError, locate_citation, mapped_span
from daecore.documents.resolution import LinkSource, resolve_link
from daecore.memory.evidence_inspection import inspect_evidence
from daecore.server.packets import inspection_result
from daecore.server.rendering import ReplyView, render
from daecore.storage.index import connections, document_writers, file_ledger, model_policy
from daecore.storage.index.link_view import IndexLinkView
from daecore.storage.index.pointer import read_pointer
from daecore.workspace.registry import WorkspaceEntry
from tests._helpers import extracted_documents as fixtures
from tests._helpers.watching import apply_file_turn
from tests._helpers.workspace_registry import register_workspace
from tests.indexing.test_source_documents import _build, _documents

pytestmark = [pytest.mark.ci, pytest.mark.usefixtures('held_decoder', 'index_and_store_write_authority', 'model_free_release')]


@pytest.fixture
def document_workspace(tmp_path):
    root = tmp_path / 'repo'
    docs = root / 'docs'
    docs.mkdir(parents=True)
    for suffix in ('pdf', 'html', 'docx', 'pptx'):
        getattr(fixtures, suffix)(docs / f'guide.{suffix}')
    (docs / 'notes.md').write_text('# Notes\n\nUnchanged Markdown evidence.\n\n'
                                  '[Word policy](guide.docx)\n', encoding='utf-8')
    register_workspace(WorkspaceEntry(workspace_id='ws-documents', display_name='Document formats',
                                     root_path=str(root), added_at='2026-10-19T00:00:00Z'))
    from tests._authority_fixtures import sync_authority_with_registry

    sync_authority_with_registry({'ws-documents': '[[workspace."ws-documents".sources]]\n'
                                  'name = "docs"\npath = "docs"\nfiles = ["*"]\n'})
    return Config(repo_root=root, config_path=None, index_path=root / 'index.db',
                  memory_root=root / '.daecore' / 'memory', workspace_id='ws-documents',
                  embedder_model=model_policy.DEFAULT_EMBED_MODEL, reranker_model=model_policy.DEFAULT_RERANKER_MODEL,
                  sources=(SourceConfig(name='docs', path='docs', files=('*',), parser='auto'),),
                  live_reindex=LiveReindexConfig())


def _holding(config, path, words):
    """The file's one stored passage whose text holds ``words``, however its lines are broken."""
    from daecore.storage.index.payloads import hydrate_text_rows

    with closing(connections.open_db(config.index_path)) as conn:
        rows = hydrate_text_rows(conn, conn.execute(
            'SELECT content_ref, source_map FROM chunks WHERE source_path = ?', (path,)).fetchall())
    (holder,) = [row for row in rows if words in ' '.join(row['content'].split())]
    return holder


def _passages(config, path=None):
    with closing(connections.open_db(config.index_path)) as conn:
        return [tuple(row) for row in conn.execute(
            'SELECT id, source_path, content_ref, metadata FROM chunks '
            + ('WHERE source_path = ? ' if path else '') + 'ORDER BY id',
            (path,) if path else (),
        )]


def test_document_full_delta_cold_citations_and_removal(document_workspace, monkeypatch):
    config = document_workspace
    _build(config)
    before = _documents(config)
    assert len(before) == 5
    markdown = _passages(config, 'docs/notes.md')
    for suffix in ('pdf', 'html', 'docx', 'pptx'):
        stored = before[f'docs/guide.{suffix}'][0]
        assert stored.extraction['format'] == suffix
        # Inspection shows the extraction without its sections, the one part that holds the document's words.
        diagnostic = json.dumps({key: value for key, value in stored.extraction.items() if key != 'sections'})
        assert fixtures.TEXT not in diagnostic and 'Release policy' not in diagnostic
        # A literal quote binds through the real locator inside the passage that holds it, which its stored map
        # places in the document.
        span = mapped_span(stored.outline(), _holding(config, stored.source_path, fixtures.TEXT)['source_map'])
        locator = locate_citation(stored.outline(), scope='ws-documents', path=stored.source_path, passage=span,
                                  quote=fixtures.TEXT)
        assert locator.heading is not None and ' '.join(locator.quote.split()) == fixtures.TEXT
        assert span[0] <= locator.span[0] < locator.span[1] <= span[1]
        assert locator.path == stored.source_path
        if suffix == 'pdf':
            assert locator.heading.path == ('Page 1',)
        if suffix in ('pdf', 'pptx'):
            # The page or slide heading is the decoder's line, kept with the stored document: no quote binds to it.
            title = 'Page 1' if suffix == 'pdf' else 'Slide 1'
            with pytest.raises(LocatorError) as refused:
                locate_citation(stored.outline(), scope='ws-documents', path=stored.source_path, quote=title)
            assert refused.value.code == 'quote_not_found' and title in stored.outline().text
            # Where the decoder's lines lie stays in the index: inspecting the file shows neither them nor its sections.
            assert stored.extraction['generated']
            with closing(connections.open_db(config.index_path)) as conn:
                shown = inspect_evidence(stored.id, index_conn=conn)['document']['source_document']
            assert shown == {key: value for key, value in stored.extraction.items()
                             if key not in ('generated', 'sections')}
        for row in _passages(config, stored.source_path):
            source_document = json.loads(row[3])['source_document']
            assert source_document['input_sha256'] == stored.input_sha256
            assert source_document['locations']
            with closing(connections.open_db(config.index_path)) as conn:
                inspection = inspect_evidence(row[0], index_conn=conn)
            packet = inspection_result(outcome='served', duration_ms=0, inspection=inspection).packet
            for include in (frozenset(), frozenset({'occurrence'})):
                assert render(packet, ReplyView(include=include))['source_document'] == source_document
    with closing(connections.open_db(config.index_path)) as conn:
        assert file_ledger.read_file(conn, 'ws-documents', 'docs/guide.docx').notes
        view = IndexLinkView(conn, ['ws-documents'])
        source = LinkSource('ws-documents', 'docs/guide.html')
        written = next(item for item in before[source.path][0].links if item.target == 'guide.pdf')
        landed = resolve_link(written, source, view)
        assert landed.resolved and landed.document.path == 'docs/guide.pdf'
        assert landed.heading.path == ('Page 1',)
        assert not resolve_link(written, source, IndexLinkView(conn, [])).resolved
        word_link = before['docs/notes.md'][0].links[0]
        assert resolve_link(word_link, LinkSource('ws-documents', 'docs/notes.md'), view).resolved

    monkeypatch.setattr(fixtures, 'TEXT', 'Orchid now uses a supervised restart before switching deployments.')
    for suffix in ('pdf', 'html', 'docx', 'pptx'):
        path = getattr(fixtures, suffix)(config.repo_root / 'docs' / f'guide.{suffix}')
        # PDF's fixture default is bound when its helper is defined.
        if suffix == 'pdf':
            fixtures.pdf(path, (fixtures.TEXT,))
        apply_file_turn(config, path)
    changed = _documents(config)
    for suffix in ('pdf', 'html', 'docx', 'pptx'):
        assert fixtures.TEXT in changed[f'docs/guide.{suffix}'][1]
        assert changed[f'docs/guide.{suffix}'][0].input_sha256 != before[f'docs/guide.{suffix}'][0].input_sha256
    assert _passages(config, 'docs/notes.md') == markdown
    _build(config)
    assert _documents(config) == changed
    _build(config, cold=True)
    assert _documents(config) == changed

    path = config.repo_root / 'docs' / 'guide.docx'
    path.unlink()
    apply_file_turn(config, path)
    assert 'docs/guide.docx' not in _documents(config)
    assert not _passages(config, 'docs/guide.docx')
    with closing(connections.open_db(config.index_path)) as conn:
        assert not resolve_link(word_link, LinkSource('ws-documents', 'docs/notes.md'),
                                IndexLinkView(conn, ['ws-documents'])).resolved
    _build(config, cold=True)
    assert 'docs/guide.docx' not in _documents(config)


def _attention_entry(config, source_path):
    from daecore.workspace.registry import load_registry
    from daecore.workspace.scope import workspace_at_root

    with closing(connections.open_db_readonly(config.index_path, allow_wal=True)) as conn:
        owner = workspace_at_root(load_registry(), config.repo_root)
        return file_ledger.read_file(conn, owner.workspace_id, source_path)


@pytest.mark.parametrize('limit', ['size', 'html', 'office'])
def test_a_document_over_its_limit_is_left_out_by_a_delta_update(document_workspace, limit):
    config = document_workspace
    _build(config)
    name, reason = {'size': ('guide.pdf', 'input byte limit exceeded (64 MiB)'),
                    'html': ('guide.html', 'HTML parser resource limit exceeded'),
                    'office': ('guide.docx', 'Office XML parser resource limit exceeded')}[limit]
    path = config.repo_root / 'docs' / name
    source_path = f'docs/{name}'
    expected = {key: value for key, value in _documents(config).items() if key != source_path}
    if limit == 'size':
        with path.open('wb') as output:
            output.truncate(64 * 1024 * 1024 + 1)
    elif limit == 'html':
        path.write_text('<html><body>' + '<div>' * 300 + 'Text' + '</div>' * 300 + '</body></html>', encoding='utf-8')
    else:
        with zipfile.ZipFile(path, 'a') as package:
            package.writestr('deep.xml', '<node>' * 300 + 'Text' + '</node>' * 300)
    apply_file_turn(config, path)
    # The index matches the files: the document's older passages are gone.
    assert _documents(config) == expected
    assert not _passages(config, source_path)
    entry = _attention_entry(config, source_path)
    assert entry.verdict == 'left_out' and entry.detail.startswith(reason)


def test_document_failure_does_not_replace_the_published_generation(document_workspace, monkeypatch):
    config = document_workspace
    _build(config)
    before = _documents(config)
    passages = _passages(config)
    pointer = read_pointer(config.index_path)
    path = config.repo_root / 'docs' / 'guide.pdf'
    fixtures.pdf(path, ('A changed deployment needs an explicit rollback decision.',))
    writer = document_writers.write_document

    def fail_after_write(conn, document):
        writer(conn, document)
        raise OSError('interrupted document publication')

    with monkeypatch.context() as fault:
        fault.setattr(document_writers, 'write_document', fail_after_write)
        with pytest.raises(OSError, match='interrupted document'):
            apply_file_turn(config, path)
    assert _documents(config) == before
    assert _passages(config) == passages
    assert read_pointer(config.index_path) == pointer
    apply_file_turn(config, path)
    assert _documents(config)['docs/guide.pdf'] != before['docs/guide.pdf']


_NOTES_SOURCE = '[[workspace."ws-discovery".sources]]\nname = "notes"\npath = "notes.md"\n'


def _built_document_workspace(tmp_path, monkeypatch, stanza, *, notes=True):
    """A guide PDF and, unless ``notes`` is false, Markdown notes, already published under ``stanza``."""

    from daecore.config import load_config
    from daecore.retrieval import rebuild
    from daecore.workspace.registry import load_registry
    from tests._authority_fixtures import sync_authority_with_registry

    root = tmp_path / 'repo'
    root.mkdir()
    path = fixtures.pdf(root / 'guide.pdf')
    if notes:
        (root / 'notes.md').write_text('# Notes\n\n' + fixtures.TEXT, encoding='utf-8')
    entry = WorkspaceEntry(workspace_id='ws-discovery', display_name='Discovery', root_path=str(root),
                           added_at='2026-10-19T00:00:00Z')
    register_workspace(entry)
    sync_authority_with_registry({'ws-discovery': stanza})
    config = load_config(repo_root=root)
    rebuild.build_global_index(config, load_registry())
    assert set(_documents(config)) == ({'guide.pdf', 'notes.md'} if notes else {'guide.pdf'})
    return entry, config, path


def _origins(config, source_path):
    with closing(connections.open_db(config.index_path)) as conn:
        return {row[0] for row in conn.execute('SELECT origin FROM chunks WHERE source_path = ?', (source_path,))}


@pytest.mark.parametrize('declared', [False, True])
@pytest.mark.parametrize('fault', ['worker_exit', 'worker_io', 'worker_output'])
def test_discovery_extraction_failure_preserves_the_full_published_index(tmp_path, monkeypatch, declared, fault):
    from daecore.retrieval import rebuild
    from daecore.workspace.registry import load_registry
    from tests._helpers import decoder_program

    entry, config, path = _built_document_workspace(tmp_path, monkeypatch, _NOTES_SOURCE if declared else '')
    before, passages, pointer = _documents(config), _passages(config), read_pointer(config.index_path)
    assert _origins(config, 'guide.pdf') == {'discovered'}

    if fault == 'worker_io':
        monkeypatch.setattr(decoder_program, 'command', lambda: [str(tmp_path / 'missing-decoder.exe')])
    else:
        fixtures.answer_with(monkeypatch, 'oversized' if fault == 'worker_output' else 'crash')
    fixtures.pdf(path, ('Edited text whose decoder fails on this attempt.',))
    result = rebuild.build_global_index(config, load_registry())
    assert 'publication_incomplete' not in result
    assert _documents(config) == before
    assert _passages(config) == passages
    assert read_pointer(config.index_path) != pointer
    with closing(connections.open_db_readonly(config.index_path, allow_wal=True)) as conn:
        row = file_ledger.read_file(conn, entry.workspace_id, 'guide.pdf')
        assert row.verdict == 'indexed' and row.next_attempt_at
        assert row.attempt_cause == {
            'worker_io': 'decoder_start', 'worker_exit': 'decoder_crash', 'worker_output': 'decoder_reply'}[fault]


@pytest.mark.parametrize('origin', ['discovered', 'additive', 'declared'])
def test_an_oversized_document_is_left_out_of_a_full_build(tmp_path, monkeypatch, caplog, origin):
    from daecore.retrieval import rebuild
    from daecore.workspace.registry import load_registry

    stanza = {
        'discovered': '',
        'additive': _NOTES_SOURCE,
        'declared': _NOTES_SOURCE + '[[workspace."ws-discovery".sources]]\nname = "guide"\npath = "guide.pdf"\n'
                    '[workspace."ws-discovery".discovery]\nenabled = false\n',
    }[origin]
    _entry, config, path = _built_document_workspace(tmp_path, monkeypatch, stanza)
    assert _origins(config, 'guide.pdf') == {'declared' if origin == 'declared' else 'discovered'}
    with path.open('wb') as output:
        output.truncate(64 * 1024 * 1024 + 1)
    caplog.clear()
    rebuild.build_global_index(config, load_registry())
    # The index matches the files: the oversized document's older passages are gone.
    assert set(_documents(config)) == {'notes.md'}
    assert not _passages(config, 'guide.pdf')
    entry = _attention_entry(config, 'guide.pdf')
    assert (entry.verdict, entry.detail) == ('left_out', 'input byte limit exceeded (64 MiB)')
    assert entry.lane == ('declared' if origin == 'declared' else 'discovered')


@pytest.mark.parametrize('build', ['scoped', 'full', 'cold'])
@pytest.mark.parametrize('origin', ['discovered', 'declared'])
def test_a_workspace_whose_only_document_is_left_out_is_emptied(tmp_path, monkeypatch, capsys, origin, build):
    from types import SimpleNamespace

    from daecore.cli.commands.sources import cmd_sources
    from daecore.retrieval import rebuild
    from daecore.storage.index import file_ledger
    from daecore.workspace.registry import load_registry

    stanza = '' if origin == 'discovered' else (
        '[[workspace."ws-discovery".sources]]\nname = "guide"\npath = "guide.pdf"\n')
    _entry, config, path = _built_document_workspace(tmp_path, monkeypatch, stanza, notes=False)
    with path.open('wb') as output:
        output.truncate(64 * 1024 * 1024 + 1)
    before = read_pointer(config.index_path)
    result = rebuild.rebuild_index(config, load_registry(), workspace_id='ws-discovery' if build == 'scoped' else None,
                                   cold=build == 'cold')
    # Unlike a moved root, the file is still there: its older copy goes and the reason is recorded.
    assert not result.get('publication_incomplete')
    assert read_pointer(config.index_path).generation == before.generation + 1
    assert not _documents(config)
    assert not _passages(config, 'guide.pdf')
    with closing(connections.open_db(config.index_path)) as conn:
        row = file_ledger.read_file(conn, 'ws-discovery', 'guide.pdf')
    assert (row.lane, row.verdict, row.detail) == (origin, 'left_out', 'input byte limit exceeded (64 MiB)')
    capsys.readouterr()
    cmd_sources(SimpleNamespace(workspace='ws-discovery', path='guide.pdf'))
    assert 'input byte limit exceeded (64 MiB)' in capsys.readouterr().out


@pytest.mark.parametrize('cold', [False, True], ids=['warm', 'cold'])
def test_a_left_out_document_excuses_only_its_own_workspace_from_the_empty_guard(tmp_path, monkeypatch, cold):
    from daecore.config import load_config
    from daecore.retrieval import rebuild
    from daecore.retrieval.build.ledger_candidate import EmptyRebuildError
    from daecore.workspace.registry import load_registry
    from tests._authority_fixtures import sync_authority_with_registry

    _entry, config, path = _built_document_workspace(tmp_path, monkeypatch, '', notes=False)
    other = tmp_path / 'other'
    other.mkdir()
    notes = other / 'notes.md'
    notes.write_text('# Notes\n\n' + fixtures.TEXT, encoding='utf-8')
    register_workspace(WorkspaceEntry(workspace_id='ws-other', display_name='Other', root_path=str(other),
                                      added_at='2026-10-19T00:00:00Z'))
    sync_authority_with_registry()
    config = load_config(repo_root=tmp_path / 'repo')
    rebuild.build_global_index(config, load_registry())
    before = _passages(config)
    pointer = read_pointer(config.index_path)
    assert {row[1] for row in before} == {'guide.pdf', 'notes.md'}
    notes.unlink()
    with path.open('wb') as output:
        output.truncate(64 * 1024 * 1024 + 1)
    # The other workspace emptied with nothing recorded, as a moved root would.
    with pytest.raises(EmptyRebuildError, match='refusing to wipe it'):
        rebuild.rebuild_index(config, load_registry(), cold=cold)
    assert _passages(config) == before
    assert read_pointer(config.index_path) == pointer


def test_sync_asks_for_no_rebuild_over_an_unchanged_document_without_text(tmp_path):
    """A PDF with no text layer is left out with its reason, and only a change to it makes sync refresh.

    A PDF with one page without text is indexed, and its parser record says content was omitted.
    """
    import os

    from daecore.config import load_config
    from daecore.retrieval import rebuild
    from daecore.sync.catchup import catch_up_all
    from daecore.workspace.registry import load_registry
    from tests._authority_fixtures import sync_authority_with_registry

    root = tmp_path / 'repo'
    root.mkdir()
    scan = fixtures.pdf(root / 'scan.pdf', ('',))
    fixtures.pdf(root / 'mixed.pdf', (fixtures.TEXT, ''))
    (root / 'notes.md').write_text('# Notes\n\n' + fixtures.TEXT, encoding='utf-8')
    register_workspace(WorkspaceEntry(workspace_id='ws-discovery', display_name='Discovery', root_path=str(root),
                                      added_at='2026-10-19T00:00:00Z'))
    sync_authority_with_registry({'ws-discovery': ''})
    config = load_config(repo_root=root)
    rebuild.build_global_index(config, load_registry())
    assert set(_documents(config)) == {'notes.md', 'mixed.pdf'} and not _passages(config, 'scan.pdf')
    entry = _attention_entry(config, 'scan.pdf')
    assert (entry.verdict, entry.detail) == ('left_out', 'no_text_layer')
    omitted = _attention_entry(config, 'mixed.pdf')
    assert omitted.verdict == 'indexed' and omitted.notes
    assert _passages(config, 'mixed.pdf')

    def refreshes():
        asked = []
        lanes = catch_up_all(refresh=lambda entry: asked.append(None if entry is None else entry.workspace_id) or 0)
        assert all(lane.ok for lane in lanes if lane.family == 'corpus')
        return asked

    assert refreshes() == [] and refreshes() == []
    # Another document without text in its place: the same check now finds the workspace behind.
    stamp = scan.stat().st_mtime
    fixtures.pdf(scan, ('', ''))
    os.utime(scan, (stamp + 5, stamp + 5))
    assert refreshes() == []
    reread = _attention_entry(config, 'scan.pdf')
    assert reread.verdict_fingerprint != entry.verdict_fingerprint and reread.detail == 'no_text_layer'
