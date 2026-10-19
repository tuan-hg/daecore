"""Document source locations survive real full/delta publication and recovery."""
from __future__ import annotations

import json
import zipfile
from contextlib import closing

import pytest

from daecore.config import Config, LiveReindexConfig, SourceConfig
from daecore.documents.locators import locate_citation
from daecore.documents.resolution import LinkSource, resolve_link
from daecore.input_budget import InputBudgetExceeded
from daecore.memory.evidence_inspection import inspect_evidence
from daecore.retrieval import delta
from daecore.server.packets import inspection_result
from daecore.server.rendering import ReplyView, render
from daecore.storage.index import connections, document_writers, model_policy
from daecore.storage.index.document_state import IndexLinkView
from daecore.storage.index.ingestion_reports import read_ingestion_report_anomalies
from daecore.storage.index.pointer import read_pointer
from daecore.workspace.registry import WorkspaceEntry, register_workspace
from tests._helpers import extracted_documents as fixtures
from tests.indexing.test_source_documents import _build, _documents

pytestmark = [pytest.mark.ci, pytest.mark.usefixtures('index_and_store_write_authority', 'model_free_release')]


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

    sync_authority_with_registry()
    return Config(repo_root=root, config_path=None, index_path=root / 'index.db',
                  memory_root=root / '.daecore' / 'memory', workspace_id='ws-documents',
                  embedder_model=model_policy.DEFAULT_EMBED_MODEL, reranker_model=model_policy.DEFAULT_RERANKER_MODEL,
                  sources=(SourceConfig(name='docs', path='docs', recursive=True, parser='auto'),),
                  live_reindex=LiveReindexConfig())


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
        locator = locate_citation(stored.outline(), scope='ws-documents', path=stored.source_path, near=fixtures.TEXT)
        assert locator.heading is not None
        assert locator.path == stored.source_path
        if suffix == 'pdf':
            assert locator.heading.path == ('Page 1',)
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
        anomalies, _ = read_ingestion_report_anomalies(conn)
        assert any(item.source_path == 'docs/guide.docx' and item.flagged for item in anomalies)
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
        delta.delta_update_for_file(config, path)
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
    delta.delta_update_for_file(config, path)
    assert 'docs/guide.docx' not in _documents(config)
    assert not _passages(config, 'docs/guide.docx')
    with closing(connections.open_db(config.index_path)) as conn:
        assert not resolve_link(word_link, LinkSource('ws-documents', 'docs/notes.md'),
                                IndexLinkView(conn, ['ws-documents'])).resolved
    _build(config, cold=True)
    assert 'docs/guide.docx' not in _documents(config)


def test_document_failure_does_not_replace_the_published_generation(document_workspace, monkeypatch):
    config = document_workspace
    _build(config)
    before = _documents(config)
    passages = _passages(config)
    pointer = read_pointer(config.index_path)
    path = config.repo_root / 'docs' / 'guide.pdf'
    original = path.read_bytes()
    with path.open('wb') as output:
        output.truncate(64 * 1024 * 1024 + 1)
    with pytest.raises(InputBudgetExceeded):
        delta.delta_update_for_file(config, path)
    assert _documents(config) == before
    assert _passages(config) == passages
    assert read_pointer(config.index_path) == pointer
    path.write_bytes(original)

    html = config.repo_root / 'docs' / 'guide.html'
    original_html = html.read_bytes()
    html.write_text('<html><body>' + '<div>' * 300 + 'Text' + '</div>' * 300 + '</body></html>', encoding='utf-8')
    with pytest.raises(InputBudgetExceeded, match='HTML parser resource limit'):
        delta.delta_update_for_file(config, html)
    assert _documents(config) == before
    assert _passages(config) == passages
    assert read_pointer(config.index_path) == pointer
    html.write_bytes(original_html)

    word = config.repo_root / 'docs' / 'guide.docx'
    original_word = word.read_bytes()
    with zipfile.ZipFile(word, 'a') as package:
        package.writestr('deep.xml', '<node>' * 300 + 'Text' + '</node>' * 300)
    with pytest.raises(InputBudgetExceeded, match='Office XML parser resource limit'):
        delta.delta_update_for_file(config, word)
    assert _documents(config) == before
    assert _passages(config) == passages
    assert read_pointer(config.index_path) == pointer
    word.write_bytes(original_word)

    fixtures.pdf(path, ('A changed deployment needs an explicit rollback decision.',))
    writer = document_writers.write_document

    def fail_after_write(conn, document):
        writer(conn, document)
        raise OSError('interrupted document publication')

    with monkeypatch.context() as fault:
        fault.setattr(document_writers, 'write_document', fail_after_write)
        with pytest.raises(OSError, match='interrupted document'):
            delta.delta_update_for_file(config, path)
    assert _documents(config) == before
    assert _passages(config) == passages
    assert read_pointer(config.index_path) == pointer
    delta.delta_update_for_file(config, path)
    assert _documents(config)['docs/guide.pdf'] != before['docs/guide.pdf']


@pytest.mark.parametrize('declared', [False, True])
@pytest.mark.parametrize('fault', ['size', 'worker_exit', 'worker_io', 'worker_output'])
def test_discovery_extraction_failure_preserves_the_full_published_index(tmp_path, monkeypatch, declared, fault):
    from types import SimpleNamespace

    from daecore import document_extraction
    from daecore.config import load_config
    from daecore.retrieval import embedders, workspace_resolution
    from daecore.retrieval.build import global_build
    from daecore.workspace.registry import load_registry
    from tests._authority_fixtures import sync_authority_with_registry
    from tests.admission._support import _inject_stub_prototypes, _MarkerEmbedder

    root = tmp_path / 'repo'
    root.mkdir()
    path = fixtures.pdf(root / 'guide.pdf')
    (root / 'notes.md').write_text('# Notes\n\n' + fixtures.TEXT, encoding='utf-8')
    entry = WorkspaceEntry(workspace_id='ws-discovery', display_name='Discovery', root_path=str(root),
                           added_at='2026-10-19T00:00:00Z')
    register_workspace(entry)
    sync_authority_with_registry({'ws-discovery': (
        '[[workspace."ws-discovery".sources]]\nname = "notes"\npath = "notes.md"\n' if declared else ''
    )})
    _inject_stub_prototypes(monkeypatch)
    embed = _MarkerEmbedder({'JUNKMARK': [0., 1.]}, [1., 0.])
    monkeypatch.setattr(embedders, 'make_admission_embedder',
                        lambda **_kwargs: SimpleNamespace(embed=lambda texts, **_options: embed(texts)))
    config = load_config(repo_root=root)
    global_build.build_global_index(config, load_registry())
    before, passages, pointer = _documents(config), _passages(config), read_pointer(config.index_path)
    assert set(before) == {'guide.pdf', 'notes.md'}
    with closing(connections.open_db(config.index_path)) as conn:
        assert {row[0] for row in conn.execute(
            "SELECT origin FROM chunks WHERE source_path = 'guide.pdf'"
        )} == {'discovered'}

    if fault == 'size':
        with path.open('wb') as output:
            output.truncate(64 * 1024 * 1024 + 1)
        error, message = InputBudgetExceeded, 'input byte budget'
    else:
        run_worker = document_extraction.run_captured

        def failed_worker(*_args, **_kwargs):
            if fault == 'worker_io':
                raise OSError('decoder launch unavailable')
            if fault == 'worker_output':
                from daecore.subprocesses import python_command

                return run_worker(python_command('print("x" * 9000)'), timeout=10, max_output=8192)
            return SimpleNamespace(returncode=1)

        monkeypatch.setattr(document_extraction, 'run_captured', failed_worker)
        error, message = RuntimeError, 'document extraction'
    with pytest.raises(error, match=message):
        workspace_resolution.resolve_workspace_config(entry, embedder_model=config.embedder_model,
                                                      persistent_admission_cache=False)
    with pytest.raises(error, match=message):
        global_build.build_global_index(config, load_registry())
    assert _documents(config) == before
    assert _passages(config) == passages
    assert read_pointer(config.index_path) == pointer
