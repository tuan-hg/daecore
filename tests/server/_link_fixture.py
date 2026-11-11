"""Real canonical memory and a serving index for link-read boundary tests."""
from __future__ import annotations

import hashlib
import os
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.documents.identity import document_id
from daecore.documents.outline import outline_document
from daecore.memory import index_projection
from daecore.memory.correction import supersede_record
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.records.citations import (
    CitationInput,
)
from daecore.server.lifecycle import get_context as serving_context
from daecore.storage.index import chunk_projection, connections, model_policy
from daecore.storage.index.document_writers import IndexedDocument, delete_document, write_document
from tests._helpers.document_targets import document_target
from tests._helpers.evidence_ids import stored
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.replies import shown_packet
from tests._helpers.serving_index import generation_lease_when_free
from tests._server_test_helpers import _BASIC_TOML, configured_server

WS, OTHER = 'ws-test', 'ws-other'
TEXTS = {
    (WS, 'docs/guide.md'): '# Guide\n\nRun the installer twice.\n\nSee [the notes](notes.md).\n',
    (WS, 'docs/notes.md'): '# Notes\n\nRebuild the index first.\n',
    (WS, 'docs/moving.md'): '# Moving\n\nThis file moves soon.\n',
    (OTHER, 'docs/other.md'): '# Other\n\nOther words live here.\n',
}
QUOTES = {
    'docs/guide.md': 'Run the installer twice.', 'docs/notes.md': 'Rebuild the index first.',
    'docs/moving.md': 'This file moves soon.', 'docs/other.md': 'Other words live here.',
}


def _write(conn, workspace, path, text):
    write_document(conn, IndexedDocument(
        workspace_id=workspace, source_path=path, corpus_state='live',
        input_sha256=hashlib.sha256(text.encode()).hexdigest(), outline=outline_document(text, markdown=True),
    ))


def _resolve(reference):
    for (workspace, path), text in TEXTS.items():
        if reference == document_id(workspace, path):
            return document_target(reference, text, scope=workspace, path=path)
    return None


@pytest.fixture
def served(monkeypatch):
    """browse and fetch_stats over a provisioned store and a serving index of two workspaces."""
    from daecore.memory.store import MemoryStore
    from daecore.workspace.registry import WorkspaceEntry, register_workspace
    from tests._helpers.chunk_geometry import character_geometry, stamp_build_contract_meta
    from tests._helpers.chunks import make_chunk, project_chunks
    from tests._helpers.execution_profile import stamp_embedding_execution

    server, _ = configured_server(_BASIC_TOML)
    other = Path(os.environ['DAECORE_HOME']) / 'other'
    other.mkdir()
    register_workspace(WorkspaceEntry(workspace_id=OTHER, display_name='other', root_path=str(other)))
    with closing(MemoryStore(serving_context().config())) as provisioned:
        provisioned.list_events()
    base = serving_context().config().index_path
    with closing(connections.open_db(base)) as conn:
        chunk_projection.init_schema(conn, embed_dim=3)
        stamp_build_contract_meta(conn, character_geometry())
        stamp_embedding_execution(conn)
        for (workspace, path), text in TEXTS.items():
            _write(conn, workspace, path, text)
        # One source passage of the guide: the files holding the population's
        # passages are the ones whose written links are counted.
        passage = project_chunks([make_chunk(
            TEXTS[(WS, 'docs/guide.md')], source_path='docs/guide.md', section_path='# Guide', workspace_id=WS,
        )])[0]
        chunk_projection.insert_chunk(conn, chunk=passage, embedding=[0.25] * 3, now_epoch=0)
        conn.commit()
    monkeypatch.setattr(model_policy, 'infer_embed_dim', lambda _model: 3)
    tools = {entry.name: entry.fn for entry in server.mcp._tool_manager.list_tools()}
    with generation_lease_when_free(base):
        yield SimpleNamespace(browse=tools['browse'], stats=tools['fetch_stats'], tools=tools, base=base,
                              store=serving_context().memory_store(prepare=False))


def _project(served, *ids, consent=None):
    with closing(connections.open_db(served.base)) as conn:
        for record_id in ids:
            index_projection.project_record(conn, served.store.get(record_id), [0.25] * 3, consent=consent)
        conn.commit()


def _remember(served, content, *cited):
    """An owned memory citing each target: a ``(workspace, path)`` file's quoted words, or a memory id."""
    citations = tuple(
        CitationInput(target) if isinstance(target, str)
        else CitationInput(document_id(*target), target_quote=QUOTES[target[1]])
        for target in cited
    )
    record_id = served.store.remember(content, citations=citations, corpus_resolver=_resolve).record.id
    _project(served, record_id)
    return record_id


def _call(tool, **arguments) -> dict:
    return shown_packet(tool(**arguments))


def _listed(served, links, *, workspaces='all', **filters):
    """The memories one link condition selects."""
    packet = _call(served.browse, query={'where': {'links': [links], **filters}}, workspaces=workspaces)
    assert packet['ok'], packet
    assert packet['population']['id_prefix'] == ['mem_', 'imp_']
    return {stored(served.store, item['id']) for item in packet['items']}


@pytest.fixture
def graph(served):
    """Memories with every kind of link the filter tells apart."""
    ids = SimpleNamespace()
    ids.current = _remember(served, 'The installer runs twice.', (WS, 'docs/guide.md'))
    ids.stale = _remember(served, 'The index is rebuilt first.', (WS, 'docs/notes.md'))
    ids.moved = _remember(served, 'This file moves.', (WS, 'docs/moving.md'))
    ids.other = _remember(served, 'Other words are elsewhere.', (OTHER, 'docs/other.md'))
    ids.linking = _remember(served, 'Read [the guide](docs/guide.md) before installing.')
    # A web address and a path in plain prose are not links to a file here.
    ids.web = _remember(served, 'The vendor explains it at [their site](https://example.com/guide).')
    ids.prose = _remember(served, 'The steps live in docs/guide.md for now.')
    ids.plain = _remember(served, 'Nothing links from here.')
    ids.cites_memory = _remember(served, 'The plain note stands.', ids.plain)
    ids.old = _remember(served, 'The port is 3001.')
    ids.cites_old = _remember(served, 'Deploys use the old port.', ids.old)
    ids.new = _remember(served, 'The port is 3000.')
    supersede_record(served.store, ids.old, CorrectionRequest(
        reason='The port moved.', expected_revisions=reviewed_revisions(served.store, [ids.old, ids.new]),
    ), replacement=Replacement(served.store.get(ids.new)),
    )
    with closing(connections.open_db(served.base)) as conn:
        delete_document(conn, WS, 'docs/notes.md')
        delete_document(conn, WS, 'docs/moving.md')
        _write(conn, WS, 'docs/archive/moving.md', TEXTS[(WS, 'docs/moving.md')])
        index_projection.remove_record(conn, ids.old)
        conn.commit()
    return ids
