"""The save result notes a new memory that names files of its workspace but cites none."""
from __future__ import annotations

import hashlib
import json
import os
from contextlib import closing
from pathlib import Path

import pytest

from daecore.documents.identity import document_id
from daecore.documents.outline import outline_document
from daecore.server.attribution import CWD_META_KEY
from daecore.server.lifecycle import get_context as serving_context
from daecore.storage.index import chunk_projection, connections, model_policy
from daecore.storage.index.document_writers import IndexedDocument, write_document
from tests._helpers.mcp_context import request_context
from tests._helpers.serving_index import generation_lease_when_free
from tests._server_test_helpers import _BASIC_TOML, configured_server

WS = 'ws-test'
GUIDE = '# Guide\n\nRun the installer twice.\n'
GUIDE_ID = document_id(WS, 'docs/guide.md')


@pytest.fixture
def remember(monkeypatch):
    """The registered remember tool, called from inside the test workspace,
    over a real serving index holding the guide."""
    from tests._helpers.chunk_geometry import character_geometry, stamp_build_contract_meta
    from tests._helpers.execution_profile import stamp_embedding_execution

    server, _ = configured_server(_BASIC_TOML)
    base = serving_context().config().index_path
    with closing(connections.open_db(base)) as conn:
        chunk_projection.init_schema(conn, embed_dim=3)
        stamp_build_contract_meta(conn, character_geometry())
        stamp_embedding_execution(conn)
        write_document(conn, IndexedDocument(
            workspace_id=WS, source_path='docs/guide.md', corpus_state='live',
            input_sha256=hashlib.sha256(GUIDE.encode()).hexdigest(), outline=outline_document(GUIDE, markdown=True),
        ))
        conn.commit()
    monkeypatch.setattr(model_policy, 'infer_embed_dim', lambda _model: 3)
    tool = {entry.name: entry.fn for entry in server.mcp._tool_manager.list_tools()}['remember']
    root = str(Path(os.environ['DAECORE_HOME']) / 'workspace')

    def call(content, *, citations=None, cwd=root):
        ctx, _ = request_context('codex', meta={CWD_META_KEY: cwd} if cwd else None)
        result = tool(content=content, model=None, citations=citations, ctx=ctx)
        assert not result.is_error
        return json.loads(result.content[0].text)

    with generation_lease_when_free(base):
        yield call


def _codes(packet):
    return [notice['code'] for notice in packet.get('notices', [])]


def test_a_new_memory_naming_an_indexed_file_without_citing_it_is_nudged_with_the_file(remember):
    packet = remember('The installer runs twice; see [the guide](docs/guide.md) and [twice](docs/guide.md#guide).')
    assert packet['outcome'] == 'created'
    (nudge,) = [notice for notice in packet['notices'] if notice['code'] == 'files_mentioned_uncited']
    assert nudge['files'] == ['docs/guide.md']


def test_no_nudge_when_it_cites_or_names_nothing_indexed(remember):
    cited = remember('The installer runs twice; see [the guide](docs/guide.md).',
                     citations=[{'target_id': GUIDE_ID, 'target_quote': 'Run the installer twice.'}])
    assert cited['outcome'] == 'created' and 'files_mentioned_uncited' not in _codes(cited)
    elsewhere = remember('Deploys wait for review; see [the missing page](docs/nowhere.md).')
    assert elsewhere['outcome'] == 'created' and 'files_mentioned_uncited' not in _codes(elsewhere)
    unattributed = remember('Backups run nightly; see [the guide](docs/guide.md).', cwd=None)
    assert unattributed['outcome'] == 'created' and 'files_mentioned_uncited' not in _codes(unattributed)


def test_a_check_that_cannot_run_leaves_the_saved_memory_as_it_is(remember, monkeypatch):
    def unreadable(*_args, **_kwargs):
        raise RuntimeError('the index went away')

    monkeypatch.setattr('daecore.server.reads.links.uncited_files', unreadable)
    packet = remember('The installer runs twice; see [the guide](docs/guide.md).')
    assert packet['outcome'] == 'created'
    assert 'files_mentioned_uncited' not in _codes(packet)
