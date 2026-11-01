"""Exact corpus inspections and automatic context share one honest read."""
from __future__ import annotations

import sqlite3
from contextlib import closing
from contextvars import copy_context

import pytest

from daecore.memory.evidence_inspection import SOURCE_CONTEXT_UNAVAILABLE
from daecore.storage.index import chunk_projection, connections, payloads
from tests._helpers.chunks import make_chunk, project_chunks
from tests._helpers.replies import rendered, serialized
from tests.server.test_recall_support import served as served

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
_PATH = 'docs/consistent-context.md'


def _replace_source(base, texts):
    with closing(connections.open_db(base)) as writer:
        writer.execute('DELETE FROM chunks WHERE workspace_id=? AND source_path=?', ('ws-test', _PATH))
        references = []
        for chunk in project_chunks([
            make_chunk(text, source_path=_PATH, section_path=f'## Section {number}')
            for number, text in enumerate(texts)
        ]):
            rowid = chunk_projection.insert_chunk(writer, chunk=chunk, embedding=[.25] * 3, now_epoch=0)
            references.append(writer.execute('SELECT id FROM chunks WHERE rowid=?', (rowid,)).fetchone()[0])
        writer.commit()
    return references


def test_inspect_keeps_root_and_context_from_one_snapshot(served, monkeypatch):
    tools, base, _store = served
    old_root, old_neighbor = 'Use the original procedure.', 'Only the original prerequisite applies.'
    new_root, new_neighbor = 'Use the replacement procedure.', 'Only the replacement prerequisite applies.'
    root, _ = _replace_source(base, [old_root, old_neighbor])
    writer_context = copy_context()
    original = payloads.read_texts
    changed = []

    def read_then_refresh(*args, **kwargs):
        values = original(*args, **kwargs)
        if not changed and old_root in values:
            changed.append(True)
            changed.extend(writer_context.run(_replace_source, base, [new_root, new_neighbor]))
        return values

    monkeypatch.setattr(payloads, 'read_texts', read_then_refresh)
    result = rendered(tools['inspect'](id=root))
    assert changed and result['content'] == old_root
    assert [sibling['content'] for sibling in result['context']['siblings']] == [old_neighbor]
    sibling = result['context']['siblings'][0]
    assert sibling['recorded_at'] == result['recorded_at']
    assert sibling['time_basis'] == 'first_indexed'
    current = rendered(tools['inspect'](id=changed[1]))
    assert current['content'] == new_root
    assert [sibling['content'] for sibling in current['context']['siblings']] == [new_neighbor]
    assert rendered(tools['inspect'](id=root))['outcome'] == 'refused'


@pytest.mark.parametrize('include', [[], ['context']])
def test_context_failure_is_disclosed_without_retracting_exact_text(served, monkeypatch, include):
    from daecore.cli.commands.retrieval.inspection import render_inspection_markdown

    tools, base, _store = served
    root_text = 'Read this exact source text.'
    root, _ = _replace_source(base, [root_text, 'The source has a relevant neighbor.'])
    original = payloads.read_texts

    def read_then_deny(*args, **kwargs):
        values = original(*args, **kwargs)
        if root_text in values:
            args[0].set_authorizer(lambda action, name, *_rest:
                                  sqlite3.SQLITE_DENY if action == sqlite3.SQLITE_READ and name == 'chunks'
                                  else sqlite3.SQLITE_OK)
        return values

    monkeypatch.setattr(payloads, 'read_texts', read_then_deny)
    result = tools['inspect'](id=root, include=include)
    reply = rendered(result)
    assert reply['outcome'] == 'served' and reply['content'] == root_text
    assert {'code': 'source_context_unavailable', 'message': SOURCE_CONTEXT_UNAVAILABLE} in reply['notices']
    assert 'context' not in reply.get('more', [])
    if include:
        assert reply['context'] == {'unavailable': True}
    else:
        assert 'context' not in reply
    packet, _view = serialized(result)
    assert SOURCE_CONTEXT_UNAVAILABLE in render_inspection_markdown(packet['inspection'])


def test_short_corpus_context_is_useful_and_diagnostics_stay_explicit(served):
    tools, base, _store = served
    root, _ = _replace_source(base, ['A short passage.', 'Its neighboring qualification.'])
    default = rendered(tools['inspect'](id=root))
    explicit = rendered(tools['inspect'](id=root, include=['context', 'hashes']))
    assert default['content'] == explicit['content'] == 'A short passage.'
    assert default['context'] == explicit['context']
    assert default['context']['siblings'][0]['content'] == 'Its neighboring qualification.'
    assert 'context' not in default['more'] and 'hashes' in default['more']
    assert 'hashes' not in default and explicit['hashes']
    # No adjacent text is a known empty result, not useful automatic detail.
    (isolated,) = _replace_source(base, ['A standalone section.'])
    alone = rendered(tools['inspect'](id=isolated))
    assert 'context' not in alone and 'context' not in alone['more']
    requested = rendered(tools['inspect'](id=isolated, include=['context']))
    assert requested['context']['siblings'] == [] and 'unavailable' not in requested['context']
