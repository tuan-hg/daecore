"""A linked worktree selects the registered checkout's index, with an explicit citation boundary."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.server.attribution import CWD_META_KEY, request_cwd
from daecore.server.tools import citations, correction, memory
from daecore.workspace.registry import load_registry
from tests._helpers.evidence_ids import shown, stored
from tests._helpers.git import linked_checkout
from tests._helpers.mcp_context import request_context
from tests._helpers.memory_revisions import correction_arguments, tool_revision_arguments
from tests._helpers.replies import rendered, shown_packet
from tests.server.test_correction_evidence import _publish_guide
from tests.server.test_correction_evidence import correction_store as correction_store
from tests.server.test_recall_channel_fusion import _qualify_test_reranker
from tests.server.test_recall_channel_fusion import fused_recall as fused_recall


def test_worktree_search_uses_the_same_project_on_mcp_and_cli(fused_recall, monkeypatch, tmp_path, capsys):
    from daecore.cli.commands.retrieval.search import cmd_search
    from daecore.server.reads.execution import execute_search
    from daecore.server.tools import recall

    srv, reranker = fused_recall()
    _qualify_test_reranker(srv, reranker, monkeypatch)
    main = Path(load_registry().get('ws-test').root_path)
    side = linked_checkout(main, tmp_path / 'side')
    monkeypatch.setattr(recall, 'extract_request_cwd', request_cwd)
    ctx, _ = request_context('codex', meta={CWD_META_KEY: str(side)})
    result = rendered(recall.recall('passage memory', ctx=ctx))
    assert result['workspace'] == 'test'
    assert 'memory note' in str(result) and 'corpus passage' in str(result)
    assert len(reranker.calls) == 1 and any(text.startswith('corpus passage') for text in reranker.calls[0])
    checkout, = [n for n in result['notices'] if n['code'] == 'worktree_checkout']
    assert 'test' in checkout['message'] and 'corpus_workspace_unresolved' not in str(result)

    # Only replace the transport. The CLI builds its own request from the process directory.
    monkeypatch.chdir(side)
    monkeypatch.setattr('daecore.daemon.retrieval_client.execute_daemon_retrieval',
                        lambda request, **_waits: execute_search(request).response)
    capsys.readouterr()
    assert cmd_search(SimpleNamespace(query='passage memory')) == 0
    output = capsys.readouterr()
    assert 'corpus passage' in output.out and 'registered checkout' in output.err
    assert 'Results may be incomplete' not in output.err
    assert cmd_search(SimpleNamespace(query='passage memory', json=True)) == 0
    response = json.loads(capsys.readouterr().out)
    assert checkout in response['notices']
    assert response['channels']['corpus']['attempted'] and not response['channels']['corpus']['degraded']


@pytest.fixture
def worktree_guide(correction_store, generation_publication_authority, tmp_path):
    serving, store, _ = correction_store
    main = Path(load_registry().get('ws-test').root_path)
    side = linked_checkout(main, tmp_path / 'side')
    _publish_guide(serving, (main / 'docs' / 'guide.md').read_text(encoding='utf-8'))

    def context(root):
        return request_context('codex', meta={CWD_META_KEY: str(root)})[0]

    return serving, store, main, side, context


def test_worktree_memory_has_project_origin_without_relabelling_old_saves(worktree_guide):
    from daecore.memory.forget import plan_forget
    from daecore.server.tools.browse import browse

    serving, store, _, side, context = worktree_guide
    old = store.remember('A memory without any workspace.').record
    ctx = context(side / 'docs')
    saved = shown_packet(memory.remember('The worktree has a change under review.', model='test', ctx=ctx))
    assert saved['ok'], saved
    new_id = stored(store, saved['id'])
    assert store.get(new_id).workspace_id == 'ws-test' and store.get(old.id).workspace_id is None
    assert [n['code'] for n in saved['notices'] if n['code'].startswith('work')] == ['worktree_checkout']
    assert plan_forget(serving.config(), workspace='test').record_ids == (new_id,)
    origin = shown_packet(browse(query={'where': {'id_prefix': ['mem_'], 'origin_workspace': 'test'}}, ctx=ctx))
    assert origin['ok'], origin
    assert [item['id'] for item in origin['items']] == [saved['id']]
    global_read = shown_packet(browse(query={'where': {'id_prefix': ['mem_']}}, workspaces='all', ctx=ctx))
    assert {saved['id'], shown(old.id)} <= {item['id'] for item in global_read['items']}


def test_a_link_removed_during_a_session_cannot_keep_selecting_the_checkout(worktree_guide):
    from daecore.server.tools.browse import browse

    _, store, main, side, context = worktree_guide
    ctx = context(side)
    docs = {'where': {'id_prefix': ['doc_']}}
    assert shown_packet(browse(query=docs, ctx=ctx))['count'] == 2
    (main / '.git' / 'worktrees' / 'side' / 'gitdir').unlink()
    after = shown_packet(browse(query=docs, ctx=ctx))
    assert after['count'] == 0 and 'corpus_workspace_unresolved' in str(after)
    explicit = shown_packet(browse(query=docs, workspaces=['test'], ctx=ctx))
    assert explicit['count'] == 2
    saved = shown_packet(memory.remember('This request has no verified project.', model='test', ctx=ctx))
    assert saved['ok'] and store.get(stored(store, saved['id'])).workspace_id is None
    assert 'workspace_unattributed' in str(saved)
    refused = shown_packet(memory.remember('This relative path cannot select a different project.',
                                           citations=[{'target_path': 'docs/guide.md', 'target_quote': 'Release guide'}],
                                           model='test', ctx=ctx))
    assert not refused['ok'] and refused['field'] == 'citations[0].target_path'


def test_worktree_reads_identify_the_checkout_and_do_not_index_side_edits(worktree_guide):
    from daecore.documents.identity import document_id
    from daecore.server.tools.browse import browse, fetch_stats
    from daecore.server.tools.explore import explore_link
    from daecore.server.tools.inspect import inspect
    from daecore.server.tools.recall import recent_context

    _, _, _, side, context = worktree_guide
    ctx = context(side)
    docs = {'where': {'id_prefix': ['doc_']}}
    guide = document_id('ws-test', 'docs/guide.md')
    page = rendered(browse(query=docs, ctx=ctx))
    count = rendered(fetch_stats(query=docs, ctx=ctx))
    detail = rendered(inspect(guide, links=True, ctx=ctx))
    activity = rendered(recent_context(id_prefix=['doc_'], ctx=ctx))
    # Reads still support filename lookup, unlike an absolute citation.
    links = rendered(explore_link('guide.md', ctx=ctx))
    for packet in (page, count, detail, activity, links):
        assert packet['outcome'] in ('served', 'empty'), str(packet)
        notices = [n for n in packet.get('notices', ()) if n['code'] == 'worktree_checkout']
        assert len(notices) == 1 and 'test' in notices[0]['message'], str(packet)
        assert 'Saturday' not in str(packet) and str(side) not in str(packet)
    assert page['count'] == count['totals']['doc_'] == 2
    assert 'Friday' in str(page)
    assert 'Friday' in str(rendered(inspect(guide, ctx=ctx)))
    explicit = rendered(browse(query=docs, workspaces=['test'], ctx=ctx))
    assert page['workspace'] == 'test'
    assert explicit['items'] == [dict(item, workspace=page['workspace']) for item in page['items']]
    assert all(n['code'] != 'worktree_checkout' for n in explicit.get('notices', ()))


def test_worktree_citations_must_identify_the_indexed_version_even_on_retry(worktree_guide):
    from daecore.documents.identity import document_id

    _, store, main, side, context = worktree_guide
    guide = 'docs/guide.md'
    doc = document_id('ws-test', guide)
    shared = {'target_path': guide, 'target_quote': 'Release guide'}

    def save(cwd, citation, text='The release guide has a heading.'):
        return shown_packet(memory.remember(text, model='test', citations=[citation], ctx=context(cwd)))

    first = save(main, shared)
    assert first['ok'], first
    refused = save(side, shared)
    assert not refused['ok'] and refused['field'] == 'citations[0].target_path', refused
    assert 'absolute' in refused['error'] and 'target_id' in refused['error']
    assert save(main, shared)['retry']['replayed']
    for citation, code in [
        ({**shared, 'target_path': str(main / 'missing' / 'guide.md')}, 'not_indexed'),
        ({**shared, 'target_path': str(side / guide)}, 'not_indexed'),
        ({'target_id': doc, 'target_quote': 'Deploy on Saturday.'}, 'quote_not_found'),
    ]:
        # The text was saved before, so these only try to add evidence that is not in the index.
        left_out = save(side, citation)
        assert [item['code'] for item in left_out['citations_refused']] == [code], left_out
    assert len(store.get(stored(store, first['id'])).citations) == 1
    for key, target in [('target_id', doc), ('target_path', str(main / guide))]:
        result = save(side, {key: target, 'target_quote': 'Deploy on Friday.'}, f'Friday was verified by {key}.')
        assert result['ok'], result
        record = store.get(stored(store, result['id']))
        assert record.workspace_id == 'ws-test' and record.citations[0]['target_id'] == doc


def test_worktree_refusal_covers_correction_add_edit_and_source_files(worktree_guide):
    _, store, main, side, context = worktree_guide
    ctx = context(side)
    absolute = {'target_path': str(main / 'docs' / 'guide.md'), 'target_quote': 'Deploy on Friday.'}
    saved = shown_packet(memory.remember('The release date comes from the guide.', model='test',
                                         citations=[absolute], ctx=ctx))
    assert saved['ok'], saved
    reference = stored(store, saved['id'])
    before = store.get(reference).to_dict()
    relative = {'target_path': 'docs/guide.md#Release guide', 'target_quote': 'Deploy on Friday.'}
    for field, entry in [('add', {'target_path': 'src/worker.py', 'target_quote': 'def run():'}),
                         ('edit', dict(relative, edge_id=before['citations'][0]['edge_id']))]:
        result = shown_packet(citations.update_citations(
            reference, model='test', ctx=ctx, **{field: [entry]}, **tool_revision_arguments(reference)))
        assert not result['ok'] and result['field'] == f'{field}[0].target_path', result
    replacement = 'A changed schedule is under review.'
    refused = shown_packet(correction.correct_memory(
        operation='replace', correction_reason='Schedule changed.', model='test', ctx=ctx,
        new_content=replacement, citations=[relative], **correction_arguments(reference, replacement)))
    assert not refused['ok'] and refused['field'] == 'citations[0].target_path', refused
    assert store.get(reference).to_dict() == before
    corrected = shown_packet(correction.correct_memory(
        operation='replace', correction_reason='Schedule changed.', model='test', ctx=ctx,
        new_content=replacement, citations=[absolute], **correction_arguments(reference, replacement)))
    assert corrected['ok'], corrected
    assert store.get(stored(store, corrected['id'])).workspace_id == 'ws-test'
