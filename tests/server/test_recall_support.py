"""Recall's support flags and links hint: the only additions links make to a recall response."""
from __future__ import annotations

import hashlib
import json
from contextlib import closing, contextmanager
from typing import get_type_hints

import pytest
from pydantic import TypeAdapter

from daecore.documents.identity import document_id
from daecore.documents.outline import outline_document
from daecore.memory import index_projection
from daecore.memory.correction_request import CorrectionRequest
from daecore.memory.records.citations import CitationInput
from daecore.server.lifecycle import get_context as serving_context
from daecore.storage.index import chunk_projection, connections, model_policy
from daecore.storage.index.document_writers import IndexedDocument, write_document
from tests._helpers.document_targets import document_target
from tests._helpers.evidence_ids import shown
from tests._helpers.memory_revisions import (
    correction_arguments,
    reviewed_revisions,
    reviewed_targets,
)
from tests._helpers.replies import internal_packet, rendered, shown_packet
from tests._server_test_helpers import _BASIC_TOML, configured_server

pytestmark = pytest.mark.usefixtures('canonical_store_authority')

WS = 'ws-test'
# The quoted words' section and the rest of the file, apart.
GUIDE = '# Guide\n\nRun the installer twice.\n\n## Logs\n\nKeep the logs.\n'
GUIDE_ID = document_id(WS, 'docs/guide.md')


def _resolve(reference):
    return document_target(reference, GUIDE, scope=WS, path='docs/guide.md') if reference == GUIDE_ID else None


def _write(base, text):
    with closing(connections.open_db(base)) as conn:
        write_document(conn, IndexedDocument(
            workspace_id=WS, source_path='docs/guide.md', corpus_state='live',
            input_sha256=hashlib.sha256(text.encode()).hexdigest(), outline=outline_document(text, markdown=True),
        ))
        conn.commit()


@pytest.fixture
def served(monkeypatch, manual_memory_projection):
    """The registered recall over a real store and a real serving index holding the guide."""
    from daecore.memory.store import MemoryStore
    from tests._helpers.chunk_geometry import character_geometry, stamp_build_contract_meta
    from tests._helpers.execution_profile import stamp_embedding_execution

    server, _ = configured_server(_BASIC_TOML)
    with closing(MemoryStore(serving_context().config())) as provisioned:
        provisioned.list_events()
    base = serving_context().config().index_path
    with closing(connections.open_db(base)) as conn:
        chunk_projection.init_schema(conn, embed_dim=3)
        stamp_build_contract_meta(conn, character_geometry())
        stamp_embedding_execution(conn)
        conn.commit()
    _write(base, GUIDE)
    monkeypatch.setattr(model_policy, 'infer_embed_dim', lambda _model: 3)
    monkeypatch.setenv('DAECORE_RERANK_MODE', 'off')
    monkeypatch.setattr(serving_context(), 'embed', lambda query: [(query, [1., 0., 0.])])
    monkeypatch.setattr('daecore.observability.query_log.append_recall', lambda **_kwargs: None)
    functions = {entry.name: entry.fn for entry in server.mcp._tool_manager.list_tools()}
    yield functions, base, serving_context().memory_store(prepare=False)


def _remember(store, base, content, *citations):
    record = store.remember(content, citations=citations, corpus_resolver=_resolve).record
    with closing(connections.open_db(base)) as conn:
        index_projection.project_record(conn, store.get(record.id), [1., 0., 0.])
        conn.commit()
    return record.id


def _in_workspace():
    """A request made from inside the test workspace."""
    import os
    from pathlib import Path

    from daecore.server.attribution import CWD_META_KEY
    from tests._helpers.mcp_context import request_context

    ctx, _ = request_context('codex', meta={CWD_META_KEY: str(Path(os.environ['DAECORE_HOME']) / 'workspace')})
    return ctx


def _recall(recall, query='installer') -> dict:
    result = recall(query, workspaces='all')
    assert TypeAdapter(get_type_hints(recall)['return']).validate_python(
        internal_packet(result), strict=True) == internal_packet(result)
    return shown_packet(result)


def _order(packet):
    return [(item['id'], item['rank']) for item in packet['items']]


def _links_of(packet: dict, memory: str) -> dict | None:
    [item] = [item for item in packet['items'] if item['id'] == shown(memory)]
    return item.get('links')


def _without_links(result) -> tuple[dict, list[str]]:
    """A recall result with the links additions and the timing taken out: its
    packet, and the text of every other block."""
    packet = dict(shown_packet(result))
    packet.pop('duration_ms')
    for item in packet['items']:
        for key in ('support', 'links', 'file_links'):
            item.pop(key, None)
    return packet, [block.text for block in result.content[1:]]


def test_changed_and_gone_support_is_flagged_while_ranking_stays_as_it_was(served):
    tools, base, store = served
    recall = tools['recall']
    quoted = _remember(store, base, 'The installer runs twice.',
                       CitationInput(GUIDE_ID, target_quote='Run the installer twice.'))
    logs = _remember(store, base, 'The installer guide is short.', CitationInput(GUIDE_ID, target_quote='Keep the logs'))
    plain = _remember(store, base, 'The installer has no flags of its own.')
    before = _recall(recall)
    # Responses name each memory by its short form.
    quoted, logs, plain = shown(quoted), shown(logs), shown(plain)
    assert {item['id'] for item in before['items']} == {quoted, logs, plain}
    assert not any('support' in item for item in before['items'])
    assert 'links_hint' not in before
    # The text beside one quote changes in another section: only that citation's support changed.
    longer = GUIDE.replace('Keep the logs.', 'Keep the logs for a week.')
    _write(base, longer)
    changed = _recall(recall)
    assert {item['id']: item.get('support', {}).get('status') for item in changed['items']} == {
        quoted: None, logs: 'changed', plain: None,
    }
    # The other quoted words go: that citation's support is gone.
    _write(base, longer.replace('Run the installer twice.', ''))
    gone = _recall(recall)
    assert {item['id']: item.get('support', {}).get('status') for item in gone['items']} == {
        quoted: 'gone', logs: 'changed', plain: None,
    }
    assert 'links_hint' not in gone
    # The flags are additions only: the same items in the same places.
    assert _order(changed) == _order(before) == _order(gone)


def test_an_edited_sentence_is_changed_and_shows_its_words_then_and_now(served):
    from daecore.memory.review_queues import citation_queue

    tools, base, store = served
    memory = _remember(store, base, 'The installer runs twice.',
                       CitationInput(GUIDE_ID, target_quote='Run the installer twice.'))
    _write(base, GUIDE.replace('Run the installer twice.', 'Run the installer once.'))
    expected = ('changed', 'Run the installer twice.', 'Run the installer once.')
    support = _recall(tools['recall'])['items'][0]['support']
    assert (support['status'], support['was'], support['now']) == expected
    (cited,) = rendered(tools['inspect'](id=memory))['citations']
    assert (cited['status'], cited['was'], cited['now']) == expected
    # The review queue opens the index itself and agrees.
    queue = citation_queue(store, base, config=serving_context().config())
    (row,) = queue.rows
    assert (row['repair']['status'], row['repair']['was'], row['repair']['now']) == expected
    assert (queue.counts['changed'], queue.counts['gone']) == (1, 0)


def test_links_add_only_the_flags(served, monkeypatch):
    tools, base, store = served
    recall = tools['recall']
    _remember(store, base, 'The installer runs twice.', CitationInput(GUIDE_ID, target_quote='Run the installer twice.'))
    _remember(store, base, 'The installer guide is short.', CitationInput(GUIDE_ID, target_quote='Keep the logs'))
    _remember(store, base, 'The installer has no flags of its own.')
    _write(base, GUIDE.replace('Run the installer twice.', ''))
    linked = recall('installer', workspaces='all')
    assert any('support' in item for item in json.loads(linked.content[0].text)['items'])
    monkeypatch.setattr('daecore.server.reads.links.recall_support', lambda *_args, **_kwargs: ({}, {}))
    plain = recall('installer', workspaces='all')
    assert not any({'support', 'links', 'file_links'} & item.keys()
                   for item in json.loads(plain.content[0].text)['items'])
    assert _without_links(linked) == _without_links(plain)


def test_an_unreadable_support_is_said_and_changes_nothing_else(served, monkeypatch):
    tools, base, store = served
    recall = tools['recall']
    _remember(store, base, 'The installer runs twice.', CitationInput(GUIDE_ID, target_quote='Run the installer twice.'))
    monkeypatch.setattr('daecore.server.reads.links.recall_support', lambda *_args, **_kwargs: ({}, {}))
    plain = recall('installer', workspaces='all')

    def unreadable(*_args, **_kwargs):
        raise RuntimeError('the index went away')

    monkeypatch.setattr('daecore.server.reads.links.recall_support', unreadable)
    result = recall('installer', workspaces='all')
    packet, blocks = _without_links(result)
    assert [notice['code'] for notice in packet.pop('notices')] == ['link_support_unavailable']
    expected, expected_blocks = _without_links(plain)
    assert expected.pop('notices') == [] and packet['outcome'] == 'served'
    assert (packet, blocks) == (expected, expected_blocks)


def test_every_returned_memory_flagged_still_fits_the_response(served):
    tools, base, store = served
    recall = tools['recall']
    for number in range(20):
        _remember(store, base, f'Installer note {number} relies on the guide.',
                  CitationInput(GUIDE_ID, target_quote='Run the installer twice.'))
    _write(base, GUIDE.replace('Run the installer twice.', ''))
    packet = _recall(recall)
    assert packet['ok'] and packet['items']
    assert all(item['support']['status'] == 'gone' for item in packet['items'])
    assert all(item['support']['tool'] == 'update_citations' and 'owner' not in item['support']
               and item['support']['memory_id'] == item['id'] for item in packet['items'])


def test_failed_later_support_lookup_keeps_independently_known_warning(served, monkeypatch):
    from daecore.memory.correction import supersede_record

    tools, base, store = served
    evidence = store.remember('The installer evidence was superseded.').record
    memory = _remember(store, base, 'The installer depends on that evidence.', CitationInput(evidence.id))
    supersede_record(store, evidence.id, CorrectionRequest(
        reason='The requirement changed.', expected_revisions=reviewed_revisions(store, evidence.id),
    ))

    def unavailable(*_args, **_kwargs):
        raise RuntimeError('The later source-support lookup failed.')

    monkeypatch.setattr('daecore.server.reads.links.recall_support', unavailable)
    packet = _recall(tools['recall'])
    item = next(item for item in packet['items'] if item['id'] == shown(memory))
    assert item['support']['status'] == 'gone'
    notice = next(notice for notice in packet['notices'] if notice['code'] == 'link_support_unavailable')
    assert 'Independently known support warnings remain visible' in notice['message']


def test_body_support_can_be_removed_with_the_returned_token_and_no_replacement(served):
    tools, base, store = served
    memory = _remember(store, base, 'The installer guide supports this.',
                       CitationInput(GUIDE_ID, target_quote='Keep the logs.'))
    _write(base, GUIDE.replace('Keep the logs.', 'Keep them for one week.'))
    repair = _recall(tools['recall'])['items'][0]['support']
    result = shown_packet(tools[repair['tool']](id=repair['memory_id'], model='test-model',
        memory_revision=repair['memory_revision'],
        remove=[repair['edge_id']]))
    assert result['ok'], result
    assert store.get(memory).citations == []


def test_recall_names_incoming_id_mentions_without_marking_them_as_support(served):
    tools, base, store = served
    target = _remember(store, base, 'The installer constraint is recorded here.')
    source = _remember(store, base, f'The installer refers to {target[:12]}.')
    packet = _recall(tools['recall'])
    assert _links_of(packet, target) == {'mentions': 'in'}
    assert _links_of(packet, source) == {'mentions': 'out'}
    assert not any('support' in item for item in packet['items'])


@pytest.mark.parametrize('open_read', [False, True])
def test_a_save_summarizes_its_committed_mentions_before_projection(served, open_read):
    from contextlib import nullcontext

    tools, _base, store = served
    target = store.remember('The installer target.').record
    earlier = closing(store.database._connection().execute('SELECT id FROM records')) if open_read else nullcontext()
    with earlier:
        result = shown_packet(tools['remember'](content=f'Installer context refers to {target.id}.', model='test-model'))
    assert result['ok'], result
    assert result['outgoing']['items'] == [
        {'kind': 'mentions', 'target_id': shown(target.id), 'owner': 'body', 'form': 'mention'},
    ]
    assert 'more' not in result['outgoing']


def test_correction_referrers_are_bounded_recomputed_on_replay_and_pageable(served):
    from daecore.memory.correction import supersede_record

    tools, base, store = served
    target = _remember(store, base, 'The original installer claim.')
    sources = [_remember(store, base, f'Installer context {number} mentions {target} and again {target}.')
               for number in range(7)]
    arguments = {'operation': 'retire', 'targets': reviewed_targets(store, [target]), 'model': 'test-model',
                 'correction_reason': 'The original claim is obsolete.'}
    result = shown_packet(tools['correct_memory'](**arguments))
    assert result['ok'], result
    summary = result['referrers']
    assert len(summary['items']) == 5 and summary['more'] is True
    assert len({row['memory_id'] for row in summary['items']}) == 5
    assert {row['memory_id'] for row in summary['items']} <= {shown(source) for source in sources}
    inspected = shown_packet(tools['inspect'](id=target, links=True, workspaces='all'))
    assert inspected['ok'], inspected
    incoming = {row['item'] for row in inspected['inspection']['links']['items']
                if row['kind'] == 'mentions' and row['direction'] == 'in'}
    assert incoming == {shown(source) for source in sources}
    for source in sources:
        supersede_record(store, source, CorrectionRequest(
            reason='Old reference retired.', expected_revisions=reviewed_revisions(store, source),
        ))
    new = _remember(store, base, f'New installer context still names {target}.')
    replay = shown_packet(tools['correct_memory'](**arguments))
    assert replay['ok'] and replay['retry']['replayed'], replay
    assert [row['memory_id'] for row in replay['referrers']['items']] == [shown(new)]
    assert 'more' not in replay['referrers']


def test_a_referrer_names_the_text_its_link_is_written_in(served):
    from daecore.memory.annotation_writes import annotate_record

    tools, base, store = served
    target = _remember(store, base, 'The installer constraint.')
    body = _remember(store, base, f'Installer context names {target} in its body.')
    noted = _remember(store, base, 'Installer context with a note.')
    note = annotate_record(store, noted, content=f'The constraint {target} may be stale.',
                           expected_revisions=reviewed_revisions(store, noted))
    with closing(connections.open_db(base)) as conn:
        index_projection.project_record(conn, store.get(noted), [1., 0., 0.])
        conn.commit()
    result = shown_packet(tools['correct_memory'](
        operation='retire', correction_reason='The constraint no longer applies.', model='test-model',
        **correction_arguments(target),
    ))
    assert result['ok'], result
    # The same words as inspect and a link condition: the body, or a note with its id.
    assert {(row['memory_id'], row['owner'], row.get('note_id')) for row in result['referrers']['items']} == {
        (shown(body), 'body', None), (shown(noted), 'note', note['note_id'])}


def test_correction_reports_unpublished_memory_as_pending_referrers(served):
    tools, _base, store = served
    target = store.remember('The old installer constraint.').record
    source = store.remember(f'The new installer note refers to {target.id}.').record
    assert any(item.record_id == source.id and item.op == 'upsert'
               for item in store.database.pending_projection())
    result = shown_packet(tools['correct_memory'](
        operation='retire', correction_reason='The constraint no longer applies.', model='test-model',
        **correction_arguments(target.id),
    ))
    assert result['ok'], result
    assert result['referrers']['items'] == []
    assert result['referrers']['pending'] is True


def test_an_unavailable_post_write_index_preserves_success_and_replay(served, monkeypatch):
    from daecore.memory.records.contracts import memory_id

    tools, _base, store = served
    monkeypatch.setattr(serving_context(), 'searcher', lambda **_kwargs: None)
    content = 'Installer guidance points to doc_abcdef12 despite a failed advisory link read.'
    for replayed in (False, True):
        result = shown_packet(tools['remember'](content=content, model='test-model'))
        assert result['ok'] and result['retry']['replayed'] is replayed, result
        assert 'outgoing' not in result
        assert 'link_upkeep_unavailable' in {notice['code'] for notice in result['notices']}
        assert store.get(memory_id(content)).content == content


def test_a_save_without_links_needs_no_link_reader_access(served, monkeypatch):
    tools, _base, _store = served

    def unreadable(*_args, **_kwargs):
        raise PermissionError('workspace registry cannot be read')

    monkeypatch.setattr('daecore.server.reads.links.reader_access', unreadable)
    for replayed in (False, True):
        packet = shown_packet(tools['remember'](content='A standalone observation.', model='test-model'))
        assert packet['ok'] and packet['retry']['replayed'] is replayed
        assert 'outgoing' not in packet
        assert 'link_upkeep_unavailable' not in {notice['code'] for notice in packet.get('notices', ())}


def test_recall_reads_cached_document_support_in_one_batch(served, monkeypatch):
    from daecore.server.reads import links

    tools, base, store = served
    recall = tools['recall']
    quotes = [f'[source {number}]' for number in range(32)]
    memory = _remember(store, base, 'Installer ' + ' '.join(quotes), *(
        CitationInput(GUIDE_ID, source_quote=quote, target_quote='Run the installer twice.') for quote in quotes
    ))
    _write(base, GUIDE.replace('Run the installer twice.', ''))
    statements = []
    link_snapshot = links.link_snapshot

    @contextmanager
    def traced(*args, **kwargs):
        with link_snapshot(*args, **kwargs) as pair:
            pair[0].set_trace_callback(statements.append)
            try:
                yield pair
            finally:
                pair[0].set_trace_callback(None)

    monkeypatch.setattr(links, 'link_snapshot', traced)
    packet = _recall(recall)
    assert [(item['id'], item['support']['status']) for item in packet['items']] == [(shown(memory), 'gone')]
    repair = packet['items'][0]['support']
    record = store.get(memory)
    assert repair['edge_id'] == shown(record.citations[0]['edge_id'])
    assert repair['memory_revision'] == store.observe(memory).memory_revision
    assert repair['more'] is True
    reads = [sql for sql in statements if 'FROM citation_statuses' in sql]
    assert len(reads) == 1, f'{len(reads)} status queries for one recalled memory with 32 citations'


def test_corpus_only_recall_confirms_links_without_a_canonical_snapshot(served, monkeypatch):
    from daecore.memory.canonical.database import CanonicalDatabase
    from tests._helpers.chunks import make_chunk, project_chunks

    tools, base, _store = served
    recall = tools['recall']
    text = GUIDE + '\nSee [the notes](notes.md).\n'
    _write(base, text)
    with closing(connections.open_db(base)) as conn:
        notes = '# Notes\n\nEvidence available from this file.\n'
        write_document(conn, IndexedDocument(
            workspace_id=WS, source_path='docs/notes.md', corpus_state='live',
            input_sha256=hashlib.sha256(notes.encode()).hexdigest(), outline=outline_document(notes, markdown=True),
        ))
        [chunk] = project_chunks([make_chunk(text, source_path='docs/guide.md', workspace_id=WS)])
        chunk_projection.insert_chunk(conn, chunk=chunk, embedding=[1., 0., 0.], now_epoch=0)
        conn.commit()
    snapshots = []
    read = CanonicalDatabase.query_snapshot

    @contextmanager
    def traced(database, **kwargs):
        snapshots.append(True)
        with read(database, **kwargs) as reader:
            yield reader

    monkeypatch.setattr(CanonicalDatabase, 'query_snapshot', traced)
    packet = _recall(recall)
    assert packet['outcome'] == 'served' and len(packet['items']) == 1
    assert packet['items'][0]['id'].startswith('corp_')
    # The written link is the file's, so the passage does not claim it.
    assert packet['items'][0]['file_links'] == {'points_to': 'out'} and 'links' not in packet['items'][0]
    assert not snapshots, f'{len(snapshots)} canonical snapshots for a corpus-only result'


def test_recall_confirms_written_links_with_one_bounded_batch(served, monkeypatch):
    import re

    from daecore.server.reads import links

    tools, base, store = served
    recall = tools['recall']
    for number in range(2):
        _remember(store, base, f'Installer {number}: ' + ' '.join(f'[{n}](docs/guide.md)' for n in range(64)))
    statements = []
    snapshot = links.link_snapshot

    @contextmanager
    def traced(*args, **kwargs):
        with snapshot(*args, **kwargs) as pair:
            pair[0].set_trace_callback(statements.append)
            try:
                yield pair
            finally:
                pair[0].set_trace_callback(None)

    monkeypatch.setattr(links, 'link_snapshot', traced)
    packet = _recall(recall)
    assert len(packet['items']) == 2
    assert [item['links'] for item in packet['items']] == [{'points_to': 'out'}] * 2
    # Confirmation reads a bounded prefix per memory, in one batch. The
    # first link already resolves, so loading all 64 would waste work.
    reads = [sql for sql in statements if 'FROM memory_links' in sql]
    assert len(reads) == 1, reads
    limits = [int(value) for value in re.findall(r'\bLIMIT (\d+)\b', reads[0])]
    assert limits and all(0 < limit < 64 for limit in limits), reads


def test_recall_does_not_hint_at_links_in_an_older_annotation_revision(served):
    from daecore.memory.annotation_writes import annotate_record, edit_annotation

    tools, base, store = served
    recall = tools['recall']
    memory = _remember(store, base, 'An installer observation.')
    annotate_record(store, memory, content='Read [the guide](docs/guide.md).',
        expected_revisions=reviewed_revisions(store, memory),
    )
    with closing(connections.open_db(base)) as conn:
        index_projection.project_links(conn, store.get(memory))
        conn.commit()
    assert _links_of(_recall(recall), memory) == {'points_to': 'out'}
    [note] = store.get(memory).metadata['annotations']
    edit_annotation(store, memory, note_id=note['note_id'],
                    content='The installer observation is still useful.',
        expected_revisions=reviewed_revisions(store, memory),
    )
    assert _links_of(_recall(recall), memory) is None


def test_a_probably_moved_citation_stays_flagged_until_it_is_cited_again(served):
    from daecore.storage.index.document_writers import delete_document

    tools, base, store = served
    recall = tools['recall']
    memory = _remember(store, base, 'The installer runs twice.',
                       CitationInput(GUIDE_ID, target_quote='Run the installer twice.'))
    moved_id = document_id(WS, 'docs/archive/guide.md')
    with closing(connections.open_db(base)) as conn:
        delete_document(conn, WS, 'docs/guide.md')
        write_document(conn, IndexedDocument(
            workspace_id=WS, source_path='docs/archive/guide.md', corpus_state='live',
            input_sha256=hashlib.sha256(GUIDE.encode()).hexdigest(), outline=outline_document(GUIDE, markdown=True),
        ))
        conn.commit()
    for _ in range(2):
        (item,) = _recall(recall)['items']
        assert item['support']['status'] == 'moved'
    record = store.get(memory)
    store.update_citations(
        memory, remove=(record.citations[0]['edge_id'],),
        add=(CitationInput(moved_id, target_quote='Run the installer twice.'),),
        corpus_resolver=lambda reference: document_target(
            reference, GUIDE, scope=WS, path='docs/archive/guide.md',
        ) if reference == moved_id else None,
        memory_revision=store.observe(memory).memory_revision,
    )
    with closing(connections.open_db(base)) as conn:
        index_projection.project_links(conn, store.get(memory))
        conn.commit()
    (item,) = _recall(recall)['items']
    assert 'support' not in item


def _move_guide(base):
    """The guide leaves its path and the same text appears under ``docs/archive``."""
    from daecore.storage.index.document_writers import delete_document

    with closing(connections.open_db(base)) as conn:
        delete_document(conn, WS, 'docs/guide.md')
        write_document(conn, IndexedDocument(
            workspace_id=WS, source_path='docs/archive/guide.md', corpus_state='live',
            input_sha256=hashlib.sha256(GUIDE.encode()).hexdigest(), outline=outline_document(GUIDE, markdown=True),
        ))
        conn.commit()


def test_every_view_states_a_citation_and_its_repair_the_same_way(served):
    tools, base, store = served
    memory = _remember(store, base, 'The installer runs twice.',
                       CitationInput(GUIDE_ID, target_quote='Run the installer twice.'))

    def inspect(**arguments):
        return rendered(tools['inspect'](id=memory, **arguments))

    # A current citation says only which file it cites.
    (entry,) = inspect()['citations']
    assert entry['target_path'] == 'docs/guide.md' and not {'status', 'moved_to'} & entry.keys()

    _move_guide(base)
    facts = {'status': 'moved', 'target_path': 'docs/guide.md', 'moved_to': 'docs/archive/guide.md'}
    view = inspect()
    (entry,) = view['citations']
    assert facts.items() <= entry.items()
    (row,) = [row for row in inspect(links=True, workspaces='all')['items'] if row['kind'] == 'cites']
    (flagged,) = rendered(tools['health'](include=['citations']))['citations']['recheck']
    noted = shown_packet(tools['annotate_memory'](id=memory, memory_revision=view['memory_revision'],
                                                  content='The installer guide moved to the archive.', model=None))
    assert noted['ok'], noted
    # Saving the same text again reports the memory as recall shows it, with its notes.
    saved_again = rendered(tools['remember'](content='The installer runs twice.', model=None, ctx=_in_workspace()))
    assert saved_again['outcome'] == 'reaffirmed' and saved_again['annotations']['total'] == 1
    repairs = {'recall': _recall(tools['recall'])['items'][0]['support'], 'inspect': view['support'],
               'link row': row['repair'], 'health': flagged, 'saved again': saved_again['support']}
    for place, repair in repairs.items():
        assert facts.items() <= repair.items(), place
        assert repair['edge_id'] == entry['edge_id'] and repair['tool'] == 'update_citations', place


def test_a_changed_citation_and_one_of_a_memory_state_only_what_applies(served):
    tools, base, store = served
    cited = _remember(store, base, 'The installer writes a log.')
    memory = _remember(store, base, 'The installer guide is short and logs.',
                       CitationInput(GUIDE_ID, target_quote='Keep the logs'), CitationInput(cited))
    _write(base, GUIDE.replace('Keep the logs.', 'Keep the logs for a week.'))

    view = rendered(tools['inspect'](id=memory))

    document, other = view['citations']
    assert (document['status'], document['target_path']) == ('changed', 'docs/guide.md')
    assert 'moved_to' not in document
    # A citation of a memory names no file, and a current one no status.
    assert not {'status', 'target_path', 'moved_to'} & other.keys()
    assert view['support']['status'] == 'changed' and view['support']['target_path'] == 'docs/guide.md'
    assert 'moved_to' not in view['support']


def test_a_retired_memory_shows_its_citations_as_they_read_now(served):
    """The index keeps no judgment of a retired memory's citations, so its view judges them when read."""
    tools, base, store = served
    memory = _remember(store, base, 'The installer runs twice.',
                       CitationInput(GUIDE_ID, target_quote='Run the installer twice.'))
    result = shown_packet(tools['correct_memory'](
        operation='retire', correction_reason='No longer how the installer works.', model='test-model',
        **correction_arguments(memory),
    ))
    assert result['ok'], result
    with closing(connections.open_db(base)) as conn:
        assert index_projection.remove_record(conn, memory)
        conn.commit()
    _move_guide(base)

    view = rendered(tools['inspect'](id=memory))

    (entry,) = view['citations']
    assert (entry['status'], entry['moved_to']) == ('moved', 'docs/archive/guide.md')
    # The repair flag still reads the index's judgments, which hold none for a retired memory.
    assert 'support' not in view


def test_a_citation_the_index_has_not_judged_yet_is_still_a_link_to_follow(served):
    _tools, _base, store = served
    # Saved, and its links not yet projected: the index holds no judgment of the citation.
    unjudged = store.remember('The installer runs twice.', corpus_resolver=_resolve, citations=(
        CitationInput(GUIDE_ID, target_quote='Run the installer twice.'),)).record

    flags, found = _support([unjudged.id], store)

    assert flags == {} and found == {unjudged.id: {'cites': 'out'}}


def test_long_paths_are_cut_in_repair_blocks_and_whole_on_the_citation(served):
    """A repair block rides on every flagged item, so the paths it carries stay bounded."""
    from daecore.memory.citation_upkeep import REPAIR_PATH_BYTES
    from daecore.storage.index.document_writers import delete_document

    tools, base, store = served
    old, new = (f'docs/{name * 60}.md' for name in ('old', 'new'))
    # Its own text: a second file with the guide's text would leave the move ambiguous.
    text = GUIDE + '\nRead the long guide first.\n'

    def write(conn, path):
        write_document(conn, IndexedDocument(
            workspace_id=WS, source_path=path, corpus_state='live',
            input_sha256=hashlib.sha256(text.encode()).hexdigest(), outline=outline_document(text, markdown=True),
        ))

    with closing(connections.open_db(base)) as conn:
        write(conn, old)
        conn.commit()
    cited = document_id(WS, old)
    memories = []
    for number in range(20):
        record = store.remember(
            f'Installer note {number} relies on the long guide.',
            citations=(CitationInput(cited, target_quote='Run the installer twice.'),),
            corpus_resolver=lambda reference: document_target(reference, text, scope=WS, path=old),
        ).record
        with closing(connections.open_db(base)) as conn:
            index_projection.project_record(conn, store.get(record.id), [1., 0., 0.])
            conn.commit()
        memories.append(record.id)
    with closing(connections.open_db(base)) as conn:
        delete_document(conn, WS, old)
        write(conn, new)
        conn.commit()

    packet = _recall(tools['recall'])

    assert packet['ok'] and packet['items']
    for item in packet['items']:
        repair = item['support']
        assert repair['status'] == 'moved' and repair['target_path_truncated'] and repair['moved_to_truncated']
        assert old.startswith(repair['target_path'][:-1]) and new.startswith(repair['moved_to'][:-1])
        assert all(len(repair[field].encode()) <= REPAIR_PATH_BYTES for field in ('target_path', 'moved_to'))
    (entry,) = rendered(tools['inspect'](id=memories[0]))['citations']
    assert (entry['target_path'], entry['moved_to']) == (old, new)


def test_a_citation_whose_judgment_fails_fails_the_link_hint_too(served, monkeypatch):
    """A citation that cannot be read must not be skipped in favour of a later one a walk would stop before."""
    from daecore.storage.index.citation_reading import IndexCitationView

    _tools, base, store = served
    memory = _remember(store, base, 'The installer guide runs twice and is short.',
                       CitationInput(GUIDE_ID, target_quote='Run the installer twice.'),
                       CitationInput(GUIDE_ID, target_quote='Keep the logs.'))
    broken = store.get(memory).citations[0]['edge_id']
    read_cached = IndexCitationView.cached

    def cached(self, binding, *, quote, edge_id, target_id=None):
        if edge_id == broken:
            raise TypeError('the cached judgment is unreadable')
        return read_cached(self, binding, quote=quote, edge_id=edge_id, target_id=target_id)

    monkeypatch.setattr(IndexCitationView, 'cached', cached)

    with pytest.raises(TypeError, match='unreadable'):
        _support([memory], store)


def test_each_item_names_its_own_followable_connections(served):
    """A citation between returned memories reads as out on the citer and in on
    the cited; a memory with nothing to follow carries no connection field."""
    tools, base, store = served
    recall = tools['recall']
    cited = _remember(store, base, 'The installer writes its log beside the binary.')
    citer = _remember(store, base, 'The installer log proves the second run.', CitationInput(cited))
    both = _remember(store, base, 'The installer guide says to run twice.',
                     CitationInput(GUIDE_ID, target_quote='Run the installer twice.'), CitationInput(citer))
    packet = _recall(recall)
    connections = {item['id']: item.get('links') for item in packet['items']}
    assert connections == {
        shown(cited): {'cites': 'in'}, shown(citer): {'cites': 'both'}, shown(both): {'cites': 'out'},
    }
    plain = _remember(store, base, 'An installer fact with no links.')
    flags, found = _support([plain], store)
    assert (flags, found) == ({}, {})


def test_a_memory_the_reader_may_not_see_reads_unavailable_and_shows_no_links(served):
    """A memory outside the reader's consent is flagged unavailable, and no link it wrote shows, even one
    the index still holds from before its consent was withheld."""
    from daecore.memory.records.coordinates import Origin
    from tests._helpers.memory_state import set_exact_record_state
    from tests._helpers.records import make_record

    _tools, base, store = served
    cited = _remember(store, base, 'The installer writes its log beside the binary.')
    source = 'src_' + '0' * 32
    hidden = make_record(f'An imported installer note; see {cited}.', origin=Origin.IMPORTED,
                         origin_subtype='codex', metadata={'_daecore_source_id': source})
    set_exact_record_state(store, [hidden])
    # Indexed while its source was still consented, so the index holds its written link.
    with closing(connections.open_db(base)) as conn:
        index_projection.project_record(conn, store.get(hidden.id), [1., 0., 0.],
                                        consent={'imported:codex': {'enabled': True, 'source_id': source}})
        conn.commit()
    visible = _remember(store, base, f'An owned installer note; see {cited}.')
    flags, found = _support([hidden.id, visible], store)
    assert visible in found, 'a memory the reader may see shows the same written link'
    assert flags == {hidden.id: {'status': 'unavailable'}}
    assert hidden.id not in found


def _support(references, store):
    from daecore.server.reads.links import reader_access, recall_support

    access, _notices = reader_access('all', cwd=None)
    return recall_support(references, searcher=serving_context().searcher(allow_build=False),
                          get_store=lambda: store, access=access)


def test_connection_reads_stay_batched_as_more_items_are_returned(served, monkeypatch):
    """Connections are read in a fixed number of statements, not one walk per item."""
    from daecore.server.reads import links

    _tools, base, store = served
    statements = []
    snapshot = links.link_snapshot

    @contextmanager
    def traced(*args, **kwargs):
        with snapshot(*args, **kwargs) as pair:
            pair[0].set_trace_callback(statements.append)
            try:
                yield pair
            finally:
                pair[0].set_trace_callback(None)

    monkeypatch.setattr(links, 'link_snapshot', traced)
    memories = [_remember(store, base, f'Installer note {number} cites the guide.',
                          CitationInput(GUIDE_ID, target_quote='Run the installer twice.')) for number in range(8)]
    counts = []
    for returned in (memories[:2], memories):
        statements.clear()
        _flags, found = _support(returned, store)
        assert found == {memory: {'cites': 'out'} for memory in returned}
        counts.append(len(statements))
    assert counts[0] == counts[1], counts


@pytest.mark.parametrize('file_count', [2, 20])
def test_corpus_link_hints_batch_reads_and_cache_repeated_destinations(served, monkeypatch, file_count):
    from daecore.server.reads import links
    from tests._helpers.chunks import make_chunk, project_chunks

    _tools, base, store = served
    references, expected = [], {}
    with closing(connections.open_db(base)) as conn:
        for number in range(file_count):
            path = f'docs/file-{number}.md'
            body = ('See [guide](guide.md).', 'See [missing](missing.md).',
                    'See [web](https://example.com).', 'No written link.')[number % 4]
            text = f'# File {number}\n\n{body}\n'
            write_document(conn, IndexedDocument(
                workspace_id=WS, source_path=path, corpus_state='live',
                input_sha256=hashlib.sha256(text.encode()).hexdigest(), outline=outline_document(text, markdown=True),
            ))
            chunk, = project_chunks([make_chunk(text, source_path=path)])
            rowid = chunk_projection.insert_chunk(conn, chunk=chunk, embedding=[.25] * 3, now_epoch=0)
            reference = conn.execute('SELECT id FROM chunks WHERE rowid=?', (rowid,)).fetchone()[0]
            references.append(reference)
            if number % 4 == 0:
                expected[reference] = {'points_to': 'out'}
        conn.commit()
    statements = []
    snapshot = links.link_snapshot

    @contextmanager
    def traced(*args, **kwargs):
        with snapshot(*args, **kwargs) as pair:
            pair[0].set_trace_callback(statements.append)
            try:
                yield pair
            finally:
                pair[0].set_trace_callback(None)

    monkeypatch.setattr(links, 'link_snapshot', traced)
    assert _support(references, store) == ({}, expected)
    reads = [sql for sql in statements if 'FROM document_links' in sql
             or 'SELECT id, workspace_id, source_path' in sql]
    # Two batch reads plus at most four target lookups, regardless of the
    # number of files repeating these destinations (two or twenty here).
    assert len(reads) <= 6, reads


def test_a_memory_saved_without_a_workspace_names_the_one_that_saved_it_again(served):
    tools, base, store = served
    memory = _remember(store, base, 'The installer runs twice.')
    again = rendered(tools['remember'](content='The installer runs twice.', model=None, ctx=_in_workspace()))
    assert again['outcome'] == 'reaffirmed'

    (item,) = [item for item in _recall(tools['recall'])['items'] if item['id'] == shown(memory)]

    assert (item['workspace_id'], item['origin_workspace_ids']) == (None, ['ws-test'])


def test_a_saves_related_memories_show_their_citation_status_from_one_read(served, monkeypatch):
    """A memory listed to compare with a new one says how its citations read, so a stale one is not taken as
    settled; the statuses of every listed memory come from one support read."""
    from daecore.server.reads import links

    tools, base, store = served
    cited = _remember(store, base, 'The installer runs twice.',
                      CitationInput(GUIDE_ID, target_quote='Run the installer twice.'))
    plain = _remember(store, base, 'The installer keeps its logs.')
    _write(base, GUIDE.replace('Run the installer twice.', ''))
    monkeypatch.setattr(serving_context(), 'similarity_warmup_pending', lambda: False)
    monkeypatch.setattr(serving_context(), 'probe_similar_memory',
                        lambda _content, *, limit, on_ready: [(cited, 0.9), (plain, 0.8)])
    reads = []
    read_support = links.read_support

    def counted(references, *args, **kwargs):
        reads.append(list(references))
        return read_support(references, *args, **kwargs)

    monkeypatch.setattr(links, 'read_support', counted)
    saved = shown_packet(tools['remember'](content='The installer must run twice.', model='test-model',
                                           ctx=_in_workspace()))

    assert {item['id']: item.get('citation_status') for item in saved['neighbors']} == {
        shown(cited): 'gone', shown(plain): None}
    assert reads == [[cited, plain]]
    assert 'notices' not in saved
