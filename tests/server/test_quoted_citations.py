"""A document citation names the words it rests on: every write refuses one without them, and one a memory
already holds is repaired by naming them."""
from contextlib import closing

import pytest

from daecore.documents.identity import heading_id
from daecore.memory import index_projection
from daecore.memory.records.citations import CitationInput
from daecore.storage.index import connections
from daecore.storage.index.document_writers import delete_document
from daecore.time_utils import utc_now
from tests._helpers.document_targets import document_target
from tests._helpers.evidence_ids import corp_ref, shown, stored
from tests._helpers.memory_revisions import correction_arguments, tool_revision_arguments
from tests._helpers.replies import shown_packet
from tests._helpers.unquoted_citations import citation_target, store_unquoted_citations
from tests.server.test_recall_support import (
    GUIDE,
    GUIDE_ID,
    WS,
    _recall,
    _remember,
    _resolve,
    _write,
)
from tests.server.test_recall_support import served as served

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
MODEL = 'test-model'
QUOTE = 'Run the installer twice.'


def _saved(store):
    """Every stored memory and the length of the history, which a refused write leaves as they were."""
    return [record.to_dict() for record in store.list_records()], len(store.list_events())


def _project(store, base, memory):
    with closing(connections.open_db(base)) as conn:
        index_projection.project_record(conn, store.get(memory), [1., 0., 0.])
        conn.commit()


def _edit(tools, store, memory, **change):
    """Edit the memory's one citation; the reply, and the citation as it is afterwards."""
    (entry,) = store.get(memory).citations
    reply = shown_packet(tools['update_citations'](
        id=memory, model=MODEL, edit=[{'edge_id': entry['edge_id'], **change}], **tool_revision_arguments(memory)))
    (entry,) = store.get(memory).citations
    return reply, entry


def _kept(entry):
    return entry['target_id'], entry.get('source_quote'), entry.get('target_quote')


def _flag(tools, memory):
    (item,) = [item for item in _recall(tools['recall'])['items'] if item['id'] == shown(memory)]
    return item.get('support', {}).get('status')


@pytest.mark.parametrize(('write', 'field'), [
    ('correct_memory', 'citations[0].target_quote'),
    ('add', 'add[0].target_quote'),
    ('edit', 'edit[0].target_quote'),
])
def test_a_change_with_a_document_citation_that_quotes_nothing_is_refused_whole(served, write, field):
    tools, base, store = served
    memory = _remember(store, base, 'The installer runs twice.', CitationInput(GUIDE_ID, target_quote=QUOTE))
    (made,) = store.get(memory).citations
    content = 'The installer must run twice.'

    def call(**quote):
        cited = {'target_id': shown(GUIDE_ID), **quote}
        if write == 'correct_memory':
            return tools['correct_memory'](
                operation='replace', correction_reason='Stated exactly.', model=MODEL, new_content=content,
                citations=[cited], **correction_arguments(memory, content))
        change = {'add': [cited]} if write == 'add' else {'edit': [{'edge_id': made['edge_id'], **cited}]}
        return tools['update_citations'](id=memory, model=MODEL, **change, **tool_revision_arguments(memory))

    before = _saved(store)
    # An edit that leaves the quote out keeps it, so only dropping it asks for one.
    refused = shown_packet(call(**({'target_quote': None} if write == 'edit' else {})))
    assert (refused['ok'], refused['code'], refused['field']) == (False, 'quote_required', field), refused
    assert _saved(store) == before
    assert shown_packet(call(target_quote='Keep the logs.'))['ok'] is True


def test_a_save_goes_through_without_a_document_citation_that_quotes_nothing(served):
    tools, _base, store = served
    saved = shown_packet(tools['remember'](
        content='The installer must run twice.', model=MODEL, citations=[{'target_id': shown(GUIDE_ID)}]))
    (left_out,) = saved['citations_refused']
    assert (saved['outcome'], left_out['code']) == ('created', 'quote_required') and 'target_quote' in left_out['message']
    assert store.get(stored(store, saved['id'])).citations == []


def test_a_citation_saved_without_a_quote_only_points_at_its_file(served):
    """An older save can hold a citation of the whole file. An edit in that file leaves it unflagged, and only the
    file's removal flags it. Renewing it asks for the words the claim rests on, which later edits are judged by."""
    tools, base, store = served
    memory = _remember(store, base, 'The installer runs twice.')
    store_unquoted_citations(store, memory, [citation_target(GUIDE_ID, store=store, corpus_resolver=_resolve)],
                             now=utc_now())
    _project(store, base, memory)
    week = GUIDE.replace('Keep the logs.', 'Keep the logs for a week.')
    _write(base, week)
    assert _flag(tools, memory) is None
    (edge,) = [entry['edge_id'] for entry in store.get(memory).citations]

    before = _saved(store)
    refused = shown_packet(tools['update_citations'](id=memory, model=MODEL, renew=[edge],
                                                     **tool_revision_arguments(memory)))
    assert (refused['ok'], refused['code'], refused['field']) == (False, 'quote_required', 'renew[0].target_quote')
    assert _saved(store) == before

    edited = shown_packet(tools['update_citations'](
        id=memory, model=MODEL, edit=[{'edge_id': edge, 'target_id': shown(GUIDE_ID), 'target_quote': QUOTE}],
        **tool_revision_arguments(memory)))
    assert edited['ok'] is True, edited
    _project(store, base, memory)
    assert _flag(tools, memory) is None
    _write(base, week.replace('for a week', 'for two weeks'))
    assert _flag(tools, memory) is None
    _write(base, week.replace(QUOTE, 'Run it once.'))
    assert _flag(tools, memory) == 'changed'


def test_a_citation_without_a_quote_is_gone_with_its_file(served):
    tools, base, store = served
    memory = _remember(store, base, 'The installer runs twice.')
    store_unquoted_citations(store, memory, [citation_target(GUIDE_ID, store=store, corpus_resolver=_resolve)],
                             now=utc_now())
    _project(store, base, memory)
    assert _flag(tools, memory) is None
    with closing(connections.open_db(base)) as conn:
        delete_document(conn, WS, 'docs/guide.md')
        conn.commit()
    assert _flag(tools, memory) == 'gone'


def test_renewing_a_passage_citation_without_a_quote_asks_for_one_after_reindexing(served):
    """Reindexing gives a passage a new id. A renewal of a citation that quotes nothing from the old one finds
    its file instead, and is refused for the missing quote, with the edit that repairs it."""
    tools, base, store = served
    memory = _remember(store, base, 'The installer runs twice.')
    replaced = corp_ref('passage before reindexing')
    store_unquoted_citations(store, memory, [citation_target(
        replaced, store=store,
        corpus_resolver=lambda ref: document_target(ref, GUIDE, scope=WS, path='docs/guide.md', words=QUOTE),
    )], now=utc_now())
    (edge,) = [entry['edge_id'] for entry in store.get(memory).citations]

    before = _saved(store)
    refused = shown_packet(tools['update_citations'](id=memory, model=MODEL, renew=[edge],
                                                     **tool_revision_arguments(memory)))
    assert (refused['ok'], refused['code'], refused['field']) == (False, 'quote_required', 'renew[0].target_quote')
    assert _saved(store) == before


def test_an_edit_keeps_what_it_leaves_out(served):
    tools, base, store = served
    other = _remember(store, base, 'The installer guide was read twice.')
    memory = _remember(store, base, 'The installer runs twice, as the guide says.',
                       CitationInput(GUIDE_ID, source_quote='runs twice', target_quote=QUOTE))

    def edit(**change):
        return _edit(tools, store, memory, **change)

    # New words of the source alone, then of the memory alone; null drops a quote.
    assert _kept(edit(target_quote='Keep the logs.')[1]) == (GUIDE_ID, 'runs twice', 'Keep the logs.')
    assert _kept(edit(source_quote='as the guide says')[1]) == (GUIDE_ID, 'as the guide says', 'Keep the logs.')
    assert _kept(edit(source_quote=None)[1]) == (GUIDE_ID, None, 'Keep the logs.')
    # A document needs its quote, and an edit that changes nothing says how to bind the citation again.
    for change, code, field, step in [({'target_quote': None}, 'quote_required', 'edit[0].target_quote', 'target_quote'),
                                      ({}, 'invalid_request', 'edit[0]', 'renew')]:
        refused, entry = edit(**change)
        assert (refused['code'], refused['field']) == (code, field) and step in refused['error'], refused
        assert _kept(entry) == (GUIDE_ID, None, 'Keep the logs.')
    # The old source's words never follow to another memory, which is cited whole.
    assert _kept(edit(target_id=shown(other))[1]) == (other, None, None)


def test_an_edit_of_other_words_leaves_a_quote_where_it_was_bound(served):
    """One sentence stands in two sections, so only the saved place tells which of them the citation means."""
    tools, base, store = served
    _write(base, f'# Guide\n\n## Install\n\n{QUOTE}\n\n## Repair\n\n{QUOTE}\n\nCheck the log.\n')
    memory = _remember(store, base, 'The installer runs twice.')
    repair = heading_id(WS, 'docs/guide.md', ('Guide', 'Repair'), 0)
    added = shown_packet(tools['update_citations'](
        id=memory, model=MODEL, add=[{'target_id': shown(repair), 'target_quote': QUOTE}],
        **tool_revision_arguments(memory)))
    assert added['ok'], added
    (made,) = store.get(memory).citations

    reply, entry = _edit(tools, store, memory, source_quote='runs twice')
    assert reply['ok'], reply
    assert _kept(entry) == (repair, 'runs twice', QUOTE) and entry['target_binding'] == made['target_binding']
    # New words may stand anywhere in the file.
    reply, entry = _edit(tools, store, memory, target_quote='Check the log.')
    assert reply['ok'], reply
    assert _kept(entry) == (repair, 'runs twice', 'Check the log.')
