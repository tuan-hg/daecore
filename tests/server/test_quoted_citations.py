"""A document citation names the words it rests on: every write refuses one without them, and one a memory
already holds is repaired by naming them."""
from contextlib import closing

import pytest

from daecore.memory import index_projection
from daecore.memory.citation_resolution import resolve_citation_target
from daecore.memory.records.citations import CitationInput
from daecore.storage.index import connections
from daecore.storage.index.document_writers import delete_document
from daecore.time_utils import utc_now
from tests._helpers.document_targets import document_target
from tests._helpers.evidence_ids import corp_ref, shown
from tests._helpers.memory_revisions import correction_arguments, tool_revision_arguments
from tests._helpers.replies import shown_packet
from tests._helpers.unquoted_citations import store_unquoted_citations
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


def _flag(tools, memory):
    (item,) = [item for item in _recall(tools['recall'])['items'] if item['id'] == shown(memory)]
    return item.get('support', {}).get('status')


@pytest.mark.parametrize(('write', 'field'), [
    ('remember', 'citations[0].target_quote'),
    ('correct_memory', 'citations[0].target_quote'),
    ('add', 'add[0].target_quote'),
    ('edit', 'edit[0].target_quote'),
])
def test_every_write_refuses_a_document_citation_without_a_quote_and_saves_nothing(served, write, field):
    tools, base, store = served
    memory = _remember(store, base, 'The installer runs twice.', CitationInput(GUIDE_ID, target_quote=QUOTE))
    (made,) = store.get(memory).citations
    content = 'The installer must run twice.'

    def call(**quote):
        cited = {'target_id': shown(GUIDE_ID), **quote}
        if write == 'remember':
            return tools['remember'](content=content, model=MODEL, citations=[cited])
        if write == 'correct_memory':
            return tools['correct_memory'](
                operation='replace', correction_reason='Stated exactly.', model=MODEL, new_content=content,
                citations=[cited], **correction_arguments(memory, content))
        change = {'add': [cited]} if write == 'add' else {'edit': [{'edge_id': made['edge_id'], **cited}]}
        return tools['update_citations'](id=memory, model=MODEL, **change, **tool_revision_arguments(memory))

    before = _saved(store)
    refused = shown_packet(call())
    assert (refused['ok'], refused['code'], refused['field']) == (False, 'quote_required', field), refused
    assert _saved(store) == before
    assert shown_packet(call(target_quote='Keep the logs.'))['ok'] is True


def test_a_citation_saved_without_a_quote_only_points_at_its_file(served):
    """An older save can hold a citation of the whole file. An edit in that file leaves it unflagged, and only the
    file's removal flags it. Renewing it asks for the words the claim rests on, which later edits are judged by."""
    tools, base, store = served
    memory = _remember(store, base, 'The installer runs twice.')
    store_unquoted_citations(store, memory, [resolve_citation_target(GUIDE_ID, store=store, corpus_resolver=_resolve)],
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
    store_unquoted_citations(store, memory, [resolve_citation_target(GUIDE_ID, store=store, corpus_resolver=_resolve)],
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
    store_unquoted_citations(store, memory, [resolve_citation_target(
        replaced, store=store,
        corpus_resolver=lambda ref: document_target(ref, GUIDE, scope=WS, path='docs/guide.md', words=QUOTE),
    )], now=utc_now())
    (edge,) = [entry['edge_id'] for entry in store.get(memory).citations]

    before = _saved(store)
    refused = shown_packet(tools['update_citations'](id=memory, model=MODEL, renew=[edge],
                                                     **tool_revision_arguments(memory)))
    assert (refused['ok'], refused['code'], refused['field']) == (False, 'quote_required', 'renew[0].target_quote')
    assert _saved(store) == before
