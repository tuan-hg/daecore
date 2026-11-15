"""Every reply that shows a memory says whether it has notes, and how many."""
import json

import pytest

from daecore.memory.annotation_writes import annotate_record
from daecore.memory.records.annotations import MORE_NOTES_HINT
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.replies import rendered
from tests.server.test_memory_read_facts import _views
from tests.server.test_names_support import remember
from tests.server.test_recall_support import served as served

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority')


def _annotate(store, record, *notes):
    for note in notes:
        annotate_record(store, record.id, content=note, expected_revisions=reviewed_revisions(store, record.id))


def test_every_view_counts_a_memorys_notes_and_no_count_means_none(served):
    tools, _, store = served
    noted = remember(served, 'The installer keeps its log for a day.')
    plain = remember(served, 'The installer writes no lock file.')
    notes = ['Checked again on Tuesday.', 'Applies to the offline installer only.', 'The day is local time.']
    _annotate(store, noted, *notes)
    seen = set()
    for name, item in _views(tools, noted.id):
        seen.add(name)
        if name == 'inspect':
            # Inspection lists every note, so it needs no count.
            assert 'annotations' not in item and {note['content'] for note in item['notes']} == set(notes)
            continue
        block = item['annotations']
        assert block['total'] == 3, (name, item)
        if name == 'explore_link':
            assert block == {'total': 3}
            continue
        shown = [note['content'] for note in block.get('items', ())]
        if name == 'recent_context':
            # Its note field is the newest note; the count says two more exist.
            assert item['note']['content'] == notes[-1] and shown == [], item
            assert block['hint'] == MORE_NOTES_HINT
        else:
            # Note text where the view reads, with the hint exactly while some are left out.
            assert set(shown) <= set(notes) and shown, (name, block)
            assert block.get('hint') == (MORE_NOTES_HINT if len(shown) < 3 else None), (name, block)
    assert seen == {'inspect', 'recall', 'browse', 'recent_context', 'explore_link'}
    for name, item in _views(tools, plain.id):
        assert 'annotations' not in item, (name, item)


def test_browse_previews_notes_within_its_page_and_counts_the_rest(served):
    from daecore.server.packet_contracts import BROWSE_BUDGET_BYTES

    tools, _, store = served
    records = [remember(served, f'Installer rule {number}.') for number in range(12)]
    for record in records:
        _annotate(store, record, *(f'Note {position} on rule {record.id[-4:]}. ' + 'x' * 480 for position in range(4)))
    reply = rendered(tools['browse'](query={'where': {'id_prefix': ['mem_']}}, workspaces='all'))
    assert len(json.dumps(reply, separators=(',', ':')).encode()) <= BROWSE_BUDGET_BYTES
    blocks = [item['annotations'] for item in reply['items']]
    assert len(blocks) == 12 and all(block['total'] == 4 for block in blocks)
    # Bytes ran out before every note fit; each cut block says so.
    assert any(len(block['items']) < 4 for block in blocks)
    assert all(block.get('hint') == (MORE_NOTES_HINT if len(block['items']) < 4 else None) for block in blocks)


def test_related_memories_count_notes_without_their_text(served):
    from daecore.server.packets import memory_neighbors

    _, _, store = served
    noted = remember(served, 'The installer keeps its log for a day.')
    plain = remember(served, 'The installer keeps its log for two days.')
    _annotate(store, noted, 'Checked again on Tuesday.')
    first, second = memory_neighbors([(store.observe(noted.id), 0.9), (store.observe(plain.id), 0.8)],
                                     near_duplicate_at=0.94)
    assert first['annotations'] == {'total': 1, 'items': [], 'hint': MORE_NOTES_HINT}
    assert 'annotations' not in second
