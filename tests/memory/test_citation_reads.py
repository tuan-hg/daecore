"""The canonical citation readers admit only memory a reader may see."""

from __future__ import annotations

from contextlib import closing

import pytest

from daecore.memory.citation_lookup import read_assertions
from daecore.memory.citation_upkeep import citation_record_reader
from daecore.memory.policy import canonical_selection_sql
from daecore.memory.records.citations import CitationInput
from tests._helpers.evidence_ids import mem_ref

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def test_a_hidden_body_makes_no_assertions(store):
    first = store.remember('The deploy runs nightly.').record
    second = store.remember('The deploy needs a fresh index.').record
    holder = store.remember('Deploys are safe at night.',
                            citations=(CitationInput(second.id), CitationInput(first.id))).record
    # A correction winner minted but not yet committed is no reader's evidence.
    pending = store.remember('Deploys are safe at any hour.', citations=(CitationInput(first.id),),
                             _pending_winner_for=holder.id).record
    with store.database.query_snapshot() as reader, closing(read_assertions(
            reader._connection(), [pending.id, holder.id], selection=canonical_selection_sql({}))) as rows:
        found = [(memory, owner, entry['target_id']) for memory, owner, entry in rows]
    # Each citation of the visible body, in the order the body makes them.
    assert found == [(holder.id, 'body', citation['target_id']) for citation in holder.citations]
    assert {target for _memory, _owner, target in found} == {first.id, second.id}


def test_a_hidden_citation_target_reads_as_absent(store):
    visible = store.remember('The index rebuilds hourly.').record
    pending = store.remember('The index rebuilds daily.', _pending_winner_for=visible.id).record
    never_saved = mem_ref('never saved')
    with store.database.query_snapshot() as reader:
        record_for = citation_record_reader(reader._connection(), {},
                                            references=[visible.id, pending.id, never_saved])
        assert record_for(visible.id).id == visible.id
        # Hidden and absent agree, so a citation of either cannot reveal the hidden one.
        assert record_for(pending.id) is None
        assert record_for(never_saved) is None
