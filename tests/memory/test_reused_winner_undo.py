"""Undo removes its own assertions even while a reused winner is retired."""
from datetime import UTC, datetime, timedelta

import pytest

from daecore.memory.correction import merge_records, revert_correction, supersede_record
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.records.citations import CitationInput
from tests._helpers.memory_revisions import reviewed_revisions

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
NOW = datetime(2026, 10, 21, tzinfo=UTC)


@pytest.mark.parametrize('merge', [False, True])
@pytest.mark.parametrize('retirement_first', [False, True])
def test_undo_removes_its_citation_from_a_retired_reused_winner(store, merge, retirement_first):
    original = store.remember('The winner already had this support.', now=NOW).record
    carried = store.remember('Support introduced only by the correction.', now=NOW).record
    winner = store.remember('An existing winner.', citations=(CitationInput(original.id),), now=NOW).record
    target = store.remember('An older claim.', citations=(CitationInput(carried.id),), now=NOW).record
    if merge:
        other = store.remember('Another older claim.', now=NOW).record
        first = merge_records(store, [target.id, other.id], CorrectionRequest(
            reason='Consolidate.', carry_citations=True, now=NOW + timedelta(seconds=1),
            expected_revisions=reviewed_revisions(store, [target.id, other.id], winner=winner),
        ), replacement=Replacement(winner),
        )
    else:
        first = supersede_record(store, target.id, CorrectionRequest(
            reason='Correct.', carry_citations=True, now=NOW + timedelta(seconds=1),
            expected_revisions=reviewed_revisions(store, target.id, winner=winner),
        ), replacement=Replacement(winner),
        )
    second = supersede_record(store, winner.id, CorrectionRequest(
        reason='Retire the winner.', now=NOW + timedelta(seconds=2),
        expected_revisions=reviewed_revisions(store, winner.id),
    ),
    )
    order = [second, first] if retirement_first else [first, second]
    for offset, correction in enumerate(order, start=3):
        revert_correction(store, correction['correction_id'], now=NOW + timedelta(seconds=offset))
        if not retirement_first and offset == 3:
            retired = store.get(winner.id)
            assert not retired.is_current, 'undo must preserve the later retirement'
            assert [entry['target_id'] for entry in retired.citations] == [original.id]
    current = store.get(winner.id)
    assert current.is_current
    assert [entry['target_id'] for entry in current.citations] == [original.id]
    assert store.get(target.id).is_current
    if merge:
        assert store.get(other.id).is_current
