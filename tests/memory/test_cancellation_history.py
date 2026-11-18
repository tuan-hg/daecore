"""Canceled corrections cannot expose removed wording through their old reasons."""
import json
import shutil
from contextlib import closing
from datetime import UTC, datetime, timedelta

import pytest

from daecore.memory.action_preflight import MemoryActionIntent, prepare_memory_action
from daecore.memory.canonical.correction_row_data import read_rows
from daecore.memory.canonical.correction_rows import prove, prove_timeline
from daecore.memory.correction import CorrectionError, revert_correction, supersede_record
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.evidence_inspection import InspectionOptions, inspect_evidence
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.correction_history.contracts import CorrectionHistoryError
from daecore.memory.records.schema import MemoryEvent
from daecore.memory.store import MemoryStore
from tests._helpers.memory_revisions import reviewed_revisions

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
_AT = datetime(2026, 10, 26, 12, tzinfo=UTC)
_REMOVED = 'CANCELED_ONLY_WORDING_73912'


@pytest.mark.parametrize('mode', ['created', 'reused', 'none'])
@pytest.mark.parametrize('restore', [False, True])
def test_a_canceled_reason_leaves_only_bound_history(store, tmp_path, mode, restore):
    a = store.remember('The valid retained policy.', now=_AT).record
    b = None if mode == 'none' else store.remember(
        _REMOVED, _pending_winner_for=a.id if mode == 'created' else None, now=_AT,
    ).record
    result = supersede_record(
        store, a.id, CorrectionRequest(
            reason=_REMOVED, now=_AT,
            expected_revisions=reviewed_revisions(store, a.id, winner=b, winner_created=mode == 'created'),
        ), replacement=Replacement(b, created=mode == 'created', activate=mode == 'created') if b is not None else None,
    )
    correction = result['correction_id']
    prior = store.database.correction_events(correction)[0]
    backup = store.backup_to(tmp_path / 'before-undo.enc') if restore else None
    undo_at = _AT + timedelta(seconds=1)
    revert_correction(store, correction, now=undo_at)
    config, location = store.authority_config, store.database.store_path
    store.close()
    if restore:
        shutil.copy2(backup, location)
    with closing(MemoryStore(config)) as current:
        assert current.get(a.id).is_current
        if b is not None:
            assert (current.get(b.id) is None) is (mode == 'created')
        payload = inspect_evidence(a.id, store=current, options=InspectionOptions(classifier_installed=False))
        assert _REMOVED not in json.dumps(payload)
        history = current.database.correction_events(correction)
        canceled = next(event for event in history if event.event_id == prior.event_id)
        assert canceled.event_type is MemoryEventType.CANCELED_CORRECTION
        assert canceled.created_at == prior.created_at
        rows = read_rows(current.database._connection(), correction, entries=True)
        decision = prove(rows)
        assert decision.cancellation.decided_at == undo_at
        assert decision.assessment.operation.reason is None
        assert canceled.metadata == {}
        assert canceled.reason is None
        assert current.database.correction_history(correction).assessment().canceled
        assert correction in current.database.matching_correction_ids(correction[:16], limit=5)
        refusal = prepare_memory_action(MemoryActionIntent.REVERT, store=current, correction_id=correction[:16])
        assert refusal.code == 'correction_inactive'
        assert not current.database.retirement_conflicts({a.id})
        with pytest.raises(CorrectionError, match='already been reverted'):
            revert_correction(current, correction, now=undo_at)
        corrupt = canceled.to_dict()
        corrupt['reason'] = _REMOVED
        with pytest.raises(ValueError, match='carries no reason or metadata'):
            MemoryEvent.from_dict(corrupt)
        timeline = rows.timeline()
        prove_timeline(decision, timeline)
        del timeline[canceled.event_id]
        with pytest.raises(CorrectionHistoryError, match='timeline does not hold'):
            prove_timeline(decision, timeline)
