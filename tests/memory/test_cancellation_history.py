"""Canceled corrections cannot expose removed wording through their old reasons."""
import json
import shutil
from contextlib import closing
from datetime import UTC, datetime, timedelta

import pytest

from daecore.memory.action_preflight import MemoryActionIntent, prepare_memory_action
from daecore.memory.correction import CorrectionError, revert_correction, supersede_record
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.correction_state import correction_state_conflicts
from daecore.memory.evidence_inspection import InspectionOptions, inspect_evidence
from daecore.memory.records.citations import CitationInput
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.correction_occurrences import read_occurrence
from daecore.memory.records.schema import MemoryEvent
from daecore.memory.store import MemoryStore
from tests._helpers.memory_revisions import reviewed_revisions

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
_AT = datetime(2026, 10, 26, 12, tzinfo=UTC)
_REMOVED = 'CANCELED_ONLY_WORDING_73912'


@pytest.mark.parametrize('mode', ['created', 'reused', 'none'])
@pytest.mark.parametrize('restore', [False, True])
def test_canceled_reason_and_quotes_leave_only_bound_history(store, tmp_path, mode, restore):
    a = store.remember('The valid retained policy.', now=_AT).record
    evidence = store.remember('A witness for the earlier decision.', now=_AT).record
    b = None if mode == 'none' else store.remember(
        _REMOVED, _pending_winner_for=a.id if mode == 'created' else None, now=_AT,
    ).record
    result = supersede_record(
        store, a.id, CorrectionRequest(
            reason=_REMOVED, reason_citations=(CitationInput(evidence.id, source_quote=_REMOVED),),
            now=_AT,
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
        assert canceled.metadata['canceled_at'] == undo_at.isoformat().replace('+00:00', 'Z')
        assert canceled.reason is None and 'reason_citations' not in canceled.metadata
        assert read_occurrence(history).canceled
        assert correction in current.database.matching_correction_ids(correction[:16], limit=5)
        refusal = prepare_memory_action(MemoryActionIntent.REVERT, store=current, correction_id=correction[:16])
        assert refusal.code == 'action_preflight.correction_inactive'
        assert current.database.reason_citation_candidates(
            b.id if b is not None else a.id, after=None, limit=16, consent={}, history=True,
        ) == []
        records = {record.id: record for record in current.list_records(include_inactive=True)}
        assert correction_state_conflicts(records, current.list_events()) == set()
        with pytest.raises(CorrectionError, match='already been reverted'):
            revert_correction(current, correction, now=undo_at)
        corrupt = canceled.to_dict()
        corrupt['reason'] = _REMOVED
        with pytest.raises(ValueError, match='text-bearing'):
            MemoryEvent.from_dict(corrupt)
        corrupt = canceled.to_dict()
        for field in ('operation_head', 'operation_head_target', 'operation', 'mode'):
            corrupt['metadata'].pop(field, None)
        with pytest.raises(ValueError, match='operation binding'):
            MemoryEvent.from_dict(corrupt)
