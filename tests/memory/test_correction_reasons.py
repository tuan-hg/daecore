"""Required correction reasons preserve accepted text and refuse invalid writes."""
from __future__ import annotations

import pytest

from daecore.memory.action_preflight import (
    MemoryActionIntent,
    MemoryActionRefusal,
    PreparedMemoryAction,
    prepare_memory_action,
)
from daecore.memory.correction import CorrectionError, merge_records, supersede_record
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.records.contracts import MemoryEventType
from tests._helpers.memory_revisions import reviewed_revisions

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


@pytest.mark.parametrize('merge', [False, True], ids=['supersede', 'merge'])
@pytest.mark.parametrize(('reason', 'expected'), [
    ('  The policy changed.\n', 'The policy changed.'),
    ('\t' + 'é🙂X ' * 63 + 'abcd\n ', 'é🙂X ' * 63 + 'abcd'),
    (None, None), (' \n\t ', None), (123, None), ('x' * 257, None),
    ('  ' + '🙂' * 257 + '\n', None),
], ids=['trim', '256-unicode', 'missing', 'blank', 'not-text', '257', '257-padded-unicode'])
def test_preflight_and_direct_writer_share_reason_contract(store, merge, reason, expected):
    targets = [store.remember('Use the original port.').record]
    if merge:
        targets.append(store.remember('The port is configured separately.').record)
    winner = store.remember('Use the revised port.').record
    target_ids = [record.id for record in targets]
    before = [record.to_dict() for record in store.list_records(include_inactive=True)]
    events_before = store.list_events()
    reviewed = reviewed_revisions(store, target_ids, winner=winner)
    prepared = prepare_memory_action(
        MemoryActionIntent.MERGE if merge else MemoryActionIntent.SUPERSEDE,
        store=store, target_memory_ids=target_ids, content=winner.content,
        correction_reason=reason,
    )

    def write():
        if merge:
            return merge_records(store, target_ids, CorrectionRequest(reason=reason, expected_revisions=reviewed),
            replacement=Replacement(winner))
        return supersede_record(store, target_ids[0], CorrectionRequest(reason=reason, expected_revisions=reviewed),
        replacement=Replacement(winner))

    if expected is None:
        assert isinstance(prepared, MemoryActionRefusal)
        assert prepared.code == 'invalid_request'
        with pytest.raises(CorrectionError, match='correction_reason') as refused:
            write()
        assert str(refused.value) == prepared.message
        assert [record.to_dict() for record in store.list_records(include_inactive=True)] == before
        assert store.list_events() == events_before
        assert reviewed_revisions(store, target_ids, winner=winner) == reviewed
    else:
        assert isinstance(prepared, PreparedMemoryAction)
        assert prepared.correction_reason == expected
        result = write()
        closures = [event for event in store.database.correction_events(result['correction_id'])
                    if event.event_type is MemoryEventType.SUPERSEDED]
        assert len(closures) == len(target_ids)
        assert store.database.correction_history(result['correction_id']).assessment().operation.reason == expected
        assert all(event.reason is None for event in closures), 'the decision owns the reason'
        assert all(not store.get(target_id).is_current for target_id in target_ids)
