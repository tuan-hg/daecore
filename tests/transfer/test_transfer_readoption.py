"""A device move preserves adoption decisions and the history their inverses need."""
from __future__ import annotations

from contextlib import closing

import pytest

from daecore.config import load_config
from daecore.memory.correction import supersede_record
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.correction_state import review_retirement
from daecore.memory.records.lifecycle import is_qualifying_event
from daecore.memory.records.remember import ReadoptionIntent
from daecore.memory.store import MemoryStore
from tests._helpers.memory_revisions import reviewed_revisions
from tests.transfer._harness import DESTINATION_USER

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def test_export_keeps_the_history_needed_to_explain_a_readopted_chain(homes):
    homes.seed_source(imported=False, owned=0)
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        a, b = [store.remember(body).record for body in ('The earlier policy.', 'The later policy.')]
        supersede_record(store, a.id, CorrectionRequest(
            reason='The policy changed.', expected_revisions=reviewed_revisions(store, a.id, winner=b),
        ), replacement=Replacement(b))
        supersede_record(store, b.id, CorrectionRequest(
            reason='No current policy remains.', expected_revisions=reviewed_revisions(store, b.id),
        ))
        review = review_retirement(store.database, a.id)
        adopted = store.remember(a.content, readopt=ReadoptionIntent(review.token, 'The earlier policy applies again.'))
        source_event = next(event for event in store.list_events() if event.event_id == adopted.adoption_event_id)
        assert is_qualifying_event(source_event)
        source = {record.id: record for record in store.list_records(include_inactive=True)}
        # The readoption made A current again and pointed the retired B back at it.
        assert source[a.id].is_current and (source[a.id].closed_by, source[a.id].superseded_by) == (None, None)
        assert not source[b.id].is_current and source[b.id].superseded_by == a.id
        assert store.database.retirement_conflicts(source) == set()
        source_decision = store.database.readoption(source_event.event_id)
    homes.prepare_destination()
    exported, outcome = homes.move()
    assert exported is not None and exported.ok and outcome.ok, (exported, outcome.to_dict())
    destination = homes.read_store(homes.destination, DESTINATION_USER)
    assert destination['records'][a.id].is_current
    assert not destination['records'][b.id].is_current
    assert destination['records'][b.id].superseded_by == a.id
    event = next(event for event in destination['event_list'] if event.event_id == adopted.adoption_event_id)
    assert event.to_dict() == {
        **source_event.to_dict(),
        'metadata': {'lifecycle_credit': False},
    }
    assert not is_qualifying_event(event)
    assert destination['records'][a.id].dormancy_basis_event_type == 'arrived'
    with homes.as_destination(), closing(MemoryStore(load_config())) as store:
        received = store.database.readoption(event.event_id)
        assert received.reviewed_path() == source_decision.reviewed_path()
        assert received.assertion == source_decision.assertion and received.reason == source_decision.reason
        assert received.attribution == {**source_decision.attribution, 'session': None}
        assert store.database.retirement_conflicts(destination['records']) == set()


def test_export_preserves_partial_paths_after_an_earlier_adoption_is_erased(homes):
    import json

    from daecore.memory.records.contracts import MemoryEventType

    homes.seed_source(imported=False, owned=0)
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        records = [store.remember('Transferred policy ' + letter).record for letter in 'ABCD']

        def retire(target, winner=None):
            supersede_record(store, target.id, CorrectionRequest(
                reason='The policy changed.',
                expected_revisions=reviewed_revisions(store, target.id, winner=winner),
            ), replacement=Replacement(winner) if winner is not None else None)

        for target, winner in zip(records, records[1:], strict=False):
            retire(target, winner)
        retire(records[-1])
        for index, target in enumerate(records[:3]):
            review = review_retirement(store.database, target.id)
            store.remember(target.content, readopt=ReadoptionIntent(review.token, 'The policy applies again.'))
            if index < 2:
                retire(target)
        erased = records[0]
        with store._locked():
            store.database.commit_erasure({erased.id: erased.incarnation_id})
        assert store.database.retirement_conflicts({record.id for record in store.list_records(include_inactive=True)}) == set()
    homes.prepare_destination()
    exported, outcome = homes.move()
    assert exported is not None and exported.ok and outcome.ok, (exported, outcome.to_dict())
    destination = homes.read_store(homes.destination, DESTINATION_USER)
    assert erased.id not in destination['records']
    assert destination['records'][records[2].id].is_current
    adoptions = [event for event in destination['event_list'] if event.event_type is MemoryEventType.READOPTED]
    with homes.as_destination(), closing(MemoryStore(load_config())) as store:
        assert store.database.retirement_conflicts(destination['records']) == set()
        received_paths = [store.database.readoption(event.event_id).reviewed_path() for event in adoptions]
    paths = json.dumps(received_paths)
    assert erased.id not in paths and erased.incarnation_id not in paths
    assert any(row == {'erased': True} for path in received_paths for row in path)
    assert all(not is_qualifying_event(event) for event in adoptions)


def test_import_refuses_a_readoption_that_names_a_later_retirement(homes):
    import hashlib
    from dataclasses import replace

    from daecore.transfer.export_file import ExportFileReader, ExportFileWriter, KdfCost
    from daecore.transfer.export_payload import ExportManifest, write_export_payload
    from daecore.transfer.members import decode_member, encode_member

    homes.seed_source(imported=False, owned=0)
    homes.prepare_destination()
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        target = store.remember('One policy adopted twice.').record

        def retire():
            return supersede_record(store, target.id, CorrectionRequest(
                reason='No longer current.', expected_revisions=reviewed_revisions(store, target.id),
            ))['correction_id']

        first = retire()
        review = review_retirement(store.database, target.id)
        adoption = store.remember(target.content, readopt=ReadoptionIntent(review.token, 'Current again.'))
        last = retire()

    exported, code = homes.export()
    assert exported.ok, exported.detail
    with exported.path.open('rb') as stream:
        reader = ExportFileReader(stream)
        reader.unlock(code)
        header, *members = b''.join(reader.plaintext()).splitlines(keepends=True)
    manifest = ExportManifest.from_line(header)
    changed = 0
    for index, line in enumerate(members):
        kind, data = decode_member(line)
        if kind == 'correction' and data['operation']['public_id'] == adoption.adoption_event_id:
            slot, = data['participants']
            assert slot['preimage']['closed_by'] == first
            slot['preimage']['closed_by'] = last
            members[index] = encode_member(kind, data)
            changed += 1
    assert changed == 1
    body = b''.join(members)
    modified = replace(manifest, total_bytes=len(body), payload_sha256=hashlib.sha256(body).hexdigest())
    path = homes.exchange / 'inconsistent.daecore'
    with path.open('xb') as stream:
        write_export_payload(ExportFileWriter(stream, code, cost=KdfCost(64, 1, 1)), modified, members)

    before = homes.read_store(homes.destination, DESTINATION_USER)
    status = homes.maintenance_status()
    refused = homes.import_file(path, code, approve=lambda _: pytest.fail('invalid history reached approval'))
    assert refused.refusal_code == 'source_state_inconsistent', refused
    assert 'retirement state disagrees with its correction history' in refused.detail, refused.detail
    assert homes.read_store(homes.destination, DESTINATION_USER) == before
    assert homes.maintenance_status() == status
    assert not homes.pending_imports()
    assert not list((homes.destination / 'imports').glob('*.json'))
