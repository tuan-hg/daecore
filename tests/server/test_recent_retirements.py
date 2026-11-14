"""Recent activity reports a standing retirement without reviving its old claim."""
import json
from datetime import UTC, datetime, timedelta

import pytest

from daecore.memory.correction import revert_correction, supersede_record
from daecore.memory.correction_request import CorrectionRequest
from daecore.memory.store import MemoryStore
from daecore.server.packets import activity_packet, reply_body
from daecore.server.reads.recent_context import ACTIVITY_LIMIT, recent_context_snapshot
from daecore.server.scoping import CorpusWorkspaceSelection
from tests._helpers.evidence_ids import shown
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.memory_store import store_config
from tests._helpers.replies import rendered
from tests.server.test_recall_support import served as served

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
NOW = datetime(2026, 10, 20, tzinfo=UTC)


@pytest.fixture
def recent(tmp_path, native_text_searcher):
    store = MemoryStore(store_config(tmp_path))

    def read(cursor=None, **arguments):
        page = recent_context_snapshot(searcher=native_text_searcher, memory_database=store.database,
                                       selection=CorpusWorkspaceSelection.pinned('a'),
                                       policy_snapshot=lambda: {'consent': {}, 'workspaces': ['a']}, cursor=cursor,
                                       **arguments)
        return json.loads(reply_body(activity_packet(page, duration_ms=0)))

    yield store, read
    store.close()


def test_a_pure_retirement_has_its_time_and_reason_and_disappears_on_revert(recent):
    store, read = recent
    record = store.remember('The old claim should not be supplied as current evidence.', now=NOW).record
    result = supersede_record(store, record.id, CorrectionRequest(
        reason='This claim was disproved.', now=NOW + timedelta(seconds=1),
        expected_revisions=reviewed_revisions(store, record.id),
    ),
    )
    reply = read()
    (item,) = reply['items']
    assert item['id'] == shown(record.id) and item['activity_kind'] == 'retired_outright'
    assert item['activity_at'].startswith('2026-10-20T00:00:01') and item['reason'] == 'This claim was disproved.'
    assert 'content' not in item
    revert_correction(store, result['correction_id'], now=NOW + timedelta(seconds=2))
    reply = read()
    assert len(reply['items']) == 1 and reply['items'][0]['activity_kind'] == 'correction_reverted'


def test_retirements_page_in_order_alongside_current_activity(recent, monkeypatch):
    from daecore.memory.canonical.database import CanonicalDatabase

    store, read = recent
    identities = []
    for index in range(ACTIVITY_LIMIT + 2):
        record = store.remember(f'Retired claim number {index}.', now=NOW).record
        identities.append(shown(record.id))
        supersede_record(store, record.id, CorrectionRequest(
            reason=f'Claim {index} was disproved.', now=NOW + timedelta(seconds=index + 1),
            expected_revisions=reviewed_revisions(store, record.id),
        ),
        )
    current = store.remember('The current finding.', now=NOW + timedelta(seconds=ACTIVITY_LIMIT + 10)).record
    hydrated = []
    get_record = CanonicalDatabase.observe_record

    def read_record(database, identity):
        hydrated.append(identity)
        return get_record(database, identity)

    monkeypatch.setattr(CanonicalDatabase, 'observe_record', read_record)
    first = read()
    assert len(hydrated) == ACTIVITY_LIMIT + 1
    hydrated.clear()
    second = read(cursor=first['cursor'])
    assert [item['id'] for item in first['items'] + second['items']] == [shown(current.id), *reversed(identities)]
    assert len(first['items']) == ACTIVITY_LIMIT and 'cursor' not in second
    assert len(hydrated) == 3


def test_retiring_again_at_the_same_instant_reports_only_the_standing_reason(recent):
    store, read = recent
    record = store.remember('A claim with a mistaken first retirement.', now=NOW).record
    at = NOW + timedelta(seconds=1)
    earlier = supersede_record(store, record.id, CorrectionRequest(
        reason='The first reason was mistaken.', now=at,
        expected_revisions=reviewed_revisions(store, record.id),
    ),
    )
    revert_correction(store, earlier['correction_id'], now=at)
    supersede_record(store, record.id, CorrectionRequest(
        reason='The standing reason.', now=at, expected_revisions=reviewed_revisions(store, record.id),
    ),
    )
    (item,) = read()['items']
    assert item['activity_kind'] == 'retired_outright' and item['reason'] == 'The standing reason.'


def test_retirements_tied_in_time_use_ids_to_continue_without_repeats(recent):
    store, read = recent
    identities = []
    for index in range(ACTIVITY_LIMIT + 2):
        record = store.remember(f'A simultaneous retirement {index}.', now=NOW).record
        identities.append(record.id)
        supersede_record(store, record.id, CorrectionRequest(
            reason='A common correction.', now=NOW + timedelta(seconds=1),
            expected_revisions=reviewed_revisions(store, record.id),
        ),
        )
    first = read()
    second = read(cursor=first['cursor'])
    assert [item['id'] for item in first['items'] + second['items']] == [shown(identity) for identity in sorted(identities, reverse=True)]


def test_the_registered_tool_validates_and_renders_a_retirement(served):
    tools, _base, store = served
    record = store.remember('A claim the agent must stop using.', now=NOW).record
    supersede_record(store, record.id, CorrectionRequest(
        reason='The source corrected this claim.', now=NOW + timedelta(seconds=1),
        expected_revisions=reviewed_revisions(store, record.id),
    ),
    )
    (item,) = rendered(tools['recent_context']())['items']
    assert item['id'] == shown(record.id) and item['activity_kind'] == 'retired_outright'
    assert item['reason'] == 'The source corrected this claim.' and 'content' not in item


def test_a_retirement_is_owned_memory_and_listed_only_with_it(recent):
    store, read = recent
    record = store.remember('A claim later withdrawn.', now=NOW).record
    supersede_record(store, record.id, CorrectionRequest(
        reason='Withdrawn.', now=NOW + timedelta(seconds=1), expected_revisions=reviewed_revisions(store, record.id)))

    assert [item['activity_kind'] for item in read(kinds=('mem_',))['items']] == ['retired_outright']
    assert read(kinds=('imp_',))['items'] == [] and read(kinds=('doc_',))['items'] == []


def test_an_owned_retirement_is_left_out_when_only_imported_memory_is_asked_for(recent, native_text_searcher):
    from tests._helpers.records import commit_test_records, make_record, source_id_fixture

    store, _read = recent
    record = store.remember('A claim later withdrawn.', now=NOW).record
    supersede_record(store, record.id, CorrectionRequest(
        reason='Withdrawn.', now=NOW + timedelta(seconds=1), expected_revisions=reviewed_revisions(store, record.id)))
    imported = make_record('An imported note.', origin='imported', origin_subtype='codex', created_at=NOW,
                           updated_at=NOW, metadata={'_daecore_source_path': 'notes/MEMORY.md'})
    commit_test_records(store.database, [imported])
    consent = {'imported:codex': {'enabled': True, 'source_id': source_id_fixture()}}

    def listed(kinds):
        page = recent_context_snapshot(searcher=native_text_searcher, memory_database=store.database,
                                       selection=CorpusWorkspaceSelection.pinned('a'), kinds=kinds,
                                       policy_snapshot=lambda: {'consent': consent, 'workspaces': ['a']})
        return [(item['reference'], item['activity_kind']) for item in page['items']]

    assert (record.id, 'retired_outright') in listed(('mem_',))
    assert listed(('imp_',)) == [(imported.id, 'imported')]
