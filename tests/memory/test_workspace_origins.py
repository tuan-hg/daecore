"""Origin-set attribution and corroboration semantics.

The content-only ``memory_id`` folds the same insight written from several
workspaces onto ONE record, with later writers recorded in
``metadata['corroboration_origins']``. Correction and operator attribution
surfaces consult the full origin set; recall remains installation-global.
"""
from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from daecore.memory.records.contracts import memory_id
from daecore.memory.records.schema import (
    workspace_origins,
)
from daecore.memory.search import MemorySearchHit
from daecore.memory.store import MemoryStore
from daecore.retrieval.context_composer import prepare_memory_context
from tests._helpers.memory_state import (
    append_historical_events,
    set_exact_record_state,
)
from tests._helpers.read_facts import observed_facts
from tests._helpers.records import lifecycle_events_for, make_record

_CREATED = datetime(2026, 5, 1, 12, 0, 0, tzinfo=UTC)
_HEAD_CONTENT = 'kappa converged head'
_HEAD_ID = memory_id(_HEAD_CONTENT)


def _record(
    content,
    *,
    workspace_id=None,
    corroborations=None,
    retired=False,
    created_at=None,
    superseded_by=None,
    invalid_at=None,
):
    metadata = {}
    if corroborations is not None:
        metadata['corroboration_origins'] = list(corroborations)
    created = created_at or _CREATED
    return make_record(
        id=memory_id(content),
        content=content,
        workspace_id=workspace_id,
        metadata=metadata,
        created_at=created,
        updated_at=created,
        invalid_at=(invalid_at or created) if retired else None,
        superseded_by=superseded_by,
    )


_OPEN_STORES = []


def _store(tmp_path, records):
    config = SimpleNamespace(
        memory_root=tmp_path / 'memory', repo_root=tmp_path,
    )
    store = MemoryStore(config)
    _OPEN_STORES.append(store)
    set_exact_record_state(store, records)
    # History is read from the event log, so a seeded chain carries the
    # creation and supersession events that exact state implies.
    append_historical_events(store, lifecycle_events_for(records))
    return store


def test_workspace_origins_includes_primary_and_corroborations():
    record = _record(
        'shared insight',
        workspace_id='ws-a', corroborations=['ws-a', 'ws-b'],
    )
    assert workspace_origins(record.workspace_id, record.metadata['corroboration_origins']) == frozenset({'ws-a', 'ws-b'})


def test_workspace_origins_of_unattributed_record_is_the_none_singleton():
    # The None member is exactly what a relaxed-mode admit-set matches.
    assert workspace_origins(None, None) == frozenset({None})


def test_prepare_memory_context_is_global_across_attributions(tmp_path):
    store = _store(tmp_path, [
        _record(
            'zebra shared fact',
            workspace_id='ws-a', corroborations=['ws-a', 'ws-b'],
        ),
        _record('zebra alpha-only fact', workspace_id='ws-a'),
    ])
    context = prepare_memory_context(
        'zebra fact',
        hits=[MemorySearchHit(record=record, score=1., reasons=['hybrid=1'],
            memory_revision=store.observe(record.id).memory_revision, read_facts=observed_facts(store, record.id),
        ) for record in store.list_records(include_inactive=True)],
    )
    ids = {item['memory_id'] for item in context['items']}
    assert ids == {
        memory_id('zebra shared fact'),
        memory_id('zebra alpha-only fact'),
    }


def test_workspace_filter_argument_is_retired(tmp_path):
    store = _store(tmp_path, [
        _record('zebra unowned fact'),
    ])
    with pytest.raises(TypeError):
        prepare_memory_context(
            'zebra fact',
            hits=[MemorySearchHit(record=record, score=1., reasons=['hybrid=1'],
                memory_revision=store.observe(record.id).memory_revision, read_facts=observed_facts(store, record.id),
            ) for record in store.list_records(include_inactive=True)],
            workspace_filter=frozenset({'ws-a', None}),
        )


@pytest.fixture(autouse=True)
def _ambient_operation_authority(canonical_store_authority):
    """Run every test in this module under the registered production
    capability for the surfaces it drives; direct backend and protocol
    writes are guarded and refuse without an admitted operation."""
    yield
    while _OPEN_STORES:
        _OPEN_STORES.pop().close()


def test_recall_lists_the_workspaces_that_saved_a_memory_only_when_several_did(tmp_path):
    """A content-addressed id means a second workspace writing the same text
    lands on this record rather than minting a new one, so its origin list
    shows which workspaces saved it. One origin says nothing, so it is absent.
    """
    from daecore.retrieval.presentation import present_evidence

    store = _store(tmp_path, [
        _record('zebra shared fact', workspace_id='ws-b', corroborations=['ws-b', 'ws-a']),
        _record('zebra alpha-only fact', workspace_id='ws-a', corroborations=['ws-a']),
    ])
    context = prepare_memory_context(
        'zebra fact',
        hits=[MemorySearchHit(record=record, score=1., reasons=['hybrid=1'],
            memory_revision=store.observe(record.id).memory_revision, read_facts=observed_facts(store, record.id),
        ) for record in store.list_records(include_inactive=True)],
    )
    assert {item['memory_id']: item.get('origin_workspace_ids') for item in context['items']} == {
        memory_id('zebra shared fact'): ['ws-a', 'ws-b'],
        memory_id('zebra alpha-only fact'): None,
    }

    def presented(origins):
        return present_evidence(
            {'memory_id': _HEAD_ID, 'kind': 'owned_memory', 'excerpt_exact': True,
             'origin_workspace_ids': origins},
            rank=1, focus='general',
        )

    assert presented(['ws-a', 'ws-b'])['origin_workspace_ids'] == ['ws-a', 'ws-b']
    assert 'origin_workspace_ids' not in presented(None)
