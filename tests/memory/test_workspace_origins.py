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

from daecore.memory.as_of import resolve_selected_as_of
from daecore.memory.correction import SAC_CORRECTION_PROVENANCE_KEY
from daecore.memory.records.contracts import memory_id
from daecore.memory.records.schema import (
    MemoryRecord,
    TierMode,
    origin_workspaces,
)
from daecore.memory.search import MemorySearchHit
from daecore.memory.store import MemoryStore
from daecore.retrieval.context_composer import prepare_memory_context
from tests._helpers.evidence_ids import corr_ref
from tests._helpers.memory_state import (
    append_historical_events,
    set_exact_record_state,
)
from tests._helpers.records import lifecycle_events_for

_CREATED = datetime(2026, 5, 1, 12, 0, 0, tzinfo=UTC)
_HEAD_CONTENT = 'kappa converged head'
_PREDECESSOR_CONTENT = 'kappa ws-a-only retired predecessor'
_HEAD_ID = memory_id(_HEAD_CONTENT)
_PREDECESSOR_ID = memory_id(_PREDECESSOR_CONTENT)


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
    return MemoryRecord(
        id=memory_id(content),
        content=content,
        tier_mode=TierMode.PINNED_LONG,
        content_types=['observation'],
        facet_posteriors={
            'trap': 0.02,
            'decision': 0.04,
            'constraint': 0.03,
            'mechanism': 0.05,
            'procedure': 0.01,
        },
        classifier_version='test-classifier-v1',
        tau_version='test-tau-v1',
        workspace_id=workspace_id,
        metadata=metadata,
        created_at=created,
        updated_at=created,
        invalid_at=(invalid_at or created) if retired else None,
        superseded_by=superseded_by,
        content_type='observation',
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


def test_origin_workspaces_includes_primary_and_corroborations():
    record = _record(
        'shared insight',
        workspace_id='ws-a', corroborations=['ws-a', 'ws-b'],
    )
    assert origin_workspaces(record) == frozenset({'ws-a', 'ws-b'})


def test_origin_workspaces_of_unattributed_record_is_the_none_singleton():
    # The None member is exactly what a relaxed-mode admit-set matches.
    assert origin_workspaces(_record('solo')) == frozenset({None})


def test_origin_workspaces_duck_types_over_lightweight_rows():
    # The read surfaces call this over store rows, overlay entries, and test
    # doubles — anything carrying workspace_id + metadata. A row whose
    # metadata is None (not a dict) must not raise.
    row = SimpleNamespace(workspace_id='ws-a', metadata=None)
    assert origin_workspaces(row) == frozenset({'ws-a'})


def test_prepare_memory_context_is_global_across_attributions(tmp_path):
    store = _store(tmp_path, [
        _record(
            'zebra shared fact',
            workspace_id='ws-a', corroborations=['ws-a', 'ws-b'],
        ),
        _record('zebra alpha-only fact', workspace_id='ws-a'),
    ])
    context = prepare_memory_context(
        store,
        'zebra fact',
        hits=[MemorySearchHit(record=record, score=1., reasons=['hybrid=1']) for record in store.list_records(include_inactive=True)],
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
            store,
            'zebra fact',
            hits=[MemorySearchHit(record=record, score=1., reasons=['hybrid=1']) for record in store.list_records(include_inactive=True)],
            workspace_filter=frozenset({'ws-a', None}),
        )


_T_OLD = datetime(2026, 1, 1, tzinfo=UTC)
_T_SUPERSEDED = datetime(2026, 3, 1, tzinfo=UTC)
_T_BEFORE = datetime(2026, 2, 1, tzinfo=UTC)


def _convergent_chain(tmp_path):
    """The chain a content-addressed correction actually produces.

    ws-a wrote the predecessor. A correction of it minted a replacement BY
    CONTENT ADDRESS, which converged onto a record ws-b had already written
    independently — so the head is attributed to ws-b and corroborated by ws-a,
    while the predecessor stays ws-a-only. The head's origin set is a strict
    SUPERSET of its predecessor's, which is why admitting a head can never
    stand in for admitting its history.

    The head carries the same denormalized correction provenance a real
    supersede writes (`correction.py` stamps SAC_CORRECTION_PROVENANCE_KEY on
    the winner), because that key is what makes `correction_summary` — and so
    current correction labels — carry the predecessor reference.
    """
    head = _record(
        _HEAD_CONTENT,
        workspace_id='ws-b', corroborations=['ws-b', 'ws-a'],
        created_at=_T_SUPERSEDED,
    )
    head.metadata[SAC_CORRECTION_PROVENANCE_KEY] = {
        'target_id': _PREDECESSOR_ID,
        'reason': 'corrected by a converging content address',
        'correction_id': corr_ref('test_convergent'),
        'at': '2026-03-01T00:00:00+00:00',
    }
    return _store(tmp_path, [
        _record(
            _PREDECESSOR_CONTENT,
            workspace_id='ws-a', retired=True,
            created_at=_T_OLD,
            superseded_by=_HEAD_ID, invalid_at=_T_SUPERSEDED,
        ),
        head,
    ])


def test_as_of_chain_walk_substitutes_global_predecessor(tmp_path):
    store = _convergent_chain(tmp_path)
    try:
        items, outside = resolve_selected_as_of(({
            'memory_id': _HEAD_ID, 'text': _HEAD_CONTENT, 'channel': 'generated_memory',
        },), _T_BEFORE, lambda: store)
        assert [item['memory_id'] for item in items] == [_PREDECESSOR_ID]
        assert outside == []
        assert items[0]['rank_inherited']
    finally:
        store.close()


@pytest.fixture(autouse=True)
def _ambient_operation_authority(canonical_store_authority):
    """Run every test in this module under the registered production
    capability for the surfaces it drives; direct backend and protocol
    writes are guarded and refuse without an admitted operation."""
    yield
    while _OPEN_STORES:
        _OPEN_STORES.pop().close()


def test_independent_corroboration_surfaces_in_recall_only_above_one():
    """The count says how many origins independently reached the same insight.

    A content-addressed id means a second workspace writing the same text
    lands on this record rather than minting a new one, so the count is the
    durable evidence of agreement. At one it says nothing, so it is absent.
    """
    from daecore.retrieval.presentation import present_evidence

    def presented(count):
        return present_evidence(
            {'memory_id': _HEAD_ID, 'kind': 'owned_memory', 'excerpt_exact': True,
             'corroboration_count': count},
            rank=1, focus='general',
        )

    assert 'corroboration_count' not in presented(1)
    assert 'corroboration_count' not in presented(None)
    assert presented(3)['corroboration_count'] == 3
