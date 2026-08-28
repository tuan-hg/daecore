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

from daecore.memory.as_of import apply_as_of, resolve_history
from daecore.memory.correction import SAC_CORRECTION_PROVENANCE_KEY
from daecore.memory.schema import (
    MemoryRecord,
    TierMode,
    memory_id,
    origin_workspaces,
)
from daecore.memory.store import MemoryStore
from daecore.retrieval.context_composer import retrieve_memory_context
from tests._helpers.evidence_ids import corr_ref
from tests._helpers.memory_state import set_exact_record_state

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
    superseded_at=None,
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
        invalid_at=(superseded_at or created) if retired else None,
        superseded_by=superseded_by,
        superseded_at=superseded_at,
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


def test_retrieve_memory_context_is_global_across_attributions(tmp_path):
    store = _store(tmp_path, [
        _record(
            'zebra shared fact',
            workspace_id='ws-a', corroborations=['ws-a', 'ws-b'],
        ),
        _record('zebra alpha-only fact', workspace_id='ws-a'),
    ])
    context = retrieve_memory_context(
        store, 'zebra fact',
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
        retrieve_memory_context(
            store, 'zebra fact',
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
    the `include_superseded` hydration path — fire at all.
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
            superseded_by=_HEAD_ID, superseded_at=_T_SUPERSEDED,
        ),
        head,
    ])


def test_as_of_chain_walk_substitutes_global_predecessor(tmp_path):
    store = _convergent_chain(tmp_path)
    head_item = {'memory_id': _HEAD_ID, 'text': _HEAD_CONTENT}

    items, substituted, _drop, _exp = apply_as_of(
        [head_item], _T_BEFORE, store,
    )
    assert [i['memory_id'] for i in items] == [_PREDECESSOR_ID]
    assert substituted == 1


def test_resolve_history_uses_global_chain_walk(tmp_path):
    store = _convergent_chain(tmp_path)
    items, _sub, _drop, _exp = resolve_history(
        [{'memory_id': _HEAD_ID, 'text': _HEAD_CONTENT}],
        'kappa', _T_BEFORE, store,
    )
    assert any(i.get('memory_id') == _PREDECESSOR_ID for i in items)


def _hydrated_original(store):
    context = retrieve_memory_context(
        store, 'kappa converged',
        include_superseded=True,
    )
    head = next(
        item for item in context['items'] if item['memory_id'] == _HEAD_ID
    )
    # Non-vacuity: the hydration path must actually have fired. Without the
    # correction provenance on the head this key is absent and every assertion
    # below would pass against a code path that never ran.
    assert head.get('correction') is not None
    return head['correction']['original']


def test_superseded_hydration_serves_global_predecessor_body(tmp_path):
    original = _hydrated_original(_convergent_chain(tmp_path))
    assert original['content'] == 'kappa ws-a-only retired predecessor'
    assert 'redacted' not in original


@pytest.fixture(autouse=True)
def _ambient_operation_authority(canonical_store_authority):
    """Run every test in this module under the registered production
    capability for the surfaces it drives; direct backend and protocol
    writes are guarded and refuse without an admitted operation."""
    yield
    while _OPEN_STORES:
        _OPEN_STORES.pop().close()
