"""Origin-set attribution and corroboration semantics.

The content-only ``memory_id`` folds the same insight written from several
workspaces onto ONE record, with later writers recorded in
``metadata['corroboration_origins']``. Conflict and operator attribution
surfaces consult the full origin set; recall remains installation-global.
"""
from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from daecore.memory import MemoryStore
from daecore.memory.as_of import apply_as_of, resolve_history
from daecore.memory.conflict_signals import evaluate_conflict
from daecore.memory.correction import SAC_CORRECTION_PROVENANCE_KEY
from daecore.memory.schema import (
    MemoryRecord,
    MemoryState,
    MemoryTier,
    origin_workspaces,
)
from daecore.retrieval.context_composer import retrieve_memory_context

_CREATED = datetime(2026, 5, 1, 12, 0, 0, tzinfo=UTC)


def _record(
    content,
    *,
    rid,
    workspace_id=None,
    corroborations=None,
    state=MemoryState.ACTIVE,
    created_at=None,
    superseded_by=None,
    superseded_at=None,
):
    metadata = {}
    if corroborations is not None:
        metadata['corroboration_origins'] = list(corroborations)
    created = created_at or _CREATED
    return MemoryRecord(
        id=rid,
        content=content,
        tier=MemoryTier.LONG,
        state=state,
        source='test',
        types=['observation'],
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
        superseded_by=superseded_by,
        superseded_at=superseded_at,
        content_type='observation',
        epistemic_class='agent_authored',
        validation_status='unverified',
    )


def _store(tmp_path, records):
    config = SimpleNamespace(
        memory_root=tmp_path / 'memory', repo_root=tmp_path,
    )
    store = MemoryStore(config)
    with store._locked():
        existing = store._backend._read_records()
        for record in records:
            existing[record.id] = record
        store._backend._write_records(existing)
    return store


def test_origin_workspaces_includes_primary_and_corroborations():
    record = _record(
        'shared insight', rid='m1',
        workspace_id='ws-a', corroborations=['ws-a', 'ws-b'],
    )
    assert origin_workspaces(record) == frozenset({'ws-a', 'ws-b'})


def test_origin_workspaces_of_unattributed_record_is_the_none_singleton():
    # The None member is exactly what a relaxed-mode admit-set matches.
    assert origin_workspaces(_record('solo', rid='m2')) == frozenset({None})


def test_origin_workspaces_duck_types_over_lightweight_rows():
    # The read surfaces call this over store rows, overlay entries, and test
    # doubles — anything carrying workspace_id + metadata. A row whose
    # metadata is None (not a dict) must not raise.
    row = SimpleNamespace(workspace_id='ws-a', metadata=None)
    assert origin_workspaces(row) == frozenset({'ws-a'})


def test_retrieve_memory_context_is_global_across_attributions(tmp_path):
    store = _store(tmp_path, [
        _record(
            'zebra shared fact', rid='m_shared',
            workspace_id='ws-a', corroborations=['ws-a', 'ws-b'],
        ),
        _record('zebra alpha-only fact', rid='m_alpha', workspace_id='ws-a'),
    ])
    context = retrieve_memory_context(
        store, 'zebra fact',
        record_activation=False,
    )
    ids = {item['memory_id'] for item in context['items']}
    assert ids == {'m_shared', 'm_alpha'}


def test_workspace_filter_argument_is_retired(tmp_path):
    store = _store(tmp_path, [
        _record('zebra unowned fact', rid='m_unowned'),
    ])
    with pytest.raises(TypeError):
        retrieve_memory_context(
            store, 'zebra fact',
            workspace_filter=frozenset({'ws-a', None}),
            record_activation=False,
        )


_LEFT_CLAIM = 'payment retries are always safe to enable for the ledger'
_RIGHT_CLAIM = 'payment retries are never safe to enable for the ledger'


def test_conflict_suppressed_for_disjoint_attributed_records():
    # Parallel truths about different codebases — same wording, no shared
    # origin, no conflict.
    left = _record(_LEFT_CLAIM, rid='c1', workspace_id='ws-a')
    right = _record(_RIGHT_CLAIM, rid='c2', workspace_id='ws-b')
    report = evaluate_conflict(left, right)
    assert report.flagged is False
    assert report.signals == ()
    assert report.score == 0.0


def test_conflict_not_suppressed_when_origins_overlap_via_corroboration():
    # Identical wording to the suppressed case above — the ONLY difference is
    # the corroboration overlap, so a nonzero score here proves the
    # disjointness gate consults the full origin set.
    left = _record(
        _LEFT_CLAIM, rid='c3',
        workspace_id='ws-a', corroborations=['ws-a', 'ws-b'],
    )
    right = _record(_RIGHT_CLAIM, rid='c4', workspace_id='ws-b')
    report = evaluate_conflict(left, right)
    assert report.score > 0.0
    assert report.signals != ()


def test_resolve_history_is_global(tmp_path):
    at = datetime(2026, 6, 1, tzinfo=UTC)
    store = _store(tmp_path, [
        _record(
            'zebra retired foreign insight', rid='m_foreign_pred',
            workspace_id='ws-b', state=MemoryState.SUPERSEDED,
        ),
    ])

    items, _s, _d, _e = resolve_history([], 'zebra retired', at, store)
    assert any(item.get('memory_id') == 'm_foreign_pred' for item in items)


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
        'kappa converged head', rid='m_head',
        workspace_id='ws-b', corroborations=['ws-b', 'ws-a'],
        created_at=_T_SUPERSEDED,
    )
    head.metadata[SAC_CORRECTION_PROVENANCE_KEY] = {
        'target_id': 'm_pred',
        'reason': 'corrected by a converging content address',
        'correction_id': 'corr_test_convergent',
        'at': '2026-03-01T00:00:00+00:00',
    }
    return _store(tmp_path, [
        _record(
            'kappa ws-a-only retired predecessor', rid='m_pred',
            workspace_id='ws-a', state=MemoryState.SUPERSEDED,
            created_at=_T_OLD,
            superseded_by='m_head', superseded_at=_T_SUPERSEDED,
        ),
        head,
    ])


def test_as_of_chain_walk_substitutes_global_predecessor(tmp_path):
    store = _convergent_chain(tmp_path)
    head_item = {'memory_id': 'm_head', 'text': 'kappa converged head'}

    items, substituted, _drop, _exp = apply_as_of(
        [head_item], _T_BEFORE, store,
    )
    assert [i['memory_id'] for i in items] == ['m_pred']
    assert substituted == 1


def test_resolve_history_uses_global_chain_walk(tmp_path):
    store = _convergent_chain(tmp_path)
    items, _sub, _drop, _exp = resolve_history(
        [{'memory_id': 'm_head', 'text': 'kappa converged head'}],
        'kappa', _T_BEFORE, store,
    )
    assert any(i.get('memory_id') == 'm_pred' for i in items)


def _hydrated_original(store):
    context = retrieve_memory_context(
        store, 'kappa converged',
        include_superseded=True,
        record_activation=False,
    )
    head = next(
        item for item in context['items'] if item['memory_id'] == 'm_head'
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


def test_resolve_history_admits_a_corroborated_predecessor(tmp_path):
    at = datetime(2026, 6, 1, tzinfo=UTC)
    store = _store(tmp_path, [
        _record(
            'zebra retired shared insight', rid='m_shared_pred',
            workspace_id='ws-b', corroborations=['ws-b', 'ws-a'],
            state=MemoryState.SUPERSEDED,
        ),
    ])
    items, _s, _d, _e = resolve_history(
        [], 'zebra retired', at, store,
    )
    assert any(item.get('memory_id') == 'm_shared_pred' for item in items)




@pytest.fixture(autouse=True)
def _ambient_operation_authority(canonical_store_authority):
    """Run every test in this module under the registered production
    capability for the surfaces it drives; direct backend and protocol
    writes are guarded and refuse without an admitted operation."""
    yield
