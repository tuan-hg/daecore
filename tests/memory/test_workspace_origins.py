"""Origin-set attribution semantics shared by every containment surface.

The content-only ``memory_id`` folds the same insight written from several
workspaces onto ONE record, with later writers recorded in
``metadata['corroboration_origins']``. Every surface that decides admission or
disjointness by workspace must consult the FULL origin set
(``MemoryRecord.origin_workspaces()``), never the primary ``workspace_id``
alone — otherwise a record workspace B independently wrote (but A wrote first)
is invisible to B under strict containment, and a real B-local contradiction
against it is silently suppressed.
"""
from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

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
        confidence=0.9,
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


def test_strict_filter_admits_a_record_the_workspace_corroborated(tmp_path):
    store = _store(tmp_path, [
        _record(
            'zebra shared fact', rid='m_shared',
            workspace_id='ws-a', corroborations=['ws-a', 'ws-b'],
        ),
        _record('zebra alpha-only fact', rid='m_alpha', workspace_id='ws-a'),
    ])
    context = retrieve_memory_context(
        store, 'zebra fact',
        workspace_filter=frozenset({'ws-b'}),
        record_activation=False,
    )
    ids = {item['memory_id'] for item in context['items']}
    # ws-b wrote m_shared too (corroborated); m_alpha is genuinely foreign.
    assert 'm_shared' in ids
    assert 'm_alpha' not in ids


def test_relaxed_filter_admits_unattributed_records_via_the_origin_set(tmp_path):
    store = _store(tmp_path, [
        _record('zebra unowned fact', rid='m_unowned'),
    ])
    context = retrieve_memory_context(
        store, 'zebra fact',
        workspace_filter=frozenset({'ws-a', None}),
        record_activation=False,
    )
    assert {item['memory_id'] for item in context['items']} == {'m_unowned'}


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


def test_resolve_history_reapplies_the_callers_containment(tmp_path):
    at = datetime(2026, 6, 1, tzinfo=UTC)
    store = _store(tmp_path, [
        _record(
            'zebra retired foreign insight', rid='m_foreign_pred',
            workspace_id='ws-b', state=MemoryState.SUPERSEDED,
        ),
    ])

    # Vacuity guard: with no filter the foreign predecessor genuinely merges.
    unfiltered, _s, _d, _e = resolve_history(
        [], 'zebra retired', at, store, workspace_filter=None,
    )
    assert any(
        item.get('memory_id') == 'm_foreign_pred' for item in unfiltered
    )

    # Strict containment for ws-a: the store-wide predecessor scan must not
    # re-admit what the live read excluded.
    contained, _s, _d, _e = resolve_history(
        [], 'zebra retired', at, store,
        workspace_filter=frozenset({'ws-a'}),
    )
    assert not any(
        item.get('memory_id') == 'm_foreign_pred' for item in contained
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


def test_as_of_chain_walk_withholds_a_predecessor_the_reader_cannot_see(tmp_path):
    # ws-b legitimately recalls the head. Asking what was true BEFORE the
    # supersession must not hand ws-b the ws-a-only body underneath it.
    store = _convergent_chain(tmp_path)
    head_item = {'memory_id': 'm_head', 'text': 'kappa converged head'}

    items, _sub, dropped, _exp = apply_as_of(
        [head_item], _T_BEFORE, store,
        workspace_filter=frozenset({'ws-b'}),
    )
    assert not any(i.get('memory_id') == 'm_pred' for i in items)
    # Dropped, NOT silently rewound to the head: the head was not the belief at
    # that time, and saying it was would be a different lie.
    assert dropped == 1
    assert items == []


def test_as_of_chain_walk_substitutes_for_a_reader_who_can_see_it(tmp_path):
    # Vacuity guard for the test above: the substitution genuinely happens for
    # ws-a, so the ws-b case proves containment rather than a dead code path.
    store = _convergent_chain(tmp_path)
    head_item = {'memory_id': 'm_head', 'text': 'kappa converged head'}

    items, substituted, _drop, _exp = apply_as_of(
        [head_item], _T_BEFORE, store,
        workspace_filter=frozenset({'ws-a'}),
    )
    assert [i['memory_id'] for i in items] == ['m_pred']
    assert substituted == 1


def test_resolve_history_threads_containment_into_the_chain_walk(tmp_path):
    # The same hole reachable through the surface the recall tools actually
    # call: resolve_history must not lose the filter on its way to apply_as_of.
    store = _convergent_chain(tmp_path)
    items, _sub, _drop, _exp = resolve_history(
        [{'memory_id': 'm_head', 'text': 'kappa converged head'}],
        'kappa', _T_BEFORE, store,
        workspace_filter=frozenset({'ws-b'}),
    )
    assert not any(i.get('memory_id') == 'm_pred' for i in items)


def _hydrated_original(store, admit):
    context = retrieve_memory_context(
        store, 'kappa converged',
        workspace_filter=frozenset(admit),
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


def test_superseded_hydration_redacts_a_foreign_predecessor_body(tmp_path):
    # include_superseded attaches the retired loser's body to an admitted
    # winner. The winner passing containment says nothing about its predecessor.
    original = _hydrated_original(_convergent_chain(tmp_path), {'ws-b'})
    assert original['memory_id'] == 'm_pred'
    assert original['content'] is None
    assert original['redacted'] == 'workspace_containment'


def test_superseded_hydration_serves_the_body_to_a_reader_who_may_see_it(tmp_path):
    # Vacuity guard: the body IS attached for ws-a, so the redaction above is
    # containment doing the work rather than an absent predecessor.
    original = _hydrated_original(_convergent_chain(tmp_path), {'ws-a'})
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
        workspace_filter=frozenset({'ws-a'}),
    )
    assert any(item.get('memory_id') == 'm_shared_pred' for item in items)
