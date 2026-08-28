"""Bi-temporal ``as_of`` recall — chain walk, interval pick, substitution,
N->1 convergence, and fail-closed parsing.

Fixture: one supersession thread v1 -> v2 -> v3 with a per-T answer key, plus
focused cases for merge convergence and replacement-free retirement.
"""
from __future__ import annotations

import logging
from datetime import UTC, datetime

import pytest

from daecore.memory.as_of import apply_as_of, parse_as_of, version_at, walk_chain
from daecore.memory.lifecycle import Attention, TierMode
from daecore.memory.schema import MemoryRecord
from tests._helpers.evidence_ids import mem_ref

T0 = datetime(2026, 1, 1, tzinfo=UTC)   # v1 born
T1 = datetime(2026, 3, 1, tzinfo=UTC)   # v1 -> v2
T2 = datetime(2026, 6, 1, tzinfo=UTC)   # v2 -> v3 (active head)
NOW = datetime(2026, 9, 1, tzinfo=UTC)


def _rec(rid, content, *, created_at, superseded_by=None, superseded_at=None,
         invalid_at=None, dormant_at=None, content_types=None):
    """One long-pinned owned revision. ``dormant_at`` in the past = dormant."""
    return MemoryRecord(
        id=rid, content=content, tier_mode=TierMode.PINNED_LONG,
        created_at=created_at, superseded_by=superseded_by,
        superseded_at=superseded_at, invalid_at=invalid_at,
        dormant_at=dormant_at,
        content_types=content_types or ['observation'],
    )


class _FakeStore:
    """Minimal store surface as_of uses: get(id) + reverse superseded_by +
    list_records (the search_memory candidate scan resolve_history runs)."""

    def __init__(self, records):
        self._by_id = {r.id: r for r in records}

    def get(self, rid):
        return self._by_id.get(rid)

    def predecessors_of(self, rid):
        return [r for r in self._by_id.values() if r.superseded_by == rid]

    def list_records(self, *, include_inactive=False):
        recs = list(self._by_id.values())
        if include_inactive:
            return recs
        return [
            r for r in recs
            if r.is_current and r.attention_state(NOW) is not Attention.DORMANT
        ]


@pytest.fixture
def thread():
    v1 = _rec(mem_ref('v1'), 'alpha release', created_at=T0, superseded_by=mem_ref('v2'), superseded_at=T1)
    v2 = _rec(mem_ref('v2'), 'beta release', created_at=T1, superseded_by=mem_ref('v3'), superseded_at=T2)
    v3 = _rec(mem_ref('v3'), 'stable release', created_at=T2)
    return _FakeStore([v1, v2, v3])


def test_walk_chain_newest_to_oldest(thread):
    assert [r.id for r in walk_chain(thread, thread.get(mem_ref('v3')))] == [mem_ref('v3'), mem_ref('v2'), mem_ref('v1')]


@pytest.mark.parametrize('at,expected', [
    (datetime(2025, 6, 1, tzinfo=UTC), None),   # before the thread existed -> drop
    (T0, mem_ref('v1')),                                  # birth boundary is inclusive
    (datetime(2026, 2, 1, tzinfo=UTC), mem_ref('v1')),
    (T1, mem_ref('v2')),                                  # supersession instant -> new version
    (datetime(2026, 4, 1, tzinfo=UTC), mem_ref('v2')),
    (T2, mem_ref('v3')),
    (NOW, mem_ref('v3')),
])
def test_version_at_per_t(thread, at, expected):
    got = version_at(walk_chain(thread, thread.get(mem_ref('v3'))), at)
    assert (got.id if got else None) == expected


def test_apply_as_of_keeps_head_at_now(thread):
    items = [{'memory_id': mem_ref('v3'), 'text': 'stable release', 'content': 'stable release',
              'attention': 'active', 'score': 0.9}]
    out, sub, drop, _ = apply_as_of(items, NOW, thread)
    assert (sub, drop) == (0, 0)
    assert out[0]['memory_id'] == mem_ref('v3') and out[0]['text'] == 'stable release'


def test_apply_as_of_keeps_a_dormant_record():
    """Dormancy is "outside the working set", never "excluded from reads".

    The retired model had a third attention state that recall could filter
    out; the successor has no such filter, and a time-travel read that
    silently dropped dormant history would be answering a different question
    than the one asked.
    """
    dormant = _rec(
        mem_ref('dormant'),
        'a dormant durable observation',
        created_at=T0,
        dormant_at=T1,
    )
    assert dormant.attention_state(NOW) is Attention.DORMANT
    store = _FakeStore([dormant])
    items = [{
        'memory_id': dormant.id,
        'text': dormant.content,
        'attention': 'dormant',
        'score': 0.9,
    }]

    out, _sub, dropped, _exp = apply_as_of(items, NOW, store)

    assert [item['memory_id'] for item in out] == [dormant.id]
    assert dropped == 0


def test_apply_as_of_substitutes_predecessor(thread):
    items = [{
        'memory_id': mem_ref('v3'),
        'text': 'stable release',
        'content': 'stable release',
        'attention': 'active',
        'origin': 'imported',
        'standing': 'unknown',
        'governance': 'mirrored',
        'score': 0.9,
    }]
    at = datetime(2026, 4, 1, tzinfo=UTC)
    out, sub, drop, _ = apply_as_of(items, at, thread, now=at)
    assert (sub, drop) == (1, 0)
    assert out[0]['memory_id'] == mem_ref('v2')
    assert out[0]['text'] == 'beta release' and out[0]['content'] == 'beta release'
    assert out[0]['score'] == 0.9                 # inherits the head's slot/score
    assert out[0]['attention'] == 'active'
    assert out[0]['origin'] == 'authored'
    assert out[0]['standing'] == 'provisional'
    assert out[0]['governance'] == 'owned'
    assert 'authority' not in out[0]
    assert out[0]['current'] is False


def test_apply_as_of_drops_before_thread(thread):
    items = [{'memory_id': mem_ref('v3'), 'text': 'stable release', 'score': 0.9}]
    out, sub, drop, _ = apply_as_of(items, datetime(2025, 1, 1, tzinfo=UTC), thread)
    assert (sub, drop) == (0, 1) and out == []


def test_apply_as_of_passthrough_corpus(thread):
    items = [{'text': 'a doc', 'source_path': 'x.md', 'score': 0.8}]   # no memory_id
    out, sub, drop, _ = apply_as_of(items, datetime(2026, 4, 1, tzinfo=UTC), thread)
    assert (sub, drop) == (0, 0) and out == items


def test_apply_as_of_drops_unloadable_memory_row(thread):
    # Fail-closed: a memory row whose id can't be loaded can't be time-bounded,
    # so it must NOT surface as the belief at T (this is the pending/current
    # overlay row that would otherwise contaminate a historical read).
    items = [{'memory_id': 'ghost', 'text': '?', 'score': 0.5}]
    out, sub, drop, _ = apply_as_of(items, datetime(2026, 4, 1, tzinfo=UTC), thread)
    assert (sub, drop) == (0, 1) and out == []


def test_apply_as_of_resolves_from_mid_chain_member(thread):
    # The timeline returns superseded members directly; as_of must still climb
    # to the head and resolve the version current at T.
    items = [{'memory_id': mem_ref('v2'), 'text': 'beta release', 'score': 0.5}]
    out, sub, drop, _ = apply_as_of(items, NOW, thread)   # now -> head v3
    assert (sub, drop) == (1, 0)
    assert out[0]['memory_id'] == mem_ref('v3') and out[0]['text'] == 'stable release'


def test_apply_as_of_dedups_same_thread(thread):
    # Two members of one thread collapse to a single at-T row in the first slot.
    items = [
        {'memory_id': mem_ref('v3'), 'text': 'stable release', 'score': 0.9},
        {'memory_id': mem_ref('v2'), 'text': 'beta release', 'score': 0.4},
    ]
    out, sub, drop, _ = apply_as_of(items, datetime(2026, 4, 1, tzinfo=UTC), thread)
    assert len(out) == 1
    assert out[0]['memory_id'] == mem_ref('v2')         # at-T version, in the head's slot
    assert (sub, drop) == (1, 1)               # head substituted; the dup dropped


def test_apply_as_of_expands_merge_into_co_valid_set():
    # A winner that merged two memories which COEXISTED before the merge: at a T
    # before the merge both were active and believed, so as_of expands the
    # winner's slot into both (cardinality-preserving), each inheriting its rank.
    jan, feb, mar = (datetime(2026, m, 1, tzinfo=UTC) for m in (1, 2, 3))
    m1 = _rec(mem_ref('m1'), 'cache for reads', created_at=jan, superseded_by=mem_ref('w'), superseded_at=mar)
    m2 = _rec(mem_ref('m2'), 'cache for writes', created_at=feb, superseded_by=mem_ref('w'), superseded_at=mar)
    w = _rec(mem_ref('w'), 'cache for reads and writes', created_at=mar)
    store = _FakeStore([m1, m2, w])
    item = {'memory_id': mem_ref('w'), 'text': 'cache for reads and writes', 'score': 0.9}
    out, sub, drop, exp = apply_as_of([item], feb, store)   # feb: m1 & m2 both active
    assert (sub, drop, exp) == (1, 0, 1)            # one slot substituted + one expansion
    assert {r['memory_id'] for r in out} == {mem_ref('m1'), mem_ref('m2')}
    assert all(r['score'] == 0.9 for r in out)      # both inherit the winner's rank


def test_convergence_flattens_and_co_valid_pick_is_deterministic(caplog):
    # Content-addressed collapse: v1 and v1b both superseded into v3 with
    # OVERLAPPING validity (both born T0). walk_chain flattens the convergence;
    # at a T in the overlap both are co-valid -> deterministic pick + warning
    # (never a crash, never a wrong drop). The two TIE on created_at, so
    # versions_at's sort key `(created_at, id)` with `reverse=True` falls to
    # the secondary `.id` key and the greater reference wins. Identities are
    # digests, so the expected winner is computed from the same rule rather
    # than assumed from the fixture labels -- which still pins the tie-break:
    # a flipped sort would return the lesser reference, and a dropped
    # secondary key would make the pick depend on walk_chain's traversal
    # order instead of being deterministic.
    v1 = _rec(mem_ref('v1'), 'alpha release', created_at=T0, superseded_by=mem_ref('v3'), superseded_at=T1)
    v1b = _rec(mem_ref('v1b'), 'alpha hotfix', created_at=T0, superseded_by=mem_ref('v3'), superseded_at=T2)
    v3 = _rec(mem_ref('v3'), 'stable release', created_at=T2)
    store = _FakeStore([v1, v1b, v3])
    assert {r.id for r in walk_chain(store, v3)} == {mem_ref('v3'), mem_ref('v1'), mem_ref('v1b')}
    with caplog.at_level(logging.WARNING, logger='daecore.memory.as_of'):
        got = version_at(walk_chain(store, v3), datetime(2026, 2, 1, tzinfo=UTC))
    greater, lesser = sorted((v1.id, v1b.id), reverse=True)
    assert got.id == greater
    assert got.id != lesser
    # The pick must not depend on the order walk_chain happened to yield.
    with caplog.at_level(logging.WARNING, logger='daecore.memory.as_of'):
        reordered = version_at(
            list(reversed(list(walk_chain(store, v3)))),
            datetime(2026, 2, 1, tzinfo=UTC),
        )
    assert reordered.id == greater
    assert any('co-valid' in r.message for r in caplog.records)


def test_non_nested_convergence_returns_the_branch_valid_at_t():
    # Reviewer's case: pb valid [Jan,Mar), pa valid [May,Jun), both -> n. At Feb
    # only pb was valid; must NOT drop (the old global-latest pick dropped it).
    jan, mar, may, jun = (datetime(2026, m, 1, tzinfo=UTC) for m in (1, 3, 5, 6))
    pb = _rec(mem_ref('pb'), 'B', created_at=jan, superseded_by=mem_ref('n'), superseded_at=mar)
    pa = _rec(mem_ref('pa'), 'A', created_at=may, superseded_by=mem_ref('n'), superseded_at=jun)
    n = _rec(mem_ref('n'), 'N', created_at=jun)
    store = _FakeStore([pb, pa, n])
    got = version_at(walk_chain(store, n), datetime(2026, 2, 1, tzinfo=UTC))
    assert got is not None and got.id == mem_ref('pb')


def test_retire_without_replacement_drops_after_invalid_at():
    # A head retired with no successor (superseded_at None, invalid_at set) is
    # current until invalid_at, then dropped.
    retired = _rec(mem_ref('r'), 'gone', created_at=T0, invalid_at=T2)
    store = _FakeStore([retired])
    chain = walk_chain(store, retired)
    assert version_at(chain, T1).id == mem_ref('r')           # before invalid_at
    assert version_at(chain, NOW) is None            # at/after invalid_at -> drop


def test_parse_as_of_accepts_iso():
    assert parse_as_of('2026-03-01') == datetime(2026, 3, 1, tzinfo=UTC)
    assert parse_as_of('2026-03-01T12:00:00Z') == datetime(2026, 3, 1, 12, tzinfo=UTC)
    assert parse_as_of('2026-03-01T12:00:00').tzinfo is not None   # naive -> UTC


@pytest.mark.parametrize('bad', ['', '   ', 'yesterday', 'not-a-date', '2026-13-99'])
def test_parse_as_of_fail_closed(bad):
    with pytest.raises(ValueError, match='as_of'):
        parse_as_of(bad)


def test_resolve_history_recovers_superseded_predecessor_behind_active_noise():
    # Adversarial: a SUPERSEDED predecessor with WEAK query overlap, buried behind
    # 60 ACTIVE records with STRONG overlap that outrank it. The SUPERSEDED-state
    # filter runs AFTER scoring, so a fetch pre-capped by `limit` (or any fixed
    # widened window < 60) never sees the predecessor — it ranks ~61st while the
    # active records (never admitted) fill the window. resolve_history must scan
    # the FULL ranked set and bound the ADMITTED set, not the raw fetch.
    # Relevance-only — no facet gate.
    from daecore.memory.as_of import resolve_history

    q = 'widget alpha beta gamma delta'
    pdec = _rec(mem_ref('pdec'), 'widget note', created_at=T0, content_types=['decision'],
                superseded_by=mem_ref('head_dec'), superseded_at=T2)            # weak overlap, SUPERSEDED
    head_dec = _rec(mem_ref('head_dec'), 'unrelated current text', created_at=T2,
                    content_types=['decision'])
    noise = [
        _rec(mem_ref(f'n{i}'), 'widget alpha beta gamma delta extra', created_at=T0,
             content_types=['observation'])  # strong, current
        for i in range(60)
    ]
    store = _FakeStore([pdec, head_dec, *noise])

    # At T1 the predecessor is current ([T0, T2)); its head is not yet born.
    out, _sub, _drop, _exp = resolve_history(
        [], q, datetime(2026, 4, 1, tzinfo=UTC), store, limit=10,
    )
    recovered = next(r for r in out if r.get('memory_id') == mem_ref('pdec'))
    assert recovered['origin'] == 'authored'
    assert recovered['standing'] == 'provisional'
    assert recovered['governance'] == 'owned'
    assert recovered['content_types'] == ['decision']
    assert 'authority' not in recovered


def test_resolve_history_recovers_a_dormant_predecessor():
    """A phrase that lives only in a retired, dormant version is still history.

    The retired attention filter is gone, so admission here is relevance and
    closed-revision only: a dormant predecessor is exactly the version a
    time-travel read exists to recover.
    """
    from daecore.memory.as_of import resolve_history

    predecessor = _rec(
        mem_ref('dormant-predecessor'),
        'retired-only historical phrase',
        created_at=T0,
        dormant_at=T1,
        superseded_by=mem_ref('head'),
        superseded_at=T2,
    )
    head = _rec(mem_ref('head'), 'current unrelated phrase', created_at=T2)
    store = _FakeStore([predecessor, head])
    at = datetime(2026, 4, 1, tzinfo=UTC)

    recovered, *_ = resolve_history(
        [], 'retired-only historical phrase', at, store,
    )

    assert [item['memory_id'] for item in recovered] == [predecessor.id]
