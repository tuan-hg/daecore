"""Only `owned` memory fades; a mirror's liveness belongs to its source.

`coordinate-system.md` §3.4 scopes both `→ dormant` edges to `owned` governance.
A `mirrored` record (declared / discovered / imported) mirrors an external
source, so elapsed time since the last recall says nothing about whether it is
still true — the source being present is what makes it live. Fading one would
drop a still-present source file out of the working set, a failure a corpus row
cannot have because corpus rows carry no strength at all.

The two producers must agree: filtering the decay sweep but not budget eviction
would let compaction reintroduce exactly the state decay stopped creating.
"""
from __future__ import annotations

import types
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta

from daecore.memory import (
    Attention,
    MemoryRecord,
    MemoryStore,
    MemoryTier,
    apply_decay,
)
from daecore.memory.budget import memory_budget_report
from daecore.memory.coordinates import Governance, Origin, governance
from daecore.memory.decay import current_strength, fades

NOW = datetime(2026, 7, 27, tzinfo=UTC)
ANCIENT = NOW - timedelta(days=400)


@contextmanager
def _store(root, **kwargs):
    store = MemoryStore(types.SimpleNamespace(repo_root=root), **kwargs)
    try:
        yield store
    finally:
        store.close()


def _owned(store, content, *, now=ANCIENT):
    return store.remember(content, tier=MemoryTier.SHORT, now=now)


def _mirrored(store, content, *, now=ANCIENT):
    return store.remember(
        content,
        tier=MemoryTier.SHORT,
        producer_kind='native_import',
        producer_id='claude-code',
        now=now,
    )


def test_fades_predicate_follows_governance_not_origin_spelling():
    for origin in Origin:
        expected = governance(origin) is not Governance.MIRRORED
        record = types.SimpleNamespace(origin=origin)
        assert fades(record) is expected, origin
    # Pin the split explicitly so a governance remap cannot silently pass.
    assert not fades(types.SimpleNamespace(origin=Origin.IMPORTED))
    assert not fades(types.SimpleNamespace(origin=Origin.DECLARED))
    assert not fades(types.SimpleNamespace(origin=Origin.DISCOVERED))
    assert fades(types.SimpleNamespace(origin=Origin.AUTHORED))
    assert fades(types.SimpleNamespace(origin=Origin.DERIVED))


def test_decay_demotes_owned_but_never_a_mirror(tmp_path) -> None:
    """The regression that trapped 307 imported records in `dormant`."""
    with _store(tmp_path) as store:
        owned = _owned(store, 'Owned note nobody has recalled in a year.')
        mirror = _mirrored(store, 'Imported note nobody has recalled in a year.')

        apply_decay(store, now=NOW, apply=True)

        assert store.get(owned.id).attention is Attention.DORMANT
        after = store.get(mirror.id)
        assert after.attention is not Attention.DORMANT
        assert after.strength == mirror.strength, (
            'a mirror must not lose strength either — decay has no purchase on '
            'a record whose truth lives in an external source'
        )


def test_decay_dry_run_does_not_count_mirrors_as_decayable(tmp_path) -> None:
    """The advisory count must match what an apply would actually do."""
    with _store(tmp_path) as store:
        _mirrored(store, 'Imported note A.')
        _mirrored(store, 'Imported note B.')
        report = apply_decay(store, now=NOW, apply=False)
        assert report['decayed'] == 0

        _owned(store, 'Owned note.')
        assert apply_decay(store, now=NOW, apply=False)['decayed'] == 1


def test_budget_eviction_never_selects_a_mirror(tmp_path) -> None:
    """Compaction is the second dormancy producer and needs the same rule."""
    with _store(tmp_path) as store:
        mirrors = [_mirrored(store, f'Imported note {n}.') for n in range(4)]
        owned = _owned(store, 'Owned note that may be evicted.')

        report = memory_budget_report(
            store, working_caps={MemoryTier.SHORT: 1, MemoryTier.LONG: 10}, now=NOW,
        )
        chosen = {candidate['id'] for candidate in report['dormancy_candidates']}

        assert chosen.isdisjoint({m.id for m in mirrors}), (
            'mirrors are not Daecore\'s to evict'
        )
        assert owned.id in chosen
        # Mirrors still COUNT toward the working set — they do occupy it. The
        # cap is under-satisfied rather than satisfied by evicting a mirror.
        assert report['tiers']['short']['working_count'] == 5
        assert report['tiers']['short']['over_working_cap'] == 4
        assert report['tiers']['short']['evictable_working_count'] == 1
        assert report['tiers']['short']['protected_working_count'] == 4
        assert report['tiers']['short']['evictable_over_working_cap'] == 1
        assert report['tiers']['short']['protected_over_working_cap'] == 3
        assert len(chosen) == 1


# Each origin's own subtype vocabulary; `declared` takes none by contract.
_SUBTYPE_FOR = {
    Origin.IMPORTED: 'native_import',
    Origin.DECLARED: None,
    Origin.DISCOVERED: 'cascade',
    Origin.AUTHORED: 'agent',
}


def _bare(origin: Origin, *, strength: float) -> MemoryRecord:
    """A record built directly, so the test pins `current_strength` itself
    rather than whatever a store write happens to stamp."""
    return MemoryRecord(
        id=f'mem_{origin.value}',
        content='mirror content',
        tier=MemoryTier.SHORT,
        origin=origin,
        origin_subtype=_SUBTYPE_FOR[origin],
        strength=strength,
        created_at=ANCIENT,
        base_half_life_hours=24.0,
    )


def test_mirror_strength_does_not_decay_through_current_strength():
    """`fades` gated the decay sweep; every other reader still applied a half-life.

    The lexical fallback ranks on this value and activation writes it back to
    the record, so an untouched mirror's strength still collapsed toward zero
    through paths `apply_decay` never runs.
    """
    for origin in (Origin.IMPORTED, Origin.DECLARED, Origin.DISCOVERED):
        record = _bare(origin, strength=0.8)
        assert governance(record.origin) is Governance.MIRRORED
        assert not fades(record)
        assert current_strength(record, now=NOW) == 0.8, (
            f'{origin.value} is mirrored; its source owns liveness, not the clock'
        )


def test_owned_strength_still_decays():
    record = _bare(Origin.AUTHORED, strength=0.8)
    assert fades(record)
    assert current_strength(record, now=NOW) < 0.8
