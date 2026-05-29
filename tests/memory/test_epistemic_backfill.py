"""Backfill re-stamps mislabeled agent writes; leaves genuine imports alone."""
from __future__ import annotations

from daecore.memory.epistemic_backfill import backfill_agent_authored
from daecore.memory.schema import MemoryEventType
from daecore.memory.store import MemoryStore


def test_backfill_restamps_only_mislabeled_agent_writes(tmp_path) -> None:
    store = MemoryStore(tmp_path)
    # Pre-2a agent write: stamped source, no explicit class, no provenance —
    # persisted null, reads back via the fail-closed catch-all (derived_synthesis).
    buggy = store.remember('pre-2a agent memory', _stamped_source='claude-code')
    # Genuine native import: imported origin + explicit class + provenance key.
    genuine = store.remember(
        'native imported memory',
        source='native',
        source_origin='imported',
        epistemic_class='imported',
        metadata={'_daecore_provenance': 'imported:claude-project'},
    )
    # Already-correct post-2a agent write.
    correct = store.remember(
        'post-2a agent memory',
        _stamped_source='claude-code',
        epistemic_class='agent_authored',
    )

    # Pre-backfill the buggy record reads as the provenance catch-all default
    # (derived_synthesis, fail-closed). The backfill matches stamped records
    # sitting at a fallback class (derived_synthesis / imported), never an
    # explicitly-assigned class.
    assert store.get(buggy.id).epistemic_class == 'derived_synthesis'

    dry = backfill_agent_authored(store, apply=False)
    assert dry['rebackfilled'] == 1
    assert dry['applied'] is False
    assert store.get(buggy.id).epistemic_class == 'derived_synthesis'  # dry run mutates nothing

    res = backfill_agent_authored(store, apply=True)
    assert res['rebackfilled'] == 1
    assert store.get(buggy.id).epistemic_class == 'agent_authored'
    assert store.get(genuine.id).epistemic_class == 'imported'        # import untouched
    assert store.get(correct.id).epistemic_class == 'agent_authored'  # already correct
    # The trust-pedigree rewrite is audited.
    assert any(
        e.record_id == buggy.id
        and e.event_type == MemoryEventType.EPISTEMIC_RECLASSIFIED
        for e in store.list_events()
    )

    again = backfill_agent_authored(store, apply=True)
    assert again['rebackfilled'] == 0  # idempotent


def test_backfill_never_downgrades_explicit_high_trust_class(tmp_path) -> None:
    """A stamped record with an explicit non-fallback class is never rewritten.

    The predicate matches only fallback classes (derived_synthesis / imported),
    so an explicitly-classified high-trust stamped record keeps its pedigree —
    the migration must not downgrade a real user_confirmed/canonical write to
    agent_authored.
    """
    store = MemoryStore(tmp_path)
    explicit = store.remember(
        'stamped but explicitly user-confirmed',
        _stamped_source='claude-code',
        epistemic_class='user_confirmed',
    )
    assert store.get(explicit.id).epistemic_class == 'user_confirmed'

    res = backfill_agent_authored(store, apply=True)
    assert res['rebackfilled'] == 0
    assert store.get(explicit.id).epistemic_class == 'user_confirmed'


def test_backfill_restamps_baked_imported_fallback(tmp_path) -> None:
    """A stamped record baked to the pre-fail-closed catch-all (imported) is still
    re-stamped: imported is a fallback value, and only native imports
    (source_origin='imported' + provenance) legitimately carry it."""
    store = MemoryStore(tmp_path)
    baked = store.remember(
        'pre-2b agent write baked to the old catch-all',
        _stamped_source='claude-code',
        epistemic_class='imported',
    )
    assert store.get(baked.id).epistemic_class == 'imported'

    res = backfill_agent_authored(store, apply=True)
    assert res['rebackfilled'] == 1
    assert store.get(baked.id).epistemic_class == 'agent_authored'
