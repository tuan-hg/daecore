"""One-shot idempotent backfill: re-stamp mislabeled agent-authored records.

Before the write path stamped ``epistemic_class``, every ``daecore_remember``
write persisted a null class and read back through the provenance catch-all, so
its trust pedigree was wrong. Such a record is identified as ``source_origin ==
'stamped'`` (the daecore_remember marker) whose class is a *fallback* value —
``derived_synthesis`` (the current catch-all) or ``imported`` (the
pre-fail-closed catch-all, which can be baked on disk for a record re-serialised
in that window) — with no ``_daecore_provenance`` key.

Matching only the fallback classes (rather than "anything that is not
``agent_authored``") is deliberate: a stamped record carrying an *explicit*
high-trust class (``canonical``, ``confirmed``, ``observed_runtime``, …)
must never be downgraded to ``agent_authored``. No current write path produces
such a record — the ``remember`` tool has no class parameter and always stamps
``agent_authored`` — but this migration mutates trust metadata, so it stays
conservative against future paths and hand-edited / imported stores. Matching the
post-deserialisation value (not raw ``None``) also catches legacy records already
baked to the fallback by a prior load→save cycle, which a raw-null check misses.

Genuine imports use ``source_origin == 'imported'`` and always carry a provenance
value, so they are never touched — either signal alone excludes them.
"""
from __future__ import annotations

from daecore.memory.coordinates import EpistemicClass
from daecore.memory.schema import MemoryEventType
from daecore.time_utils import utc_now

# Classes the provenance catch-all has ever assigned to an unclassified record.
# A stamped record sitting at one of these fell through the default; any other
# class was assigned explicitly and must not be rewritten.
_FALLBACK_CLASSES = frozenset({
    EpistemicClass.DERIVED_SYNTHESIS.value,
    EpistemicClass.IMPORTED.value,
})


def backfill_agent_authored(store, *, apply: bool = False) -> dict:
    """Re-stamp mislabeled agent writes as ``agent_authored``.

    Idempotent: a re-run finds nothing because rewritten records read back as
    ``agent_authored`` (not a fallback class). Returns ``{scanned, rebackfilled,
    applied}``. ``apply=False`` (default) is a dry run that counts without
    mutating.
    """
    def _match(rec):
        return (
            rec.source_origin == 'stamped'
            and rec.epistemic_class in _FALLBACK_CLASSES
            and not (rec.metadata or {}).get('_daecore_provenance')
        )

    def _patch(rec):
        rec.epistemic_class = EpistemicClass.AGENT_AUTHORED.value

    # Patch atomically under the store lock: re-reads candidates inside the
    # lock and changes only epistemic_class + updated_at, so a concurrent daemon
    # update to a candidate (activation, metadata, state) between scan and write
    # is never clobbered. Each rewrite emits an EPISTEMIC_RECLASSIFIED audit
    # event.
    result = store.patch_matching_under_lock(
        match=_match,
        patch=_patch,
        apply=apply,
        event_type=MemoryEventType.EPISTEMIC_RECLASSIFIED,
        reason='epistemic backfill: fallback class -> agent_authored',
        now=utc_now(),
    )
    return {
        'scanned': result['scanned'],
        'rebackfilled': result['matched'],
        'applied': result['applied'],
    }


__all__ = ['backfill_agent_authored']
