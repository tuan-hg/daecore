"""Permanent classifier re-stamping for store-owned memory records."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from daecore.memory.schema import MemoryEventType, has_complete_facet_stamp
from daecore.time_utils import utc_now


def needs_facet_restamp(record) -> bool:
    """Return whether a record lacks a complete attributable classifier stamp."""

    return not has_complete_facet_stamp(
        record.content_types,
        record.facet_posteriors,
        record.classifier_version,
        record.tau_version,
    )


def read_store_meta(store) -> dict[str, Any]:
    """Read the classifier-version anchor from encrypted store metadata."""

    value = store.backend.get_meta('classifier_version')
    return {'classifier_version': value} if value is not None else {}


def write_store_meta(store, key: str, value: str) -> None:
    """Persist one store-wide metadata anchor."""

    store.backend.set_meta(key, value)


def backup_store(store, out_dir: str | Path) -> list[Path]:
    """Create one consistent encrypted snapshot before a bulk re-stamp."""

    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect

    require_operation_authority(Authority.RECOVERY_ARTIFACT, Effect.MUTATE)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # Nanosecond stamp plus an existence-checked counter: two backups taken
    # in quick succession must never silently overwrite the earlier snapshot.
    stamp = time.time_ns()
    destination = out / f'pre-restamp.{stamp}.store.enc'
    counter = 0
    while destination.exists():
        counter += 1
        destination = out / f'pre-restamp.{stamp}-{counter}.store.enc'
    store.backup_to(destination)
    return [destination]


def restamp_records(store, records, *, classifier=None, on_progress=None) -> int:
    """Reclassify records in one model batch and one atomic store patch."""

    from daecore.memory.coordinates import primary_content_type
    from daecore.memory.schema import (
        TIER_DEFAULT_HALF_LIFE_HOURS,
        MemoryTier,
        derive_facet_confidence,
        tier_for_content_types,
    )

    records = list(records)
    if not records:
        return 0
    if classifier is None:
        from daecore.inference import comprehension_classifier as cc

        classifier = cc.load_default()
    if classifier is None:
        raise RuntimeError(
            'comprehension classifier unavailable; configure the classifier '
            'artifact before re-stamping'
        )

    total_records = len(records)

    def _classifier_progress(done_units: int, total_units: int) -> None:
        if on_progress is not None and total_units:
            on_progress(min(total_records, int(done_units / total_units * total_records)))

    stamps_list = classifier.classify_batch(
        [record.content or '' for record in records],
        on_progress=_classifier_progress,
    )
    stamps_by_id = {
        record.id: stamps
        for record, stamps in zip(records, stamps_list, strict=True)
    }

    def _apply(fresh) -> None:
        stamps = stamps_by_id.get(fresh.id)
        if stamps is None:  # pragma: no cover - match predicate prevents it
            return
        strongest = max(stamps.posteriors.values(), default=0.0)
        if fresh.classifier_version is None and not fresh.declared_types:
            fresh.declared_types = list(fresh.content_types)
        else:
            fresh.declared_types = list(fresh.declared_types or [])
        fresh.content_types = list(stamps.content_types)
        fresh.facet_posteriors = dict(stamps.posteriors)
        fresh.classifier_version = stamps.classifier_version
        fresh.tau_version = stamps.tau_version
        fresh.facet_confidence = derive_facet_confidence(
            fresh.content_types,
            fresh.facet_posteriors,
            fresh.classifier_version,
            fresh.tau_version,
        )
        fresh.content_type = primary_content_type(fresh.content_types)
        fresh.tier = tier_for_content_types(fresh.content_types)
        fresh.base_half_life_hours = max(
            TIER_DEFAULT_HALF_LIFE_HOURS[MemoryTier.SHORT],
            strongest * TIER_DEFAULT_HALF_LIFE_HOURS[MemoryTier.LONG],
        )

    store.patch_matching_under_lock(
        match=lambda record: record.id in stamps_by_id,
        patch=_apply,
        apply=True,
        event_type=MemoryEventType.RESTAMPED,
        reason='classifier re-stamp',
        now=utc_now(),
    )
    if on_progress is not None:
        on_progress(total_records)
    return total_records


__all__ = [
    'backup_store',
    'needs_facet_restamp',
    'read_store_meta',
    'restamp_records',
    'write_store_meta',
]
