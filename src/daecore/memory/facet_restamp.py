"""Permanent classifier re-stamping for store-owned memory records."""

from __future__ import annotations

import hashlib
import hmac
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from daecore import file_probe
from daecore.memory.records.coordinates import has_complete_facet_stamp
from daecore.time_utils import utc_now


@dataclass(frozen=True)
class FacetRestamp:
    """One record's fresh classifier evidence, in memory-owned vocabulary.

    The store interface is expressed in this value rather than an inference
    result type: re-stamping is a memory lifecycle operation, and the memory
    module must not depend on a classifier implementation type to describe
    what it persists.
    """

    record_id: str
    classified_content_sha256: str
    content_types: tuple[str, ...]
    posteriors: Mapping[str, float]
    classifier_version: str
    tau_version: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self, 'posteriors', MappingProxyType(dict(self.posteriors)),
        )
        if not self.record_id:
            raise ValueError('a facet re-stamp requires a record id')
        if (
            len(self.classified_content_sha256) != 64
            or any(c not in '0123456789abcdef' for c in self.classified_content_sha256)
        ):
            raise ValueError(
                f're-stamp for {self.record_id!r} has an invalid content digest'
            )
        if not self.content_types:
            raise ValueError(
                f're-stamp for {self.record_id!r} carries no content types'
            )
        if not self.classifier_version or not self.tau_version:
            raise ValueError(
                f're-stamp for {self.record_id!r} lacks classifier and '
                'threshold identities'
            )

    def matches_content(self, content: str | None) -> bool:
        current = hashlib.sha256((content or '').encode('utf-8')).hexdigest()
        return hmac.compare_digest(current, self.classified_content_sha256)


def restamp_from_stamps(record, stamps) -> FacetRestamp:
    """Normalize one classifier result into the memory-owned re-stamp value."""

    return FacetRestamp(
        record_id=record.id,
        classified_content_sha256=hashlib.sha256(
            (record.content or '').encode('utf-8')
        ).hexdigest(),
        content_types=tuple(stamps.content_types),
        posteriors=dict(stamps.posteriors),
        classifier_version=stamps.classifier_version,
        tau_version=stamps.tau_version,
    )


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

    import os

    from daecore._exclusive_lock import LockHeldError
    from daecore.memory.canonical.access_lock import store_access
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect
    from daecore.paths import home
    from daecore.work import WorkArea, WorkError

    require_operation_authority(Authority.RECOVERY_ARTIFACT, Effect.MUTATE)
    out = Path(out_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with store_access(home(), operation='reclassification backup'):
            with WorkArea.for_publication(home(), out).allocate('reclassify-backup', reason='backup publication finished') as work:
                work.payload.mkdir(mode=0o700)
                stamp = time.time_ns()
                filename = f'pre-restamp.{stamp}.store.enc'
                staged = work.payload / filename
                store.backup_to(staged)
                if not file_probe.path_is_file(staged) or staged.stat().st_size == 0:
                    raise OSError('the store produced no usable backup')
                if not file_probe.path_exists(out):
                    # The family only becomes visible after its complete first
                    # snapshot exists. Failed copies never create empty sets.
                    os.rename(work.payload, out)
                    return [out / filename]
                if file_probe.path_is_symlink(out) or getattr(out.lstat(), 'st_file_attributes', 0) & 0x400:
                    raise OSError('backup destination was replaced or linked')
                counter = 0
                while True:
                    destination = out / (filename if counter == 0 else f'pre-restamp.{stamp}-{counter}.store.enc')
                    try:
                        # All backup writers hold the store lease. Check names
                        # under that lease before the atomic rename, including
                        # on filesystems without hard-link support.
                        if file_probe.path_exists(destination, follow_symlinks=False):
                            counter += 1
                            continue
                        os.rename(staged, destination)
                        return [destination]
                    except FileExistsError:
                        counter += 1
    except (WorkError, LockHeldError) as exc:
        raise OSError(f'backup work could not be prepared: {exc}') from exc


def restamp_records(store, records, *, classifier=None, on_progress=None) -> int:
    """Reclassify records in one model batch and one atomic store transaction.

    A restamp rewrites classifier evidence only. Lifecycle deadlines and
    attention are orthogonal to semantic facets, so they are never touched.

    Classification runs here, outside the store's writer lock. The store then
    re-reads each authoritative record under that lock and commits every
    changed record with its ``RESTAMPED`` event and projection obligation in
    one transaction. The caller's offline fence keeps those classified bytes
    stable until this commit; a missing requested record refuses the batch.
    """

    records = list(records)
    if not records:
        return 0
    if classifier is None:
        from daecore.inference.roles import classifier as cc

        classifier = cc.load_default()
    if classifier is None:
        raise RuntimeError(
            'classifier unavailable; configure the classifier '
            'artifact before re-stamping'
        )

    total_records = len(records)
    precommit_progress = max(0, total_records - 1)

    def _classifier_progress(done_units: int, total_units: int) -> None:
        if on_progress is not None and total_units and precommit_progress:
            on_progress(min(
                precommit_progress,
                int(done_units / total_units * precommit_progress),
            ))

    stamps_list = classifier.classify_batch(
        [record.content or '' for record in records],
        on_progress=_classifier_progress,
    )
    changes = [
        restamp_from_stamps(record, stamps)
        for record, stamps in zip(records, stamps_list, strict=True)
    ]

    applied = store.apply_facet_restamps(changes, now=utc_now())
    if on_progress is not None:
        on_progress(total_records)
    return applied


__all__ = [
    'FacetRestamp',
    'backup_store',
    'needs_facet_restamp',
    'read_store_meta',
    'restamp_from_stamps',
    'restamp_records',
    'write_store_meta',
]
