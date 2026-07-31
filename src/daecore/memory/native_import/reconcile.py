"""Reconciliation of imported native records against live sources.

Module of the :mod:`daecore.memory.native_import` package. The facade
re-exports every function defined here, and bodies resolve the patched
collaborator seams back through ``daecore.memory.native_import`` at call
time, so patches applied to the facade keep intercepting.
"""
from __future__ import annotations

import os
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

from daecore.memory.mirror_reconcile import MirrorObservation, observe_mirror_presence
from daecore.memory.schema import MemoryEvent, MemoryEventType, MemoryRecord
from daecore.memory.store import MemoryStore

if TYPE_CHECKING:
    from daecore.memory.native_import import (
        NativeImportReport,
        NativeMemorySource,
        NativeReconciliation,
    )


def _new_reconciliation(config: Any) -> NativeReconciliation:
    import daecore.memory.native_import as _pkg
    live_reindex = getattr(config, 'live_reindex', None)
    quiet_ms = int(getattr(live_reindex, 'quiet_window_ms', 10_000))
    return _pkg.NativeReconciliation(
        epoch_id=f'native-sync:{uuid.uuid4().hex}',
        observed_at=datetime.now(tz=UTC),
        minimum_epoch_separation=timedelta(milliseconds=max(0, quiet_ms)),
    )


def _path_identity(path: str | Path) -> str:
    return os.path.normcase(str(Path(path).resolve(strict=False)))


def _reconcile_native_records(
    store: MemoryStore,
    source: NativeMemorySource,
    seen_record_ids: set[str],
    report: NativeImportReport,
    *,
    reconciliation: NativeReconciliation,
    readable: bool,
) -> None:
    """Apply fail-open per-record mirror evidence in one store transaction."""

    from daecore.memory.validation import validate_record

    positive_paths = {
        _path_identity(path) for path in reconciliation.positive_removed_paths
    }
    if not readable:
        report.transient_unavailable_sources += 1
    changed_records: list[MemoryRecord] = []
    withdrawal_events: list[MemoryEvent] = []
    state_updates: dict[str, Any | None] = {}
    with store._locked():
        records = store._backend._read_records()
        prior_states = store._backend.read_mirror_presence_states()
        for record in records.values():
            if not _record_belongs_to_native_source(record, source):
                continue
            metadata = record.metadata or {}
            source_path = metadata.get('_daecore_source_path')
            present = record.id in seen_record_ids
            positive_removal = bool(
                readable
                and not present
                and source_path
                and _path_identity(str(source_path)) in positive_paths
            )
            state = observe_mirror_presence(
                prior_states.get(record.id),
                MirrorObservation(
                    epoch_id=reconciliation.epoch_id,
                    observed_at=reconciliation.observed_at,
                    readable=readable,
                    record_present=present if readable else None,
                    positive_record_removal=positive_removal,
                ),
                minimum_epoch_separation=reconciliation.minimum_epoch_separation,
            )
            state_updates[record.id] = None if present else state
            should_withdraw = state.disposition in {
                'withdraw_positive_removal',
                'withdraw_confirmed_missing',
            }
            if (
                state.disposition == 'retain_pending_confirmation'
                and record.is_current
                and not present
            ):
                report.records_pending_removal += 1
            if not should_withdraw or not record.is_current:
                continue
            record.invalid_at = reconciliation.observed_at
            record.updated_at = reconciliation.observed_at
            validate_record(record)
            changed_records.append(record)
            withdrawal_events.append(MemoryEvent(
                record_id=record.id,
                event_type=MemoryEventType.SOURCE_WITHDRAWN,
                created_at=reconciliation.observed_at,
                reason='native external memory source record withdrawn',
                metadata={
                    'source_path': source_path,
                    'source_consent_key': source.consent_key,
                    'provenance': source.provenance,
                    'reconciliation_epoch_id': reconciliation.epoch_id,
                    'evidence': (
                        'positive_record_removal'
                        if positive_removal
                        else 'two_readable_epochs'
                    ),
                },
            ))
        if state_updates or changed_records:
            store._backend.commit_mirror_reconciliation(
                records=changed_records,
                events=withdrawal_events,
                states=state_updates,
            )
    report.records_withdrawn += len(changed_records)


def _record_belongs_to_native_source(
    record: MemoryRecord,
    source: NativeMemorySource,
) -> bool:
    metadata = record.metadata or {}
    if metadata.get('_daecore_source_consent_key') == source.consent_key:
        return True
    if metadata.get('_daecore_source_uid') == source.consent_key:
        return True
    if metadata.get('_daecore_provenance') != source.provenance:
        return False
    source_path = metadata.get('_daecore_source_path')
    return bool(source_path and _path_within_or_equal(source_path, source.path))


def _path_within_or_equal(path: str | Path, root: str | Path) -> bool:
    path_text = os.path.normcase(os.path.abspath(os.fspath(path)))
    root_text = os.path.normcase(os.path.abspath(os.fspath(root)))
    return path_text == root_text or path_text.startswith(root_text + os.sep)
