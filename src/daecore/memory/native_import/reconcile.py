"""Reconciliation of imported native records against live sources."""
from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from daecore.memory.canonical.mirror_evidence import MirrorObservation, observe_mirror_presence
from daecore.memory.native_import.contracts import (
    NativeImportReport,
    NativeMemorySource,
    NativeReconciliation,
)
from daecore.memory.records.contracts import ANNOTATIONS_KEY, MemoryEventType
from daecore.memory.records.schema import (
    MemoryEvent,
    MemoryRecord,
)
from daecore.memory.store import MemoryStore


def _new_reconciliation(config: Any) -> NativeReconciliation:
    live_reindex = getattr(config, 'live_reindex', None)
    quiet_ms = int(getattr(live_reindex, 'quiet_window_ms', 10_000))
    return NativeReconciliation(
        epoch_id=f'native-sync:{uuid.uuid4().hex}',
        observed_at=datetime.now(tz=UTC),
        minimum_epoch_separation=timedelta(milliseconds=max(0, quiet_ms)),
    )


def _path_identity(path: str | Path) -> str:
    from daecore.workspace.identity import normalize_root, root_key

    return root_key(normalize_root(path))


def _reconcile_native_records(
    store: MemoryStore,
    sources: tuple[NativeMemorySource, ...],
    seen_record_ids: set[str],
    blocked_source_paths: set[Path],
    report: NativeImportReport,
    *,
    reconciliation: NativeReconciliation,
    source_id: str,
    reproject_unchanged: bool,
) -> int:
    """Apply fail-open per-record mirror evidence in one store transaction."""

    from daecore.memory.records.validation import validate_record

    if not sources:
        return 0
    source = sources[0]
    if any(item.consent_key != source.consent_key for item in sources[1:]):
        raise ValueError('native reconciliation sources must share one consent key')
    positive_paths = {
        _path_identity(path) for path in reconciliation.positive_removed_paths
    }
    blocked_roots = tuple(
        _path_identity(path).rstrip('/') for path in blocked_source_paths
    )
    report.transient_unavailable_sources += sum(
        not item.withdrawal_authoritative and item.absence is None for item in sources
    )
    changed_records: list[MemoryRecord] = []
    withdrawal_events: list[MemoryEvent] = []
    state_updates: dict[str, Any | None] = {}
    with store._locked():
        records = store._database.read_records()
        prior_states = store._database.read_mirror_presence_states()
        for record in records.values():
            if not _record_belongs_to_native_source(record, source):
                continue
            metadata = record.metadata or {}
            if metadata.get('_daecore_source_id') != source_id:
                raise ValueError('stored native records belong to a different source identity')
            source_path = metadata.get('_daecore_source_path')
            route = _route_for_record(source_path, sources)
            if route is None:
                continue
            present = record.id in seen_record_ids
            source_identity = (
                _path_identity(str(source_path)) if source_path else None
            )
            source_blocked = bool(
                source_identity
                and any(
                    source_identity == root
                    or source_identity.startswith(root + '/')
                    for root in blocked_roots
                )
            )
            readable = bool(
                present
                or (
                    route.withdrawal_authoritative
                    and source_identity
                    and not source_blocked
                )
            )
            positive_removal = bool(
                readable
                and not present
                and source_identity
                and (
                    source_identity in positive_paths
                    or (route.absence is not None and route.absence.expired)
                )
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
                report.pending_removal_sources.add(route.path)
                if reproject_unchanged:
                    # Reconnect must also restore records retained by the
                    # missing-file grace period, which parsing never visits.
                    store._database.enqueue_projection(record.id)
            if not should_withdraw or not record.is_current:
                continue
            record.invalid_at = reconciliation.observed_at
            record.updated_at = reconciliation.observed_at
            # Its notes described words the source no longer holds.
            record.metadata.pop(ANNOTATIONS_KEY, None)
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
            store._database.commit_mirror_reconciliation(
                records=changed_records,
                events=withdrawal_events,
                states=state_updates,
            )
    report.records_withdrawn += len(changed_records)
    return sum(
        record.is_current and _record_belongs_to_native_source(record, source)
        for record in records.values()
    )


def _route_for_record(
    source_path: object,
    sources: tuple[NativeMemorySource, ...],
) -> NativeMemorySource | None:
    """Find the scanned physical root that owns one mirrored record."""
    if not isinstance(source_path, str) or not source_path:
        return None
    matches = [
        source
        for source in sources
        if _path_within_or_equal(source_path, source.path)
        or (source.absence is not None and source.absence.root
            and _path_within_or_equal(source_path, source.absence.root))
    ]
    if not matches:
        return None
    return max(matches, key=lambda source: len(_path_identity(source.path)))


def _record_belongs_to_native_source(
    record: MemoryRecord,
    source: NativeMemorySource,
) -> bool:
    metadata = record.metadata or {}
    return metadata.get('_daecore_source_consent_key') == source.consent_key


def _path_within_or_equal(path: str | Path, root: str | Path) -> bool:
    path_text = _path_identity(path)
    root_text = _path_identity(root)
    return path_text == root_text or path_text.startswith(root_text + '/')
