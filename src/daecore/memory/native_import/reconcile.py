"""Reconciliation of imported native records against live sources."""
from __future__ import annotations

import uuid
from datetime import timedelta
from pathlib import Path
from typing import Any

from daecore import file_probe
from daecore.memory.canonical.mirror_evidence import MirrorObservation, observe_mirror_presence
from daecore.memory.native_import.contracts import (
    NativeImportReport,
    NativeMemorySource,
    NativeReconciliation,
)
from daecore.memory.records.origin_rights import SOURCE_RELATIVE_PATH_KEY
from daecore.memory.records.schema import MemoryRecord
from daecore.memory.store import MemoryStore
from daecore.time_utils import utc_now


def _new_reconciliation(config: Any) -> NativeReconciliation:
    live_reindex = getattr(config, 'live_reindex', None)
    quiet_ms = int(getattr(live_reindex, 'quiet_window_ms', 10_000))
    return NativeReconciliation(
        epoch_id=f'native-sync:{uuid.uuid4().hex}',
        observed_at=utc_now(),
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
    read_files: dict[str, Path],
    paths: tuple[str | Path, ...] | None = None,
) -> int:
    """Apply fail-open per-record mirror evidence in one store transaction.

    A record whose removal is confirmed is deleted with everything stored for
    it; the count returned is of the source's records that remain. ``paths``
    limits the judgment to the records of those files, or of files below those
    folders: a read of one file concludes nothing about another file's passages.
    """
    if not sources:
        return 0
    source = sources[0]
    if any(item.consent_key != source.consent_key for item in sources[1:]):
        raise ValueError('native reconciliation sources must share one consent key')
    # A deletion counts only while it holds. A path back by the time the source is held is no evidence that it
    # left, and the read that missed it is stale: nothing at or below it is judged on this look.
    returned = [path for path in reconciliation.positive_removed_paths if file_probe.path_exists(path)]
    positive_paths = {_path_identity(path) for path in reconciliation.positive_removed_paths} - {
        _path_identity(path) for path in returned
    }
    # A failed file may never have produced a stored record. Its confirmed
    # deletion still supersedes that file's read error.
    for path in reconciliation.positive_removed_paths:
        route = _route_for_record(str(path), sources)
        if route and route.withdrawal_authoritative and _path_identity(path) in positive_paths:
            report.file_outcomes.setdefault(path, None)
    blocked_roots = tuple(
        _path_identity(path).rstrip('/') for path in (*blocked_source_paths, *returned)
    )
    scope = None if paths is None else tuple(_path_identity(path) for path in paths)
    report.transient_unavailable_sources += sum(
        not item.withdrawal_authoritative and item.absence is None for item in sources
    )
    withdrawn: set[str] = set()
    state_updates: dict[str, Any | None] = {}
    with store._locked():
        records = store._database.read_native_source_records(source.consent_key)
        prior_states = store._database.read_mirror_presence_states()
        for record in records.values():
            if not _record_belongs_to_native_source(record, source):
                continue
            metadata = record.metadata or {}
            if metadata.get('_daecore_source_id') != source_id:
                raise ValueError('stored native records belong to a different source identity')
            source_path = _current_path(metadata, sources, read_files)
            source_identity = (
                _path_identity(str(source_path)) if source_path else None
            )
            if scope is not None and not (source_identity and any(
                source_identity == root or source_identity.startswith(root + '/') for root in scope
            )):
                continue
            route = _route_for_record(source_path, sources)
            if route is None:
                continue
            present = record.id in seen_record_ids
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
            if state.disposition in {'withdraw_positive_removal', 'withdraw_confirmed_missing'}:
                # The mirror goes whole, its absence evidence with it.
                withdrawn.add(record.id)
                continue
            state_updates[record.id] = None if present else state
            if state.disposition == 'retain_pending_confirmation' and not present:
                report.records_pending_removal += 1
                report.pending_removal_sources.add(route.path)
                if reproject_unchanged:
                    # Reconnect must also restore records retained by the
                    # missing-file grace period, which parsing never visits.
                    store._database.enqueue_projection(record.id)
        if state_updates or withdrawn:
            store._database.commit_mirror_reconciliation(withdrawn=withdrawn, states=state_updates)
    report.records_withdrawn += len(withdrawn)
    return sum(
        record.id not in withdrawn and _record_belongs_to_native_source(record, source)
        for record in records.values()
    )


def _current_path(metadata: dict, sources: tuple[NativeMemorySource, ...], read_files: dict[str, Path]) -> str | None:
    """Where one mirrored record's file is now: the path it was stored with while a scanned root still holds it,
    otherwise where this pass read that file, by its path within the source. A memory that left its file is not
    written again, so after the folder moves it still names the old place; a file this pass did not read is not
    judged by it."""
    stored = metadata.get('_daecore_source_path')
    if _route_for_record(stored, sources) is not None:
        return stored
    found = read_files.get(metadata.get(SOURCE_RELATIVE_PATH_KEY))
    return str(found) if found is not None else stored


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
