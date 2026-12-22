"""Reconciliation of imported native records against live sources."""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

from daecore import file_probe
from daecore.memory.canonical.mirror_evidence import MirrorObservation, observe_mirror_presence
from daecore.memory.native_import.contracts import (
    ImportProblem,
    NativeImportReport,
    NativeMemorySource,
    NativeReconciliation,
)
from daecore.memory.records.origin_rights import (
    SOURCE_CONSENT_KEY,
    SOURCE_ID_KEY,
    SOURCE_PATH_KEY,
    SOURCE_RELATIVE_PATH_KEY,
)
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
    imported,
    report: NativeImportReport,
    reconciliation: NativeReconciliation,
    *,
    paths: tuple[str | Path, ...] | None = None,
) -> int:
    """Judge only the requested paths, then save all presence decisions in one transaction."""
    if not sources:
        return 0
    source = sources[0]
    if any(item.consent_key != source.consent_key for item in sources[1:]):
        raise ValueError('native reconciliation sources must share one consent key')
    _judge_folders(sources, report)
    returned = _returned_paths(reconciliation)
    with store._locked():
        records = store._database.read_native_source_records(source.consent_key)
        prior = store._database.read_mirror_presence_states()
        routes = _Routes(sources, imported.read_files, paths)
        evidence = _Evidence.read(reconciliation, returned, imported.blocked_paths)
        evidence.clear_deleted_errors(routes, report)
        changes = _Changes(report)
        for record in _owned_records(records, source, imported.source_id):
            changes.total += 1
            location = routes.locate(record.metadata)
            if location is not None:
                present = record.id in imported.seen_record_ids
                state = evidence.observe(location, present, prior.get(record.id))
                changes.record(record.id, state, present, location.route)
        if changes.withdrawn or changes.pending:
            routes.check_roots(sources)
        changes.save(store, imported.reproject_unchanged)
    report.records_withdrawn += len(changes.withdrawn)
    return changes.total - len(changes.withdrawn)


def _judge_folders(sources: tuple[NativeMemorySource, ...], report: NativeImportReport) -> None:
    for item in sources:
        if item.withdrawal_authoritative or item.absence is not None:
            report.settled.add(item.path)
        else:
            report.problems.append(
                ImportProblem('this memory folder could not be fully read', path=item.path, folder=True))


def _owned_records(records, source, source_id):
    for record in records.values():
        if not _record_belongs_to_native_source(record, source):
            continue
        if record.metadata.get(SOURCE_ID_KEY) != source_id:
            raise ValueError('stored native records belong to a different source identity')
        yield record


def _below(path: str, root: str) -> bool:
    return path == root or path.startswith(root + '/')


def _returned_paths(reconciliation):
    return {path for path in reconciliation.positive_removed_paths if file_probe.path_exists(path)}


@dataclass(frozen=True, slots=True)
class _Location:
    path: str
    route: NativeMemorySource


class _Routes:
    """Resolve the source roots once under the store lock. Prefer the deepest current root."""

    def __init__(self, sources, read_files, paths):
        self.read_files = read_files
        self.scope = None if paths is None else tuple(_path_identity(p) for p in paths)
        self.roots = self._resolve(sources)

    @staticmethod
    def _resolve(sources):
        roots = []
        for source in sources:
            current = _path_identity(source.path)
            old = source.absence.root if source.absence is not None else None
            roots.append((current, _path_identity(old) if old else None, source))
        return sorted(roots, key=lambda entry: len(entry[0]), reverse=True)

    def check_roots(self, sources):
        # A changed link invalidates absence evidence collected under its old target.
        if self.roots != self._resolve(sources):
            raise OSError('agent memory folder moved during synchronization')

    def match(self, key):
        for current, old, route in self.roots:
            if _below(key, current):
                return _Location(key, route)
            if old and _below(key, old):
                return _Location(key, route)
        return None

    def locate(self, metadata):
        stored = metadata.get(SOURCE_PATH_KEY)
        location = self.match(_path_identity(stored)) if isinstance(stored, str) and stored else None
        if location is None:
            # After a folder move only a file actually read on this pass can relocate a passage.
            read = self.read_files.get(metadata.get(SOURCE_RELATIVE_PATH_KEY))
            if read is None:
                return None
            location = self.match(_path_identity(read))
        if location is None or self.scope is None:
            return location
        return location if any(_below(location.path, root) for root in self.scope) else None


@dataclass(frozen=True)
class _Evidence:
    reconciliation: NativeReconciliation
    removed: set[str]
    blocked: tuple[str, ...]

    @classmethod
    def read(cls, reconciliation, returned, blocked):
        # A return on either side of the lock invalidates the deletion, including any children.
        returned.update(_returned_paths(reconciliation))
        returned_keys = {_path_identity(path) for path in returned}
        removed = {_path_identity(path) for path in reconciliation.positive_removed_paths} - returned_keys
        blocked_roots = tuple(_path_identity(path).rstrip('/') for path in blocked) + tuple(returned_keys)
        return cls(reconciliation, removed, blocked_roots)

    def clear_deleted_errors(self, routes, report):
        # A confirmed deletion can clear a failed read that never produced a record.
        for path in self.reconciliation.positive_removed_paths:
            key = _path_identity(path)
            if key not in self.removed:
                continue
            location = routes.match(key)
            if location and location.route.withdrawal_authoritative:
                report.settled.add(path)

    def observe(self, location, present, prior):
        route, path = location.route, location.path
        readable = present or (route.withdrawal_authoritative and not any(_below(path, root) for root in self.blocked))
        expired = route.absence is not None and route.absence.expired
        observation = MirrorObservation(
            epoch_id=self.reconciliation.epoch_id,
            observed_at=self.reconciliation.observed_at,
            readable=readable,
            record_present=present if readable else None,
            positive_record_removal=readable and not present and (path in self.removed or expired),
        )
        return observe_mirror_presence(
            prior, observation, minimum_epoch_separation=self.reconciliation.minimum_epoch_separation,
        )


class _Changes:
    def __init__(self, report):
        self.report = report
        self.total = 0
        self.withdrawn: set[str] = set()
        self.states: dict[str, Any] = {}
        self.pending: list[str] = []

    def record(self, record_id, state, present, route):
        if state.disposition in {'withdraw_positive_removal', 'withdraw_confirmed_missing'}:
            self.withdrawn.add(record_id)
            return
        self.states[record_id] = None if present else state
        if state.disposition == 'retain_pending_confirmation' and not present:
            self.pending.append(record_id)
            self.report.records_pending_removal += 1
            self.report.pending_removal_sources.add(route.path)

    def save(self, store, reproject):
        if reproject:
            # A reconnect also restores the projection of files still in their grace period.
            for record_id in self.pending:
                store._database.enqueue_projection(record_id)
        if self.states or self.withdrawn:
            store._database.commit_mirror_reconciliation(withdrawn=self.withdrawn, states=self.states)


def _record_belongs_to_native_source(record: MemoryRecord, source: NativeMemorySource) -> bool:
    return (record.metadata or {}).get(SOURCE_CONSENT_KEY) == source.consent_key


def _path_within_or_equal(path: str | Path, root: str | Path) -> bool:
    return _below(_path_identity(path), _path_identity(root))
