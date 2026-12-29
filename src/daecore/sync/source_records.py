"""One row for each source: its state, what a person calls it, and the one thing that would fix it."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from typing import Any

from daecore.memory.consent import (
    LIFECYCLE_CURRENT,
    LIFECYCLE_DISCONNECTED,
    LIFECYCLE_DISCONNECTING,
    LIFECYCLE_PENDING,
)
from daecore.memory.native_folders import waiting_folders
from daecore.memory.native_providers import provider_for_kind
from daecore.sync.discovered_source import DiscoveredNativeSource
from daecore.sync.recorded_sources import RecordedSource, attributed_to
from daecore.sync.workspace_repair import workspace_repair

LIFECYCLE_AVAILABLE = 'available'
# Every folder is proved gone and waiting to leave, which no action repairs.
LIFECYCLE_MISSING = 'missing'
LIFECYCLE_UNAVAILABLE = 'unavailable'
LIFECYCLE_INVALID = 'invalid'
LIFECYCLE_UNKNOWN = 'unknown'
_ACTIONABLE = frozenset({
    LIFECYCLE_PENDING, LIFECYCLE_UNAVAILABLE, LIFECYCLE_DISCONNECTING, LIFECYCLE_INVALID, LIFECYCLE_UNKNOWN,
})
_REFUSED = frozenset({LIFECYCLE_DISCONNECTED, LIFECYCLE_DISCONNECTING})


@dataclass(frozen=True)
class SourceRecord:
    source_id: str
    source_ref: str
    kind: str
    family: str
    workspace_id: str | None
    display_attribution: str
    paths: tuple[str, ...]
    consent: str
    enabled: str
    availability: str
    lifecycle: str
    last_reconciled_at: str | None
    imported_count: int | None
    indexed_count: int | None
    watcher: dict[str, Any]
    repair: str | None
    unrecognized: tuple[str, ...] = ()
    # Folders counting down to leaving, each with its path and epoch ``leaves_at``.
    missing_folders: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def needs_action(self) -> bool:
        """Whether a person has something to do. An agent memory folder asks nothing until it is connected."""
        return self.lifecycle in _ACTIONABLE and not (self.kind == 'native' and self.consent == 'unconsented')

    @property
    def watched_family(self) -> str | None:
        """The live updates that keep this source current, or None for a source that is off."""
        if self.family == 'workspace':
            return 'corpus' if self.enabled == 'enabled' else None
        return 'native_memory' if self.consent == 'consented' else None

    def refused(self, reason: str, *, repair: str | None = None) -> SourceRecord:
        """This row with an identity that cannot be trusted."""
        return replace(
            self, lifecycle=LIFECYCLE_INVALID, repair=repair, watcher={**self.watcher, 'identity_error': reason})


@dataclass(frozen=True)
class SourceRows:
    """Builds the rows from what is on record and what the service says."""

    registry: Any
    watcher: Mapping[str, Any]
    # Whether the running service should be watching: automatic sync is on and the service is alive.
    expects_watcher: bool

    @property
    def names(self) -> dict[str, str]:
        workspaces = self.registry.workspaces if self.registry is not None else ()
        return {entry.workspace_id: entry.display_name for entry in workspaces}

    def _watcher_state(self, family: str) -> str:
        evidence = self.watcher.get(family)
        return str(evidence.get('state') or 'unknown') if isinstance(evidence, dict) else 'unknown'

    def _watcher_idle(self, family: str) -> bool:
        return self.expects_watcher and self._watcher_state(family) != 'active'

    def workspace(self, entry: Any) -> SourceRecord:
        # The availability owner probes roots with deadlines. Observation must
        # not call is_dir on an unplugged or slow network volume.
        lifecycle, repair = (LIFECYCLE_CURRENT, None) if entry.disabled else self._workspace_state(entry)
        return SourceRecord(
            source_id=entry.workspace_id,
            source_ref=entry.source_ref,
            kind='corpus',
            family='workspace',
            workspace_id=entry.workspace_id,
            display_attribution=entry.display_name,
            paths=(entry.root_path,),
            consent='not_applicable',
            enabled='disabled' if entry.disabled else 'enabled',
            availability='available' if entry.availability == 'available' and not entry.disabled else 'unavailable',
            lifecycle=lifecycle,
            last_reconciled_at=None,
            imported_count=None,
            indexed_count=None,
            watcher={'state': self._watcher_state('corpus'), 'family': 'corpus'},
            repair=repair,
        )

    def _workspace_state(self, entry: Any) -> tuple[str, str | None]:
        if entry.availability in {'missing', 'inaccessible', 'removing'}:
            return LIFECYCLE_UNAVAILABLE, workspace_repair(entry.availability, entry, self.registry)
        if entry.availability == 'catchup':
            return LIFECYCLE_PENDING, workspace_repair(entry.availability, entry, self.registry)
        if self._watcher_idle('corpus'):
            return LIFECYCLE_UNKNOWN, 'daecore sync --auto'
        return LIFECYCLE_CURRENT, None

    def connected(self, recorded: RecordedSource) -> SourceRecord:
        """A source the user decided about, connected or refused."""
        entry, scan = recorded.entry, recorded.scan
        enabled = entry.get('enabled') is True
        availability, lifecycle, waiting = _standing(recorded, enabled=enabled)
        lifecycle, repair = self._state(lifecycle, entry['source_ref'], enabled=enabled)
        imported = entry.get('imported_count')
        imported = imported if type(imported) is int else None
        provider = provider_for_kind(str(entry.get('kind') or ''))
        return SourceRecord(
            source_id=str(entry['source_id']),
            source_ref=str(entry['source_ref']),
            kind='native',
            family=provider.family,
            workspace_id=entry.get('workspace_id'),
            display_attribution=attributed_to(self.names, entry.get('workspace_id'), provider, entry['source_ref']),
            paths=recorded.paths_last_seen,
            consent='consented' if enabled else 'revoked',
            enabled='enabled' if enabled else 'disabled',
            availability=availability,
            lifecycle=lifecycle,
            last_reconciled_at=entry.get('last_indexed_at'),
            imported_count=imported,
            indexed_count=imported,
            watcher={'state': self._watcher_state('native_memory'), 'family': 'native',
                     'scan_complete': None if scan is None else bool(scan.scan_complete)},
            repair=repair,
            unrecognized=() if scan is None else scan.unrecognized,
            missing_folders=[{'path': path, 'leaves_at': leaves_at} for path, leaves_at in sorted(waiting.items())],
        )

    def _state(self, lifecycle: str, source_ref: str, *, enabled: bool) -> tuple[str, str | None]:
        """The lifecycle with the command that repairs it, if one can; an idle watcher makes a current source unknown."""
        from daecore.workspace.scope import command_argument

        if lifecycle == LIFECYCLE_DISCONNECTING:
            return lifecycle, f'daecore sync disconnect {command_argument(source_ref)}'
        if lifecycle == LIFECYCLE_DISCONNECTED:
            return lifecycle, None
        if not enabled:
            return lifecycle, f'daecore sync connect {command_argument(source_ref)}'
        if lifecycle in {LIFECYCLE_PENDING, LIFECYCLE_UNAVAILABLE}:
            return lifecycle, 'daecore sync'
        # With every folder gone there is nothing to watch, so an idle watcher is no fault.
        if lifecycle != LIFECYCLE_MISSING and self._watcher_idle('native_memory'):
            return LIFECYCLE_UNKNOWN, 'daecore sync --auto'
        return lifecycle, None

    def found(self, scan: DiscoveredNativeSource) -> SourceRecord:
        """A source only the last scan names."""
        from daecore.workspace.scope import command_argument

        provider = provider_for_kind(scan.kind)
        return SourceRecord(
            source_id=scan.source_id,
            source_ref=scan.source_ref,
            kind='native',
            family=provider.family,
            workspace_id=scan.workspace_id,
            display_attribution=attributed_to(self.names, scan.workspace_id, provider, scan.source_ref),
            paths=tuple(scan.paths),
            consent='unconsented',
            enabled='disabled',
            availability='available' if scan.readable else 'unavailable',
            lifecycle=LIFECYCLE_AVAILABLE if scan.readable else LIFECYCLE_UNAVAILABLE,
            last_reconciled_at=None,
            imported_count=None,
            indexed_count=None,
            watcher={'state': 'not_connected', 'family': 'native'},
            repair=f'daecore sync connect {command_argument(scan.source_ref)}' if scan.readable else None,
            unrecognized=scan.unrecognized,
        )


def _standing(recorded: RecordedSource, *, enabled: bool) -> tuple[str, str, dict[str, float]]:
    """A connected source's availability and lifecycle from its last scan, and its folders counting down."""
    lifecycle = str(recorded.entry.get('lifecycle') or LIFECYCLE_CURRENT)
    refused, paths = lifecycle in _REFUSED, recorded.consented_paths
    waiting = waiting_folders(paths) if enabled and not refused else {}
    if recorded.scan is not None and recorded.scan.readable:
        # A waiting folder is why discovery found less, and it owes no catch-up.
        if not recorded.scan.scan_complete and lifecycle == LIFECYCLE_CURRENT and not waiting:
            lifecycle = LIFECYCLE_PENDING
        return 'available', lifecycle, waiting
    if not refused:
        lifecycle = LIFECYCLE_MISSING if waiting and len(waiting) == len(paths) else LIFECYCLE_UNAVAILABLE
    return 'unavailable', lifecycle, waiting


def unproven(record: SourceRecord) -> SourceRecord:
    """The row when the scan record cannot be read: only a refusal is still known."""
    if record.lifecycle in _REFUSED:
        return record
    return replace(record, availability='unknown', lifecycle=LIFECYCLE_UNKNOWN, repair=None)


def undecided(record: SourceRecord) -> SourceRecord:
    """The row when the connections cannot be read: it may be connected or refused, so nothing is offered."""
    return replace(record, consent='unknown', enabled='unknown', lifecycle=LIFECYCLE_UNKNOWN, repair=None)


__all__ = [
    'LIFECYCLE_AVAILABLE',
    'LIFECYCLE_INVALID',
    'LIFECYCLE_MISSING',
    'LIFECYCLE_UNAVAILABLE',
    'LIFECYCLE_UNKNOWN',
    'SourceRecord',
    'SourceRows',
    'undecided',
    'unproven',
]
