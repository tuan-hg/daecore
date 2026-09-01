"""Read-only typed snapshot of every registered and native source.

Status derives from persisted state and bounded live watcher evidence. It
never scans sources, grants consent, synchronizes, starts watchers, or
mutates discovery.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from daecore.daemon.sync_policy import SyncPolicy, SyncPolicyError, read_sync_policy
from daecore.memory.native_import.providers import provider_for_kind
from daecore.sync.discovery import (
    DiscoveredNativeSource,
    NativeDiscoveryError,
    read_native_discovery,
)
from daecore.sync.identity import (
    SourceIdentityError,
    consent_identity_fields,
)
from daecore.workspace.identity import (
    reject_workspace_suffix_collisions,
    short_suffix,
)

LIFECYCLE_CURRENT = 'current'
LIFECYCLE_AVAILABLE = 'available'
LIFECYCLE_PENDING = 'pending'
LIFECYCLE_STALE = 'stale'
LIFECYCLE_UNAVAILABLE = 'unavailable'
LIFECYCLE_DISCONNECTING = 'disconnecting'
LIFECYCLE_DISCONNECTED = 'disconnected'
# A family whose mirror arrived through continuity transfer: searchable
# history that never grants or reconnects a local source.
LIFECYCLE_TRANSFERRED = 'transferred'
LIFECYCLE_INVALID = 'invalid'
LIFECYCLE_UNKNOWN = 'unknown'
_ACTIONABLE_LIFECYCLES = frozenset({
    LIFECYCLE_PENDING,
    LIFECYCLE_STALE,
    LIFECYCLE_UNAVAILABLE,
    LIFECYCLE_DISCONNECTING,
    LIFECYCLE_INVALID,
    LIFECYCLE_UNKNOWN,
})


class SourceSnapshotError(RuntimeError):
    """The source-state authority cannot be read safely."""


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

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SourceSnapshot:
    policy: SyncPolicy
    policy_readable: bool
    daemon_alive: bool
    watcher: dict[str, Any]
    sources: tuple[SourceRecord, ...]
    pending_unknown: bool
    generated_at: str
    error: str | None = None

    @property
    def needs_action(self) -> bool:
        actionable = any(_record_needs_action(record) for record in self.sources)
        if actionable:
            return True
        return _watcher_needs_action(
            self.watcher,
            self.sources,
            automatic=self.policy.automatic,
            daemon_alive=self.daemon_alive,
        )

    def status_posture(self) -> str:
        """Return the domain posture; the CLI adapter owns numeric exit codes."""
        if self.error or not self.policy_readable:
            return 'failed'
        if not self.policy.automatic:
            if any(_record_needs_action(record) for record in self.sources):
                return 'drift'
            return 'ok'
        if self.needs_action:
            return 'drift'
        return 'ok'


def _record_needs_action(record: SourceRecord) -> bool:
    """Only admitted sources create synchronization obligations."""

    if record.kind == 'native' and record.consent == 'unconsented':
        return False
    return record.lifecycle in _ACTIONABLE_LIFECYCLES


def _admitted_watcher_families(
    records: tuple[SourceRecord, ...],
) -> frozenset[str]:
    families: set[str] = set()
    if any(
        record.family == 'workspace' and record.enabled == 'enabled'
        for record in records
    ):
        families.add('corpus')
    if any(
        record.kind == 'native' and record.consent == 'consented'
        for record in records
    ):
        families.add('native_memory')
    return frozenset(families)


def _watcher_counter(evidence: dict[str, Any], field: str) -> int | None:
    value = evidence.get(field)
    return value if type(value) is int and value >= 0 else None


def _watcher_pending_unknown(
    watcher: dict[str, Any],
    records: tuple[SourceRecord, ...],
    *,
    daemon_alive: bool,
) -> bool:
    """Say when no live observer can prove its pending-work count."""

    families = _admitted_watcher_families(records)
    if not families:
        return False
    if not daemon_alive:
        return True
    for family in families:
        evidence = watcher.get(family)
        if not isinstance(evidence, dict) or evidence.get('state') != 'active':
            return True
        if any(
            _watcher_counter(evidence, field) is None
            for field in (
                'queue_depth', 'inflight', 'dirty_scopes', 'blocked_scopes',
            )
        ):
            return True
        if type(evidence.get('worker_running')) is not bool:
            return True
    return False


def _watcher_needs_action(
    watcher: dict[str, Any],
    records: tuple[SourceRecord, ...],
    *,
    automatic: bool,
    daemon_alive: bool,
) -> bool:
    """Distinguish ordinary in-progress work from a stalled live queue."""

    if not automatic or not daemon_alive:
        return False
    for family in _admitted_watcher_families(records):
        evidence = watcher.get(family)
        if not isinstance(evidence, dict) or evidence.get('state') != 'active':
            continue
        queued = _watcher_counter(evidence, 'queue_depth') or 0
        dirty = _watcher_counter(evidence, 'dirty_scopes') or 0
        blocked = _watcher_counter(evidence, 'blocked_scopes') or 0
        if blocked > 0 or (
            (queued > 0 or dirty > 0)
            and evidence.get('worker_running') is False
        ):
            return True
    return False


def load_source_snapshot() -> SourceSnapshot:
    """Build the installation-wide source snapshot without mutation."""
    generated_at = datetime.now(UTC).isoformat()
    try:
        policy = read_sync_policy()
        policy_readable = True
        policy_error = None
    except SyncPolicyError as exc:
        policy = SyncPolicy(automatic=False, source='unreadable')
        policy_readable = False
        policy_error = str(exc)
    daemon_alive, watcher = _bounded_watcher_evidence()
    try:
        sources = _collect_records(policy=policy, daemon_alive=daemon_alive, watcher=watcher)
        pending_unknown = (
            any(
                record.imported_count is None
                and record.family != 'workspace'
                and record.consent == 'consented'
                for record in sources
            )
            or _watcher_pending_unknown(
                watcher,
                sources,
                daemon_alive=daemon_alive,
            )
        )
        return SourceSnapshot(
            policy=policy,
            policy_readable=policy_readable,
            daemon_alive=daemon_alive,
            watcher=watcher,
            sources=sources,
            pending_unknown=pending_unknown,
            generated_at=generated_at,
            error=policy_error,
        )
    except (SourceSnapshotError, SourceIdentityError, NativeDiscoveryError) as exc:
        return SourceSnapshot(
            policy=policy,
            policy_readable=policy_readable,
            daemon_alive=daemon_alive,
            watcher=watcher,
            sources=(),
            pending_unknown=True,
            generated_at=generated_at,
            error=str(exc),
        )


def _collect_records(
    *,
    policy: SyncPolicy,
    daemon_alive: bool,
    watcher: dict[str, Any],
) -> tuple[SourceRecord, ...]:
    from daecore.memory.native_import import NativeConsentError, consent_state
    from daecore.workspace.registry import load_registry

    try:
        registry = load_registry()
    except (OSError, ValueError) as exc:
        raise SourceSnapshotError(str(exc)) from exc
    workspaces = registry.workspaces if registry is not None else ()
    names = {entry.workspace_id: entry.display_name for entry in workspaces}
    refs: list[tuple[str, str]] = []
    suffixes: list[tuple[str, str]] = []
    records: list[SourceRecord] = []
    for entry in workspaces:
        source_ref = entry.source_ref
        refs.append((source_ref, entry.workspace_id))
        suffixes.append((short_suffix(entry.workspace_id), entry.workspace_id))
        records.append(
            _workspace_record(entry, policy=policy, daemon_alive=daemon_alive, watcher=watcher)
        )
    reject_workspace_suffix_collisions(suffixes)

    try:
        consent = consent_state()
    except NativeConsentError as exc:
        raise SourceSnapshotError(str(exc)) from exc
    discovery_rows = read_native_discovery()
    discovery_by_key = {row.consent_key: row for row in discovery_rows}
    for key, entry in consent.items():
        identity = consent_identity_fields(
            kind=str(entry.get('kind') or ''),
            consent_key=key,
            workspace_display=names.get(str(entry.get('workspace_id') or '')),
            workspace_id=entry.get('workspace_id') if isinstance(entry.get('workspace_id'), str) else None,
            existing=entry,
        )
        entry = {**entry, **identity}
        refs.append((identity['source_ref'], key))
        discovered = discovery_by_key.get(key)
        record = _native_consent_record(
            entry,
            discovered=discovered,
            names=names,
            policy=policy,
            daemon_alive=daemon_alive,
            watcher=watcher,
        )
        if discovered is not None and discovered.source_ref != identity['source_ref']:
            record = replace(
                record,
                lifecycle=LIFECYCLE_INVALID,
                watcher={
                    **record.watcher,
                    'identity_error': (
                        'consent and discovery name the same source with '
                        'different source_ref values'
                    ),
                },
                repair='daecore sync',
            )
        records.append(record)
    known_source_ids = {record.source_id for record in records}
    for discovered in discovery_rows:
        source_ref = discovered.source_ref
        if discovered.source_id in known_source_ids:
            continue
        refs.append((source_ref, discovered.consent_key))
        records.append(
            _native_discovered_record(
                discovered,
                names=names,
            )
        )
        known_source_ids.add(discovered.source_id)
    owners_by_ref: dict[str, set[str]] = {}
    for source_ref, owner in refs:
        owners_by_ref.setdefault(source_ref, set()).add(owner)
    collisions = {
        source_ref: tuple(sorted(owners))
        for source_ref, owners in owners_by_ref.items()
        if len(owners) > 1
    }
    if not collisions:
        return tuple(records)
    return tuple(
        replace(
            record,
            lifecycle=LIFECYCLE_INVALID,
            watcher={
                **record.watcher,
                'identity_error': (
                    f'source_ref collides between '
                    f'{", ".join(collisions[record.source_ref])}'
                ),
            },
            repair=None,
        )
        if record.source_ref in collisions
        else record
        for record in records
    )


def _workspace_record(
    entry: Any,
    *,
    policy: SyncPolicy,
    daemon_alive: bool,
    watcher: dict[str, Any],
) -> SourceRecord:
    enabled = 'disabled' if entry.disabled else 'enabled'
    corpus = watcher.get('corpus') if isinstance(watcher.get('corpus'), dict) else {}
    watcher_state = str(corpus.get('state') or 'unknown')
    repair = None
    lifecycle = LIFECYCLE_CURRENT
    try:
        root_available = Path(entry.root_path).is_dir()
    except OSError:
        root_available = False
    if entry.disabled:
        lifecycle = LIFECYCLE_CURRENT
    elif not root_available:
        lifecycle = LIFECYCLE_UNAVAILABLE
        repair = 'daecore sync'
    elif policy.automatic and daemon_alive and watcher_state != 'active':
        lifecycle = LIFECYCLE_UNKNOWN
        repair = 'daecore sync --auto'
    return SourceRecord(
        source_id=entry.workspace_id,
        source_ref=entry.source_ref,
        kind='corpus',
        family='workspace',
        workspace_id=entry.workspace_id,
        display_attribution=entry.display_name,
        paths=(entry.root_path,),
        consent='not_applicable',
        enabled=enabled,
        availability=(
            'available'
            if root_available and not entry.disabled
            else 'unavailable'
        ),
        lifecycle=lifecycle,
        last_reconciled_at=None,
        imported_count=None,
        indexed_count=None,
        watcher={'state': watcher_state, 'family': 'corpus'},
        repair=repair,
    )


def _native_consent_record(
    entry: dict[str, Any],
    *,
    discovered: DiscoveredNativeSource | None,
    names: dict[str, str],
    policy: SyncPolicy,
    daemon_alive: bool,
    watcher: dict[str, Any],
) -> SourceRecord:
    workspace_id = entry.get('workspace_id')
    provider = provider_for_kind(str(entry.get('kind') or ''))
    display = names.get(
        workspace_id or '',
        workspace_id or provider.display_name,
    )
    lifecycle = str(entry.get('lifecycle') or LIFECYCLE_CURRENT)
    enabled = entry.get('enabled') is True
    native = watcher.get('native_memory') if isinstance(watcher.get('native_memory'), dict) else {}
    watcher_state = str(native.get('state') or 'unknown')
    disconnected = lifecycle in {
        LIFECYCLE_DISCONNECTING,
        LIFECYCLE_DISCONNECTED,
    }
    transferred = lifecycle == LIFECYCLE_TRANSFERRED
    keeps_lifecycle = disconnected or transferred
    if discovered is None:
        availability = 'unavailable'
        if not keeps_lifecycle:
            lifecycle = LIFECYCLE_UNAVAILABLE
    elif not discovered.readable:
        availability = 'unavailable'
        if not keeps_lifecycle:
            lifecycle = LIFECYCLE_UNAVAILABLE
    else:
        availability = 'available'
        if not discovered.scan_complete and lifecycle == LIFECYCLE_CURRENT:
            lifecycle = LIFECYCLE_PENDING
    imported = entry.get('imported_count')
    if imported is not None and type(imported) is not int:
        imported = None
    repair = None
    from daecore.workspace.scope import command_argument

    source_arg = command_argument(str(entry['source_ref']))
    source_paths = (
        tuple(discovered.paths)
        if discovered is not None
        else tuple(
            str(path)
            for path in entry.get('source_paths', ())
            if isinstance(path, str) and path
        )
    )
    if lifecycle == LIFECYCLE_DISCONNECTING:
        repair = f'daecore sync disconnect {source_arg}'
    elif lifecycle == LIFECYCLE_DISCONNECTED:
        repair = None
    elif transferred:
        # This is historical imported evidence from another installation, not
        # a grant to a source on this machine. Local discovery is a separate
        # family, so there is intentionally no reconnect action.
        repair = None
    elif not enabled:
        repair = f'daecore sync connect {source_arg}'
    elif lifecycle == LIFECYCLE_PENDING:
        repair = 'daecore sync'
    elif lifecycle == LIFECYCLE_UNAVAILABLE:
        repair = 'daecore sync'
    elif policy.automatic and daemon_alive and watcher_state != 'active':
        lifecycle = LIFECYCLE_UNKNOWN
        repair = 'daecore sync --auto'
    return SourceRecord(
        source_id=str(entry['source_id']),
        source_ref=str(entry['source_ref']),
        kind='native',
        family=provider.family,
        workspace_id=workspace_id if isinstance(workspace_id, str) else None,
        display_attribution=str(display),
        paths=source_paths,
        consent=(
            'transferred' if transferred
            else 'consented' if enabled
            else 'revoked'
        ),
        enabled='enabled' if enabled else 'disabled',
        availability=availability,
        lifecycle=lifecycle,
        last_reconciled_at=(
            str(entry['last_indexed_at'])
            if isinstance(entry.get('last_indexed_at'), str)
            else None
        ),
        imported_count=imported,
        indexed_count=imported,
        watcher={
            'state': watcher_state,
            'family': 'native',
            'scan_complete': (
                bool(discovered.scan_complete) if discovered is not None else None
            ),
        },
        repair=repair,
    )


def _native_discovered_record(
    discovered: DiscoveredNativeSource,
    *,
    names: dict[str, str],
) -> SourceRecord:
    provider = provider_for_kind(discovered.kind)
    display = names.get(discovered.workspace_id or '', provider.display_name)
    usable = discovered.readable
    from daecore.workspace.scope import command_argument

    return SourceRecord(
        source_id=discovered.source_id,
        source_ref=discovered.source_ref,
        kind='native',
        family=provider.family,
        workspace_id=discovered.workspace_id,
        display_attribution=str(display),
        paths=tuple(discovered.paths),
        consent='unconsented',
        enabled='disabled',
        availability='available' if discovered.readable else 'unavailable',
        lifecycle=(
            LIFECYCLE_AVAILABLE if usable else LIFECYCLE_UNAVAILABLE
        ),
        last_reconciled_at=None,
        imported_count=None,
        indexed_count=None,
        watcher={'state': 'not_admitted', 'family': 'native'},
        repair=(
            'daecore sync connect '
            f'{command_argument(discovered.source_ref)}'
            if usable else None
        ),
    )


def _bounded_watcher_evidence() -> tuple[bool, dict[str, Any]]:
    """Read live daemon watcher health without starting or scanning."""
    alive = False
    live_updates: dict[str, Any] = {
        'corpus': {'state': 'not_running'},
        'native_memory': {'state': 'not_running'},
    }
    try:
        from daecore.daemon.status import build_snapshot

        snapshot = build_snapshot()
        alive = bool(snapshot.get('alive'))
        updates = snapshot.get('live_updates')
        if isinstance(updates, dict):
            live_updates = updates
    except Exception:  # noqa: BLE001 - persisted sources remain reportable
        pass
    return alive, live_updates


__all__ = [
    'LIFECYCLE_AVAILABLE',
    'LIFECYCLE_CURRENT',
    'LIFECYCLE_DISCONNECTED',
    'LIFECYCLE_DISCONNECTING',
    'LIFECYCLE_INVALID',
    'LIFECYCLE_PENDING',
    'LIFECYCLE_STALE',
    'LIFECYCLE_TRANSFERRED',
    'LIFECYCLE_UNAVAILABLE',
    'LIFECYCLE_UNKNOWN',
    'SourceRecord',
    'SourceSnapshot',
    'SourceSnapshotError',
    'load_source_snapshot',
]
