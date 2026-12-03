"""Read-only typed snapshot of every registered and native source.

Status derives from persisted state and bounded live watcher evidence. It
never scans sources, grants consent, synchronizes, starts watchers, or
mutates discovery.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from typing import Any

from daecore import exception_text
from daecore.daemon.sync_policy import SyncPolicy, SyncPolicyError, read_sync_policy
from daecore.memory.consent import (
    LIFECYCLE_CURRENT,
    LIFECYCLE_DISCONNECTED,
    LIFECYCLE_DISCONNECTING,
    LIFECYCLE_PENDING,
)
from daecore.memory.native_folders import waiting_folders
from daecore.memory.native_providers import provider_for_kind
from daecore.sync.discovery import (
    DiscoveredNativeSource,
    NativeDiscoveryError,
    read_native_discovery,
)
from daecore.sync.recorded_sources import (
    RecordedSource,
    found_but_unconnected,
    pair_recorded_sources,
)
from daecore.workspace.identity import (
    reject_workspace_suffix_collisions,
    short_suffix,
)

LIFECYCLE_AVAILABLE = 'available'
# Every folder is proved gone and waiting to leave, which no action repairs.
LIFECYCLE_MISSING = 'missing'
LIFECYCLE_STALE = 'stale'
LIFECYCLE_UNAVAILABLE = 'unavailable'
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
    sections: dict[str, str | None] = field(default_factory=dict)
    document_review: dict | None = None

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

def _record_needs_action(record: SourceRecord) -> bool:
    """An agent memory folder creates synchronization obligations once connected."""

    if record.kind == 'native' and record.consent == 'unconsented':
        return False
    return record.lifecycle in _ACTIONABLE_LIFECYCLES


def _enabled_watcher_families(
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

    families = _enabled_watcher_families(records)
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
    for family in _enabled_watcher_families(records):
        evidence = watcher.get(family)
        if not isinstance(evidence, dict) or evidence.get('state') != 'active':
            continue
        queued = _watcher_counter(evidence, 'queue_depth') or 0
        dirty = _watcher_counter(evidence, 'dirty_scopes') or 0
        blocked = _watcher_counter(evidence, 'blocked_scopes') or 0
        # A given-up file stays stale until it changes again or its workspace is
        # rebuilt; an unread record of them may name more.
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
    daemon_alive, watcher, document_review = _bounded_watcher_evidence()
    sources, sections = _collect_records(policy=policy, daemon_alive=daemon_alive, watcher=watcher)
    sections['policy'] = policy_error
    sections['watcher'] = watcher.get('error')
    pending_unknown = (
        any(record.imported_count is None and record.family != 'workspace'
            and record.consent == 'consented' for record in sources)
        or _watcher_pending_unknown(watcher, sources, daemon_alive=daemon_alive)
        or bool(watcher.get('error'))
    )
    return SourceSnapshot(
        policy=policy, policy_readable=policy_readable, daemon_alive=daemon_alive,
        watcher=watcher, sources=sources, pending_unknown=pending_unknown,
        document_review=document_review,
        generated_at=generated_at,
        error='; '.join(f'{name}: {error}' for name, error in sections.items() if error) or None,
        sections=sections,
    )


def _collect_records(
    *,
    policy: SyncPolicy,
    daemon_alive: bool,
    watcher: dict[str, Any],
) -> tuple[tuple[SourceRecord, ...], dict[str, str | None]]:
    from daecore.memory.consent import NativeConsentError, consent_state
    from daecore.workspace.registry import load_registry

    sections = {}
    try:
        registry = load_registry()
    except (OSError, ValueError) as exc:
        registry = None
        sections['workspaces'] = str(exc)
    else:
        sections['workspaces'] = None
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
    try:
        reject_workspace_suffix_collisions(suffixes)
    except ValueError as exc:
        sections['workspaces'] = str(exc)
        records = []

    try:
        consent = consent_state()
    except NativeConsentError as exc:
        consent = {}
        sections['consent'] = str(exc)
    else:
        sections['consent'] = None
    try:
        discovery_rows = read_native_discovery()
    except NativeDiscoveryError as exc:
        discovery_rows = ()
        sections['discovery'] = str(exc)
    else:
        sections['discovery'] = None
    on_record = pair_recorded_sources(consent, discovery_rows)
    for recorded in on_record:
        if recorded.entry is None:
            continue
        refs.append((recorded.entry['source_ref'], recorded.consent_key))
        record = _native_consent_record(
            recorded,
            names=names,
            policy=policy,
            daemon_alive=daemon_alive,
            watcher=watcher,
        )
        if sections.get('discovery') and record.lifecycle not in {
            LIFECYCLE_DISCONNECTED, LIFECYCLE_DISCONNECTING,
        }:
            record = replace(record, availability='unknown', lifecycle=LIFECYCLE_UNKNOWN, repair=None)
        if recorded.identities_conflict:
            record = replace(
                record,
                lifecycle=LIFECYCLE_INVALID,
                watcher={
                    **record.watcher,
                    'identity_error': (
                        'consent and discovery name the same source with '
                        'different source identities or references'
                    ),
                },
                repair='daecore doctor',
            )
        records.append(record)
    known_source_ids = {record.source_id for record in records}
    for discovered in (recorded.scan for recorded in found_but_unconnected(on_record)):
        source_ref = discovered.source_ref
        if discovered.source_id in known_source_ids:
            continue
        refs.append((source_ref, discovered.consent_key))
        # A damaged consent ledger cannot establish that a source is new or
        # unconsented. Keep its discovery facts without offering to overwrite
        # the unknown consent decision.
        record = _native_discovered_record(discovered, names=names)
        if sections.get('consent'):
            record = replace(record, consent='unknown', enabled='unknown',
                             lifecycle=LIFECYCLE_UNKNOWN, repair=None)
        records.append(record)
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
        return tuple(records), sections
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
    ), sections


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
    # The availability owner probes roots with deadlines. Observation must
    # not call is_dir on an unplugged or slow network volume.
    availability = entry.availability
    root_available = availability == 'available'
    if entry.disabled:
        lifecycle = LIFECYCLE_CURRENT
    elif availability in {'missing', 'inaccessible', 'removing'}:
        lifecycle = LIFECYCLE_UNAVAILABLE
        repair = 'daecore sync'
    elif availability == 'catchup':
        lifecycle = LIFECYCLE_PENDING
        repair = 'daecore sync'
    elif policy.automatic and daemon_alive and corpus.get('waiting_for') == 'index_rebuild':
        # Live sync resumes by itself once the index rebuild publishes.
        lifecycle = LIFECYCLE_PENDING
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
    recorded: RecordedSource,
    *,
    names: dict[str, str],
    policy: SyncPolicy,
    daemon_alive: bool,
    watcher: dict[str, Any],
) -> SourceRecord:
    entry, discovered = recorded.entry, recorded.scan
    workspace_id = entry.get('workspace_id')
    provider = provider_for_kind(str(entry.get('kind') or ''))
    display = names.get(
        workspace_id or '',
        workspace_id or provider.display_name,
    )
    enabled = entry.get('enabled') is True
    native = watcher.get('native_memory') if isinstance(watcher.get('native_memory'), dict) else {}
    watcher_state = str(native.get('state') or 'unknown')
    availability, lifecycle, waiting = _consented_standing(recorded, enabled=enabled)
    imported = entry.get('imported_count')
    if imported is not None and type(imported) is not int:
        imported = None
    from daecore.workspace.scope import command_argument

    lifecycle, repair = _lifecycle_and_repair(
        lifecycle,
        enabled=enabled,
        source_arg=command_argument(str(entry['source_ref'])),
        watcher_idle=policy.automatic and daemon_alive and watcher_state != 'active',
    )
    return SourceRecord(
        source_id=str(entry['source_id']),
        source_ref=str(entry['source_ref']),
        kind='native',
        family=provider.family,
        workspace_id=workspace_id if isinstance(workspace_id, str) else None,
        display_attribution=str(display),
        paths=recorded.paths_last_seen,
        consent='consented' if enabled else 'revoked',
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
        unrecognized=discovered.unrecognized if discovered is not None else (),
        missing_folders=[
            {'path': path, 'leaves_at': leaves_at} for path, leaves_at in sorted(waiting.items())
        ],
    )


def _consented_standing(recorded: RecordedSource, *, enabled: bool) -> tuple[str, str, dict[str, float]]:
    """A connected source's availability and lifecycle from its last scan, and its folders counting down."""
    lifecycle = str(recorded.entry.get('lifecycle') or LIFECYCLE_CURRENT)
    keeps_lifecycle = lifecycle in {
        LIFECYCLE_DISCONNECTING,
        LIFECYCLE_DISCONNECTED,
    }
    consented_paths = recorded.consented_paths
    waiting = waiting_folders(consented_paths) if enabled and not keeps_lifecycle else {}
    if recorded.scan is not None and recorded.scan.readable:
        # A waiting folder is why discovery found less, and it owes no catch-up.
        if not recorded.scan.scan_complete and lifecycle == LIFECYCLE_CURRENT and not waiting:
            lifecycle = LIFECYCLE_PENDING
        return 'available', lifecycle, waiting
    if not keeps_lifecycle:
        lifecycle = (
            LIFECYCLE_MISSING if waiting and len(waiting) == len(consented_paths)
            else LIFECYCLE_UNAVAILABLE
        )
    return 'unavailable', lifecycle, waiting


def _lifecycle_and_repair(
    lifecycle: str,
    *,
    enabled: bool,
    source_arg: str,
    watcher_idle: bool,
) -> tuple[str, str | None]:
    """The command that repairs a connected source, if any; an idle watcher makes a current one unknown."""
    if lifecycle == LIFECYCLE_DISCONNECTING:
        return lifecycle, f'daecore sync disconnect {source_arg}'
    if lifecycle == LIFECYCLE_DISCONNECTED:
        return lifecycle, None
    if not enabled:
        return lifecycle, f'daecore sync connect {source_arg}'
    if lifecycle in {LIFECYCLE_PENDING, LIFECYCLE_UNAVAILABLE}:
        return lifecycle, 'daecore sync'
    if lifecycle == LIFECYCLE_MISSING:
        # With every folder gone there is nothing to watch, so an idle watcher is no fault.
        return lifecycle, None
    if watcher_idle:
        return LIFECYCLE_UNKNOWN, 'daecore sync --auto'
    return lifecycle, None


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
        watcher={'state': 'not_connected', 'family': 'native'},
        repair=(
            'daecore sync connect '
            f'{command_argument(discovered.source_ref)}'
            if usable else None
        ),
        unrecognized=discovered.unrecognized,
    )


def _bounded_watcher_evidence() -> tuple[bool, dict[str, Any], dict | None]:
    """Read the watcher and dated review counts from one daemon observation."""
    alive = False
    review = None
    live_updates: dict[str, Any] = {
        'corpus': {'state': 'not_running'},
        'native_memory': {'state': 'not_running'},
    }
    try:
        from daecore.daemon.status import build_snapshot

        snapshot = build_snapshot()
        alive = bool(snapshot.get('alive'))
        review = snapshot.get('document_review')
        updates = snapshot.get('live_updates')
        if isinstance(updates, dict):
            live_updates = dict(updates)
        if snapshot.get('health_error'):
            live_updates['error'] = 'daemon health unavailable: ' + str(snapshot['health_error']).replace('_', ' ')
    except Exception as exc:  # noqa: BLE001 - persisted sources remain reportable
        live_updates['error'] = f'daemon health unavailable: {exception_text.reason(exc)}'
    return alive, live_updates, review


__all__ = [
    'LIFECYCLE_AVAILABLE',
    'LIFECYCLE_MISSING',
    'LIFECYCLE_CURRENT',
    'LIFECYCLE_DISCONNECTED',
    'LIFECYCLE_DISCONNECTING',
    'LIFECYCLE_INVALID',
    'LIFECYCLE_PENDING',
    'LIFECYCLE_STALE',
    'LIFECYCLE_UNAVAILABLE',
    'LIFECYCLE_UNKNOWN',
    'SourceRecord',
    'SourceSnapshot',
    'load_source_snapshot',
]
