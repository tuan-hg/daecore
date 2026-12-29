"""Read-only typed snapshot of every registered and native source.

Status derives from persisted state and bounded live watcher evidence. It
never scans sources, grants consent, synchronizes, starts watchers, or
mutates discovery.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from daecore.daemon.sync_policy import SyncPolicy, SyncPolicyError, read_sync_policy
from daecore.sync.discovery import NativeDiscoveryError, read_native_discovery
from daecore.sync.recorded_sources import found_but_unconnected, pair_recorded_sources
from daecore.sync.source_records import SourceRecord, SourceRows, undecided, unproven
from daecore.sync.watcher_evidence import (
    has_stalled,
    pending_work_unknown,
    read_watcher_evidence,
)
from daecore.time_utils import utc_now
from daecore.workspace.identity import reject_workspace_suffix_collisions, short_suffix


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
        return any(record.needs_action for record in self.sources) or (
            self.policy.automatic and self.daemon_alive and has_stalled(self.watcher, _watched_families(self.sources)))


def load_source_snapshot() -> SourceSnapshot:
    """Build the installation-wide source snapshot without mutation."""
    generated_at = utc_now().isoformat()
    try:
        policy, policy_error = read_sync_policy(), None
    except SyncPolicyError as exc:
        policy, policy_error = SyncPolicy(automatic=False, source='unreadable'), str(exc)
    daemon_alive, watcher, document_review = read_watcher_evidence()
    sources, sections = _collect(watcher, expects_watcher=policy.automatic and daemon_alive)
    sections |= {'policy': policy_error, 'watcher': watcher.get('error')}
    return SourceSnapshot(
        policy=policy, policy_readable=policy_error is None, daemon_alive=daemon_alive,
        watcher=watcher, sources=sources,
        pending_unknown=(
            any(record.consent == 'consented' and record.imported_count is None for record in sources)
            or pending_work_unknown(watcher, _watched_families(sources), daemon_alive=daemon_alive)
            or bool(watcher.get('error'))
        ),
        document_review=document_review,
        generated_at=generated_at,
        error='; '.join(f'{name}: {error}' for name, error in sections.items() if error) or None,
        sections=sections,
    )


def _watched_families(records: Iterable[SourceRecord]) -> frozenset[str]:
    return frozenset(record.watched_family for record in records) - {None}


def _collect(watcher: dict[str, Any], *, expects_watcher: bool) -> tuple[tuple[SourceRecord, ...], dict[str, str | None]]:
    """Every source's row, and what is wrong with each file they come from."""
    from daecore.memory.consent import NativeConsentError, consent_state
    from daecore.workspace.registry import load_registry

    sections: dict[str, str | None] = {}

    def read(section, load, problems, otherwise):
        try:
            value, sections[section] = load(), None
        except problems as exc:
            value, sections[section] = otherwise, str(exc)
        return value

    registry = read('workspaces', load_registry, (OSError, ValueError), None)
    consent = read('consent', consent_state, NativeConsentError, {})
    scans = read('discovery', read_native_discovery, NativeDiscoveryError, ())
    rows = SourceRows(registry, watcher, expects_watcher=expects_watcher)
    records = read('workspaces', lambda: _workspaces(rows), ValueError, []) if registry is not None else []
    on_record = pair_recorded_sources(consent, scans)
    for recorded in on_record:
        if recorded.entry is None:
            continue
        record = rows.connected(recorded)
        if sections['discovery']:
            record = unproven(record)
        if recorded.identities_conflict:
            record = record.refused(
                'consent and discovery name the same source with different source identities or references',
                repair='daecore doctor')
        records.append(record)
    known = {record.source_id for record in records}
    found = [rows.found(recorded.scan) for recorded in found_but_unconnected(on_record)]
    # Damaged connections cannot establish that a source is new or refused.
    records += [undecided(record) if sections['consent'] else record for record in found if record.source_id not in known]
    return _with_distinct_references(records), sections


def _workspaces(rows: SourceRows) -> list[SourceRecord]:
    entries = rows.registry.workspaces
    reject_workspace_suffix_collisions([(short_suffix(entry.workspace_id), entry.workspace_id) for entry in entries])
    return [rows.workspace(entry) for entry in entries]


def _with_distinct_references(records: list[SourceRecord]) -> tuple[SourceRecord, ...]:
    """The rows, with every one refused whose reference another source has too: a command could not tell them apart."""
    owners: dict[str, set[str]] = {}
    for record in records:
        owners.setdefault(record.source_ref, set()).add(record.source_id)
    return tuple(
        record.refused(f'source_ref collides between {", ".join(sorted(owners[record.source_ref]))}')
        if len(owners[record.source_ref]) > 1 else record
        for record in records
    )


__all__ = ['SourceSnapshot', 'load_source_snapshot']
