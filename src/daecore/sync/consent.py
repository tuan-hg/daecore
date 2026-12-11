"""Shared native-source consent and disconnect transactions.

Installation and ``sync connect`` grant consent through this planner, and a
sync grants it for an enabled workspace's own memory, which registering the
folder already approved. Disconnect revokes recall eligibility before mirror
cleanup. Expensive discovery and import run outside the consent writer lock.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from daecore.memory.consent import (
    LIFECYCLE_CURRENT,
    LIFECYCLE_DISCONNECTED,
    LIFECYCLE_DISCONNECTING,
    LIFECYCLE_PENDING,
    SourceConsentError,
    source_transition_guard,
)
from daecore.memory.native_providers import provider_for_kind
from daecore.sync.identity import consent_identity_fields
from daecore.sync.recorded_sources import RecordedSource


@dataclass(frozen=True)
class ConnectPlan:
    source_ref: str
    source_id: str
    consent_key: str
    kind: str
    paths: tuple[str, ...]
    segments: tuple[tuple[str, str], ...]
    workspace_id: str | None
    display_attribution: str
    already_current: bool
    mirror_path: str
    consent_revision: str
    fingerprint: str
    file_count: int | None = None
    scan_complete: bool | None = None


@dataclass(frozen=True)
class DisconnectPlan:
    source_ref: str
    source_id: str
    consent_key: str
    kind: str
    paths: tuple[str, ...]
    segments: tuple[tuple[str, str], ...]
    workspace_id: str | None
    display_attribution: str
    already_disconnected: bool
    mirror_path: str
    consent_revision: str
    fingerprint: str
    record_ids: tuple[str, ...] = ()

    @property
    def record_count(self) -> int:
        return len(self.record_ids)


@dataclass
class ConsentOutcome:
    plan: ConnectPlan | DisconnectPlan
    reconciled: bool
    lifecycle: str
    detail: str
    errors: list[str] = field(default_factory=list)
    # False when only the user can clear the errors, so connecting again would meet them again.
    retry_helps: bool = True


def plan_connect(source_ref: str) -> ConnectPlan:
    """Resolve exactly one displayed source_ref for later consent."""
    plan, _sources = _build_connect_plan(source_ref)
    return plan


def _build_connect_plan(source_ref: str) -> tuple[ConnectPlan, list[Any]]:
    resolved = _resolve_native(
        source_ref,
        require_discovery_for_new=True,
        read_mirror_count=False,
    )
    already_current = (
        resolved.enabled
        and resolved.lifecycle == LIFECYCLE_CURRENT
        and bool(resolved.last_indexed_at)
        and resolved.readable
        and resolved.scan_complete
    )
    sources: list[Any] = []
    if not already_current:
        sources = _live_sources(resolved)
        resolved = replace(resolved, **_live_source_state(sources))
    fingerprint = _fingerprint(
        'connect',
        resolved.source_ref,
        resolved.source_id,
        resolved.paths,
        resolved.segments,
        resolved.file_count,
        resolved.scan_complete,
        resolved.lifecycle,
        resolved.consent_revision,
    )
    plan = ConnectPlan(
        source_ref=resolved.source_ref,
        source_id=resolved.source_id,
        consent_key=resolved.consent_key,
        kind=resolved.kind,
        paths=resolved.paths,
        segments=resolved.segments,
        workspace_id=resolved.workspace_id,
        display_attribution=resolved.display,
        already_current=already_current,
        mirror_path=resolved.mirror_path,
        consent_revision=resolved.consent_revision,
        fingerprint=fingerprint,
        file_count=resolved.file_count,
        scan_complete=resolved.scan_complete,
    )
    return plan, sources


def plan_disconnect(source_ref: str) -> DisconnectPlan:
    """Resolve a persisted native identity even when the origin is missing."""
    resolved = _resolve_native(
        source_ref,
        require_discovery_for_new=False,
        read_mirror_count=True,
    )
    record_ids = tuple(resolved.record_ids or ())
    already = (
        resolved.lifecycle == LIFECYCLE_DISCONNECTED
        and not record_ids
    )
    fingerprint = _fingerprint(
        'disconnect',
        resolved.source_ref,
        resolved.source_id,
        resolved.paths,
        resolved.segments,
        record_ids,
        resolved.lifecycle,
        resolved.consent_revision,
    )
    return DisconnectPlan(
        source_ref=resolved.source_ref,
        source_id=resolved.source_id,
        consent_key=resolved.consent_key,
        kind=resolved.kind,
        paths=resolved.paths,
        segments=resolved.segments,
        workspace_id=resolved.workspace_id,
        display_attribution=resolved.display,
        already_disconnected=already,
        mirror_path=resolved.mirror_path,
        consent_revision=resolved.consent_revision,
        fingerprint=fingerprint,
        record_ids=record_ids,
    )


def _revalidate_connect(plan: ConnectPlan) -> tuple[ConnectPlan, list[Any]]:
    current, sources = _build_connect_plan(plan.source_ref)
    if current.fingerprint != plan.fingerprint:
        raise SourceConsentError(
            f'source {plan.source_ref} changed after the plan was displayed; rerun the command'
        )
    return current, sources


def _revalidate_disconnect(plan: DisconnectPlan) -> DisconnectPlan:
    current = plan_disconnect(plan.source_ref)
    if current.fingerprint != plan.fingerprint:
        raise SourceConsentError(
            f'source {plan.source_ref} changed after the plan was displayed; rerun the command'
        )
    return current


def apply_connect(plan: ConnectPlan) -> ConsentOutcome:
    """Grant consent if needed, then perform the first or unfinished mirror."""
    with source_transition_guard(plan.source_id):
        plan, sources = _revalidate_connect(plan)
        if plan.already_current:
            return ConsentOutcome(
                plan=plan,
                reconciled=True,
                lifecycle=LIFECYCLE_CURRENT,
                detail='already consented and current',
            )
        _write_consent(
            plan,
            enabled=True,
            lifecycle=LIFECYCLE_PENDING,
            expected_revision=plan.consent_revision,
        )
        try:
            report = _import_sources(sources)
        except Exception as exc:  # noqa: BLE001 - consent already committed
            return ConsentOutcome(
                plan=_named_now(plan),
                reconciled=False,
                lifecycle=LIFECYCLE_PENDING,
                detail=f'consent committed; initial reconciliation failed: {exc}',
                errors=[str(exc)],
            )
        # A source that took back the identity its kept memory carries can have a new name.
        plan = _named_now(plan)
        errors = [str(error) for error in getattr(report, 'errors', ()) or ()]
        if int(getattr(report, 'transient_unavailable_sources', 0) or 0):
            errors.append('some memory folders could not be fully read')
        if errors:
            return ConsentOutcome(
                plan=plan,
                reconciled=False,
                lifecycle=LIFECYCLE_PENDING,
                detail='consent committed; initial reconciliation is incomplete',
                errors=errors,
                retry_helps=any(error not in report.needs_user for error in errors),
            )
        try:
            current = _consent_entry(plan.consent_key)
        except SourceConsentError as exc:
            return ConsentOutcome(
                plan=plan,
                reconciled=False,
                lifecycle=LIFECYCLE_PENDING,
                detail='initial mirror completed; its final state could not be confirmed',
                errors=[str(exc)],
            )
        if current.get('enabled') is not True or current.get('lifecycle') != LIFECYCLE_CURRENT:
            raise SourceConsentError(
                f'source {plan.source_ref} changed while its mirror was being built; '
                'rerun the command'
            )
        # A size refusal is a warning: the source is current without that item.
        skipped = ''.join(f'; skipped {item}' for item in getattr(report, 'skipped', ()) or ())
        return ConsentOutcome(
            plan=plan,
            reconciled=True,
            lifecycle=LIFECYCLE_CURRENT,
            detail='consented and mirrored' + skipped,
        )


def _named_now(plan: ConnectPlan) -> ConnectPlan:
    """The plan under the identity its consent names now, which reattaching kept memory can change."""
    from daecore.memory.consent import consent_state

    try:
        entry = consent_state().get(plan.consent_key) or {}
    except Exception:  # noqa: BLE001 - the outcome keeps the name it planned; its own error says why
        return plan
    if entry.get('source_id') and entry.get('source_ref'):
        return replace(plan, source_id=entry['source_id'], source_ref=entry['source_ref'])
    return plan


def apply_disconnect(plan: DisconnectPlan) -> ConsentOutcome:
    """Revoke eligibility first, then remove only Daecore's mirror."""
    with source_transition_guard(plan.source_id):
        plan = _revalidate_disconnect(plan)
        if plan.already_disconnected:
            return ConsentOutcome(
                plan=plan,
                reconciled=True,
                lifecycle=LIFECYCLE_DISCONNECTED,
                detail='already disconnected with no residue',
            )
        transition_revision = _write_consent(
            plan,
            enabled=False,
            lifecycle=LIFECYCLE_DISCONNECTING,
            expected_revision=plan.consent_revision,
        )
        try:
            _delete_mirror(plan)
        except Exception as exc:  # noqa: BLE001 - never restore consent
            return ConsentOutcome(
                plan=plan,
                reconciled=False,
                lifecycle=LIFECYCLE_DISCONNECTING,
                detail=f'consent revoked; mirror cleanup is incomplete: {exc}',
                errors=[str(exc)],
            )
        try:
            _write_consent(
                plan,
                enabled=False,
                lifecycle=LIFECYCLE_DISCONNECTED,
                expected_revision=transition_revision,
            )
        except SourceConsentError as exc:
            return ConsentOutcome(
                plan=plan,
                reconciled=False,
                lifecycle=LIFECYCLE_DISCONNECTING,
                detail='mirror removed; disconnect status is still pending confirmation',
                errors=[str(exc)],
            )
        return ConsentOutcome(
            plan=plan,
            reconciled=True,
            lifecycle=LIFECYCLE_DISCONNECTED,
            detail='disconnected; original source files were not changed',
        )


def unfinished_disconnections() -> tuple[str, ...]:
    """The references of sources whose consent is revoked but whose mirror remains."""
    from daecore.memory.consent import consent_state

    return tuple(
        str(entry['source_ref']) for entry in consent_state().values()
        if entry.get('lifecycle') == LIFECYCLE_DISCONNECTING
    )


def retire_gone_sources(consent_keys: Iterable[str]) -> list[str]:
    """Disconnect each source whose every folder outlived the wait; return what failed.

    With its folders gone this is an ordinary disconnect: the mirror goes, the
    entry stands as a decision, and a folder that returns waits for `sync connect`.
    The report that named a source can be stale by now, so its absence is proved
    again under the lock that admits the disconnection. A disconnection that
    stopped partway finishes here first, because import no longer selects it and
    nothing else comes back to it.
    """
    from daecore.memory.consent import consent_state

    errors: list[str] = []
    for source_ref in unfinished_disconnections():
        errors.extend(apply_disconnect(plan_disconnect(source_ref)).errors)
    entries = consent_state()
    for consent_key in consent_keys:
        entry = entries.get(consent_key)
        if entry is None:
            continue
        with source_transition_guard(entry['source_id']):
            if _every_folder_gone(consent_key):
                errors.extend(apply_disconnect(plan_disconnect(entry['source_ref'])).errors)
    return errors


def _every_folder_gone(consent_key: str) -> bool:
    from daecore.memory.consent import consent_state
    from daecore.memory.native_folders import settle_folders
    from daecore.memory.native_import import (
        consented_native_memory_routes,
        refresh_native_memory_source,
    )

    routes = [
        refresh_native_memory_source(route)
        for route in consented_native_memory_routes() if route.consent_key == consent_key
    ]
    settled = settle_folders(routes, consent_state())
    return bool(settled) and all(
        route.absence is not None and route.absence.expired for route in settled
    )


def grant_install_sources(sources: list[Any], *, names: dict[str, str] | None = None) -> None:
    """Persist first-time installation consent as one atomic pending transition."""
    from daecore.memory.consent import (
        consent_state,
        consent_write_guard,
        save_consent_entries,
    )

    if not sources:
        return
    with consent_write_guard():
        entries = consent_state()
        if any(source.consent_key in entries for source in sources):
            raise SourceConsentError(
                'installation consent changed after source selection; rerun install'
            )
        _add_entries(entries, sources, names=names, enabled=True, lifecycle=LIFECYCLE_PENDING)
        save_consent_entries(entries)


def decline_install_sources(sources: list[Any], *, names: dict[str, str] | None = None) -> None:
    """Record sources a person left unticked, so nothing connects them on its own later."""
    from daecore.memory.consent import (
        consent_state,
        consent_write_guard,
        save_consent_entries,
    )

    if not sources:
        return
    with consent_write_guard():
        entries = consent_state()
        connected = sorted(
            str(entries[key].get('source_ref'))
            for key in {source.consent_key for source in sources}
            if entries.get(key, {}).get('enabled') is True
        )
        if connected:
            raise SourceConsentError(
                f"{', '.join(connected)} connected while setup was open, so leaving it "
                'unticked did not apply; use `daecore sync disconnect` to remove it'
            )
        undecided = [source for source in sources if source.consent_key not in entries]
        if undecided:
            _add_entries(entries, undecided, names=names, enabled=False, lifecycle=LIFECYCLE_DISCONNECTED)
            save_consent_entries(entries)


def connect_registered_workspaces(sources: list[Any], registry: Any | None) -> tuple[str, ...]:
    """Connect workspace memory nobody has decided about, and return the keys connected.

    Registering a folder already said yes to that project, so its agent memory
    takes no second approval. Any existing entry is a decision, a disconnection
    included, and stands. That covers every folder it lists, even after
    regrouping gives one a new key: connecting it would override a no or mirror
    the folder twice. Disabling a workspace pauses it, so it connects nothing.
    Folders outside a workspace keep waiting for a person.
    """
    from daecore.memory.consent import (
        consent_state,
        consent_write_guard,
        save_consent_entries,
    )
    from daecore.workspace.identity import root_key

    workspaces = registry.enabled_workspaces() if registry is not None else ()
    names = {entry.workspace_id: entry.display_name for entry in workspaces}
    with consent_write_guard():
        entries = consent_state()
        listed = {
            root_key(path)
            for entry in entries.values()
            for path in entry.get('source_paths') or ()
        }
        undecided = [
            source for source in sources
            if source.workspace_id in names and source.consent_key not in entries
        ]
        held = {source.consent_key for source in undecided if root_key(source.path) in listed}
        keys = {source.consent_key for source in undecided if source.files} - held
        if keys:
            _add_entries(
                entries,
                [source for source in sources if source.consent_key in keys],
                names=names,
                enabled=True,
                lifecycle=LIFECYCLE_PENDING,
            )
            save_consent_entries(entries)
    return tuple(sorted(keys))


def _add_entries(
    entries: dict[str, dict[str, Any]],
    sources: list[Any],
    *,
    names: dict[str, str] | None,
    enabled: bool,
    lifecycle: str,
) -> None:
    """Add one new consent entry per source; the caller holds the write guard and saves."""
    from daecore.sync.discovery import read_native_discovery

    labels = names or {}
    grouped: dict[str, list[Any]] = {}
    for source in sources:
        grouped.setdefault(source.consent_key, []).append(source)
    discovered = {row.consent_key: row for row in read_native_discovery()}
    for consent_key, source_group in grouped.items():
        source = source_group[0]
        paths = tuple(sorted({str(item.path) for item in source_group}))
        segments = tuple(sorted(
            (str(item.path), str(getattr(item, 'segment_key', '')))
            for item in source_group
        ))
        identity = consent_identity_fields(
            kind=source.kind,
            consent_key=consent_key,
            workspace_display=labels.get(source.workspace_id or ''),
            workspace_id=source.workspace_id,
            existing=({'source_id': discovered[consent_key].source_id,
                       'source_ref': discovered[consent_key].source_ref} if consent_key in discovered else None),
        )
        entries[consent_key] = _next_consent_entry(
            ConnectPlan(
                source_ref=identity['source_ref'],
                source_id=identity['source_id'],
                consent_key=consent_key,
                kind=source.kind,
                paths=paths,
                segments=segments,
                workspace_id=source.workspace_id,
                display_attribution=labels.get(
                    source.workspace_id or '',
                    provider_for_kind(source.kind).display_name,
                ),
                already_current=False,
                mirror_path=_mirror_label(source.kind, paths),
                consent_revision=_entry_revision(None),
                fingerprint='',
                file_count=sum(len(item.files) for item in source_group),
            ),
            previous={},
            enabled=enabled,
            lifecycle=lifecycle,
        )


@dataclass(frozen=True)
class _Resolved:
    """The source one displayed source_ref names, with what a plan needs to know about it."""

    source_ref: str
    source_id: str
    consent_key: str
    kind: str
    paths: tuple[str, ...]
    segments: tuple[tuple[str, str], ...]
    workspace_id: Any
    display: str
    enabled: bool
    lifecycle: Any
    last_indexed_at: Any
    readable: bool
    scan_complete: bool
    file_count: int | None
    record_ids: tuple[str, ...]
    mirror_path: str
    consent_revision: str


def _resolve_native(
    source_ref: str,
    *,
    require_discovery_for_new: bool,
    read_mirror_count: bool,
) -> _Resolved:
    _reject_non_ref(source_ref)
    names, consent, scans = _read_records()
    _refuse_conflicting_identities(consent, scans)
    entry, scan = _match_source_ref(source_ref, consent, scans)
    if entry is None:
        if require_discovery_for_new and not scan.readable:
            raise _no_readable_discovery(source_ref)
        return _Resolved(
            source_ref=scan.source_ref,
            source_id=scan.source_id,
            consent_key=scan.consent_key,
            kind=scan.kind,
            paths=scan.paths,
            segments=scan.segments,
            workspace_id=scan.workspace_id,
            display=names.get(scan.workspace_id or '', provider_for_kind(scan.kind).display_name),
            enabled=False,
            lifecycle=None,
            last_indexed_at=None,
            readable=scan.readable,
            scan_complete=scan.scan_complete,
            file_count=scan.file_count,
            record_ids=(),
            mirror_path=_mirror_label(scan.kind, scan.paths),
            consent_revision=_entry_revision(None),
        )
    recorded = RecordedSource(entry['consent_key'], entry=entry, scan=scan)
    # Reconnecting reads what is there now: a disconnected source has no mirror to keep.
    paths, segments = recorded.folders_to_plan(
        reconnecting=require_discovery_for_new and entry.get('lifecycle') == LIFECYCLE_DISCONNECTED,
    )
    record_ids = _mirror_record_ids(entry['consent_key']) if read_mirror_count else ()
    # A pathless disconnection may recover workspace attribution from matching
    # local discovery when the operator reconnects that live source.
    workspace_id = recorded.workspace_to_plan
    kind = str(entry.get('kind') or '')
    return _Resolved(
        source_ref=entry['source_ref'],
        source_id=entry['source_id'],
        consent_key=entry['consent_key'],
        kind=kind,
        paths=paths,
        segments=segments,
        workspace_id=workspace_id,
        display=names.get(str(workspace_id or ''), provider_for_kind(kind).display_name),
        enabled=entry.get('enabled') is True,
        lifecycle=entry.get('lifecycle'),
        last_indexed_at=entry.get('last_indexed_at'),
        readable=bool(scan.readable) if scan is not None else False,
        scan_complete=bool(scan.scan_complete) if scan is not None else False,
        file_count=scan.file_count if scan is not None else None,
        record_ids=record_ids,
        mirror_path=_mirror_label(kind, paths),
        consent_revision=_entry_revision(entry),
    )


def _read_records() -> tuple[dict[str, str], dict[str, dict[str, Any]], tuple[Any, ...]]:
    """Workspace names, consent and the last scan, or one refusal when any cannot be read."""
    from daecore.memory.consent import NativeConsentError, consent_state
    from daecore.sync.discovery import NativeDiscoveryError, read_native_discovery
    from daecore.workspace.registry import load_registry

    try:
        registry = load_registry()
        consent = consent_state()
        scans = read_native_discovery()
    except (NativeConsentError, NativeDiscoveryError, OSError, ValueError) as exc:
        raise SourceConsentError(
            f'native source state is unavailable: {exc}'
        ) from exc
    names = {
        entry.workspace_id: entry.display_name
        for entry in (registry.workspaces if registry is not None else ())
    }
    return names, consent, scans


def _refuse_conflicting_identities(consent: dict[str, dict[str, Any]], scans: tuple[Any, ...]) -> None:
    for scan in scans:
        if RecordedSource(scan.consent_key, entry=consent.get(scan.consent_key), scan=scan).identities_conflict:
            raise SourceConsentError(
                f'source {scan.consent_key!r} has conflicting persisted identities; '
                'run `daecore doctor` before changing its consent'
            )


def _match_source_ref(
    source_ref: str,
    consent: dict[str, dict[str, Any]],
    scans: tuple[Any, ...],
) -> tuple[dict[str, Any] | None, Any]:
    """The one consent entry and the one scan row a source_ref names; at least one exists."""
    consent_matches = [
        {**entry, 'consent_key': key} for key, entry in consent.items() if entry['source_ref'] == source_ref
    ]
    scan_matches = [row for row in scans if row.source_ref == source_ref]
    matched_ids = {str(entry['source_id']) for entry in consent_matches}
    matched_ids.update(row.source_id for row in scan_matches)
    if len(matched_ids) > 1 or len(consent_matches) > 1 or len(scan_matches) > 1:
        raise SourceConsentError(
            f'source_ref {source_ref!r} is ambiguous; run `daecore sources` '
            'to inspect the invalid source identities'
        )
    if not consent_matches and not scan_matches:
        raise SourceConsentError(f'unknown source_ref {source_ref!r}')
    return (consent_matches[0] if consent_matches else None), (scan_matches[0] if scan_matches else None)


def _no_readable_discovery(source_ref: str) -> SourceConsentError:
    return SourceConsentError(
        f'source {source_ref} has no current readable discovery; '
        'rerun after the source is visible'
    )


def _live_sources(resolved: _Resolved) -> list[Any]:
    from daecore.memory.consent import NativeConsentError
    from daecore.memory.native_import import NativeMemorySource, refresh_native_memory_source

    try:
        persisted_segments = dict(resolved.segments)
        refreshed = [
            refresh_native_memory_source(
                NativeMemorySource(
                    kind=resolved.kind,
                    path=Path(path),
                    files=(),
                    consent_key=resolved.consent_key,
                    workspace_id=resolved.workspace_id,
                    readable=True,
                    segment_key=str(persisted_segments[path]),
                )
            )
            for path in resolved.paths
        ]
    except SourceConsentError:
        raise
    except (KeyError, NativeConsentError, OSError, ValueError) as exc:
        raise SourceConsentError(
            f'source {resolved.source_ref} could not be refreshed: {exc}'
        ) from exc
    if not refreshed or not any(source.readable for source in refreshed):
        raise SourceConsentError(
            f'source {resolved.source_ref} is not currently readable'
        )
    return refreshed


def _live_source_state(sources: list[Any]) -> dict[str, Any]:
    if not sources or not any(source.readable for source in sources):
        raise SourceConsentError('the selected native source is not currently readable')
    consent_keys = {str(source.consent_key) for source in sources}
    kinds = {str(source.kind) for source in sources}
    workspace_ids = {source.workspace_id for source in sources}
    if len(consent_keys) != 1 or len(kinds) != 1 or len(workspace_ids) != 1:
        raise SourceConsentError(
            'native source discovery returned an inconsistent logical source'
        )
    paths = tuple(sorted({str(source.path) for source in sources}))
    segments = tuple(sorted(
        (str(source.path), str(source.segment_key))
        for source in sources
    ))
    if len(paths) != len(sources) or len(segments) != len(sources):
        raise SourceConsentError(
            'native source discovery returned the same path more than once'
        )
    return {
        'kind': next(iter(kinds)),
        'paths': paths,
        'segments': segments,
        'workspace_id': next(iter(workspace_ids)),
        'readable': all(source.readable for source in sources),
        'scan_complete': all(source.scan_complete for source in sources),
        'file_count': sum(len(source.files) for source in sources),
    }


def _write_consent(
    plan: ConnectPlan | DisconnectPlan,
    *,
    enabled: bool,
    lifecycle: str,
    expected_revision: str,
    imported_count: int | None = None,
) -> str:
    from daecore.memory.consent import (
        NativeConsentError,
        consent_write_guard,
        save_consent_entries,
    )
    from daecore.memory.consent import consent_state as _consent_state
    from daecore.sync.discovery import NativeDiscoveryError, read_native_discovery

    consent_state = _consent_state

    try:
        with consent_write_guard():
            entries = consent_state()
            previous = dict(entries.get(plan.consent_key) or {})
            if _entry_revision(previous or None) != expected_revision:
                raise SourceConsentError(
                    f'source {plan.source_ref} changed after the plan was displayed; '
                    'rerun the command'
                )
            if not previous and enabled:
                # Discovery owns the identity until this first grant. Its
                # writer takes this same lock, so preflight cannot go stale
                # between this check and consent publication.
                discovered = next(
                    (row for row in read_native_discovery() if row.consent_key == plan.consent_key), None,
                )
                if discovered is None or (
                    discovered.source_id, discovered.source_ref,
                ) != (plan.source_id, plan.source_ref):
                    raise SourceConsentError(
                        f'source {plan.source_ref} changed after the plan was displayed; '
                        'rerun the command'
                    )
            entry = _next_consent_entry(
                plan,
                previous=previous,
                enabled=enabled,
                lifecycle=lifecycle,
                imported_count=imported_count,
            )
            entries[plan.consent_key] = entry
            save_consent_entries(entries)
            return _entry_revision(entry)
    except SourceConsentError:
        raise
    except (NativeConsentError, NativeDiscoveryError, OSError, TimeoutError) as exc:
        raise SourceConsentError(
            f'consent state for {plan.source_ref} could not be updated: {exc}'
        ) from exc


def _next_consent_entry(
    plan: ConnectPlan | DisconnectPlan,
    *,
    previous: dict[str, Any],
    enabled: bool,
    lifecycle: str,
    imported_count: int | None = None,
) -> dict[str, Any]:
    from daecore.memory.consent import utc_timestamp

    identity = consent_identity_fields(
        kind=plan.kind,
        consent_key=plan.consent_key,
        workspace_display=plan.display_attribution,
        workspace_id=plan.workspace_id,
        existing={**previous, 'source_id': plan.source_id, 'source_ref': plan.source_ref},
    )
    now = utc_timestamp()
    entry = {
        **previous,
        **identity,
        'kind': plan.kind,
        'enabled': bool(enabled),
        'source_paths': list(plan.paths),
        'source_segments': dict(plan.segments),
        'workspace_id': plan.workspace_id,
        'consent_key': plan.consent_key,
        'lifecycle': lifecycle,
        'consented_at': previous.get('consented_at') or now,
        'updated_at': now,
    }
    if imported_count is not None:
        entry['imported_count'] = imported_count
        entry['last_indexed_at'] = now
    if lifecycle == LIFECYCLE_DISCONNECTED:
        entry['disconnected_at'] = now
        entry['imported_count'] = 0
    else:
        entry.pop('disconnected_at', None)
    return entry


def _import_sources(sources: list[Any]):
    from daecore.config import load_config
    from daecore.sync.reattach import import_native_sources

    return import_native_sources(load_config(), sources)


def _delete_mirror(plan: DisconnectPlan) -> None:
    from daecore.config import load_config
    from daecore.memory.native_import import remove_native_mirror

    remove_native_mirror(load_config(), plan.consent_key, plan.record_ids)


def _mirror_record_ids(consent_key: str) -> tuple[str, ...]:
    try:
        from daecore.config import load_config
        from daecore.memory.native_import import native_mirror_record_ids

        return native_mirror_record_ids(load_config(), consent_key)
    except Exception as exc:  # noqa: BLE001 - deletion requires exact inventory
        raise SourceConsentError(
            f'native mirror inventory is unavailable: {exc}'
        ) from exc


def _reject_non_ref(source_ref: str) -> None:
    if not source_ref or source_ref.startswith(('imported:', 'src_')):
        raise SourceConsentError(
            'connect accepts only the exact displayed source_ref, never an internal key'
        )
    if source_ref.startswith(('/', '\\', '.')):
        raise SourceConsentError(
            'connect accepts only the exact displayed source_ref, never a path'
        )
    if (
        len(source_ref) >= 2
        and source_ref[1] == ':'
        and source_ref[0].isalpha()
        and (len(source_ref) == 2 or source_ref[2] in {'/', '\\'})
    ):
        raise SourceConsentError(
            'connect accepts only the exact displayed source_ref, never a path'
        )


def _mirror_label(kind: str, paths: tuple[str, ...]) -> str:
    label = provider_for_kind(kind).display_name
    if not paths:
        return f'{label} mirror'
    if len(paths) == 1:
        return f'{label} mirror of {paths[0]}'
    return f'{label} mirror of {len(paths)} workspace directories'


def _entry_revision(entry: dict[str, Any] | None) -> str:
    if not entry:
        return 'missing'
    encoded = json.dumps(entry, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


def _consent_entry(consent_key: str) -> dict[str, Any]:
    from daecore.memory.consent import NativeConsentError, consent_state

    try:
        return dict(consent_state().get(consent_key) or {})
    except (NativeConsentError, OSError) as exc:
        raise SourceConsentError(
            f'native consent state could not be confirmed: {exc}'
        ) from exc


def _fingerprint(*parts: Any) -> str:
    encoded = json.dumps(
        parts,
        sort_keys=True,
        separators=(',', ':'),
    ).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


__all__ = [
    'ConnectPlan',
    'ConsentOutcome',
    'DisconnectPlan',
    'apply_connect',
    'apply_disconnect',
    'grant_install_sources',
    'plan_connect',
    'plan_disconnect',
    'retire_gone_sources',
    'unfinished_disconnections',
]
