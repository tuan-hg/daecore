"""Shared native-source consent and disconnect transactions.

Installation and ``sync connect`` grant consent through this planner.
Disconnect revokes recall eligibility before mirror cleanup. Expensive
discovery and import run outside the consent writer lock.
"""
from __future__ import annotations

import hashlib
import json
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from daecore.memory.native_import.providers import provider_for_kind
from daecore.sync.identity import consent_identity_fields
from daecore.sync.snapshot import (
    LIFECYCLE_CURRENT,
    LIFECYCLE_DISCONNECTED,
    LIFECYCLE_DISCONNECTING,
    LIFECYCLE_PENDING,
    LIFECYCLE_TRANSFERRED,
)


class SourceConsentError(ValueError):
    """A connect or disconnect plan cannot be formed or applied."""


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


_SOURCE_TRANSITION_LOCKS_GUARD = threading.Lock()
_SOURCE_TRANSITION_LOCKS: dict[str, threading.RLock] = {}
_SOURCE_TRANSITION_LOCAL = threading.local()


def imported_record_is_eligible(record: Any, state: dict[str, dict[str, Any]] | None = None) -> bool:
    """Recall eligibility for one imported record follows current consent."""
    from daecore.memory.coordinates import Origin

    if getattr(record, 'origin', None) is not Origin.IMPORTED:
        return True
    metadata = getattr(record, 'metadata', None) or {}
    consent_key = metadata.get('_daecore_source_consent_key')
    if not isinstance(consent_key, str) or not consent_key:
        return False
    from daecore.memory.native_import import consent_state

    entry = (state if state is not None else consent_state()).get(consent_key)
    if entry is None:
        return False
    lifecycle = entry.get('lifecycle')
    if lifecycle == LIFECYCLE_TRANSFERRED:
        # Retention and recall were authorized by the transfer. This is
        # historical evidence, not consent to any source on this machine.
        return True
    if entry.get('enabled') is not True:
        return False
    return lifecycle not in {LIFECYCLE_DISCONNECTING, LIFECYCLE_DISCONNECTED}


def filter_consent_eligible_records(records: list[Any]) -> list[Any]:
    """Filter one record population with at most one consent-ledger read."""
    from daecore.memory.coordinates import Origin

    if not any(getattr(record, 'origin', None) is Origin.IMPORTED for record in records):
        return records
    from daecore.memory.native_import import consent_state

    state = consent_state()
    return [
        record
        for record in records
        if imported_record_is_eligible(record, state)
    ]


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
    already = resolved['enabled'] and resolved['lifecycle'] not in {
        LIFECYCLE_DISCONNECTING,
        LIFECYCLE_DISCONNECTED,
    }
    already_current = (
        already
        and bool(resolved.get('last_indexed_at'))
        and resolved.get('readable', True)
        and resolved.get('scan_complete', True)
    )
    sources: list[Any] = []
    if not already_current:
        sources = _live_sources(resolved)
        live = _live_source_state(sources)
        resolved.update(live)
    fingerprint = _fingerprint(
        'connect',
        resolved['source_ref'],
        resolved['source_id'],
        resolved['paths'],
        resolved['segments'],
        resolved.get('file_count'),
        resolved.get('scan_complete'),
        resolved.get('lifecycle'),
        resolved['consent_revision'],
    )
    plan = ConnectPlan(
        source_ref=resolved['source_ref'],
        source_id=resolved['source_id'],
        consent_key=resolved['consent_key'],
        kind=resolved['kind'],
        paths=resolved['paths'],
        segments=resolved['segments'],
        workspace_id=resolved.get('workspace_id'),
        display_attribution=resolved['display'],
        already_current=already_current,
        mirror_path=resolved['mirror_path'],
        consent_revision=resolved['consent_revision'],
        fingerprint=fingerprint,
        file_count=resolved.get('file_count'),
        scan_complete=resolved.get('scan_complete'),
    )
    return plan, sources


def plan_disconnect(source_ref: str) -> DisconnectPlan:
    """Resolve a persisted native identity even when the origin is missing."""
    resolved = _resolve_native(
        source_ref,
        require_discovery_for_new=False,
        read_mirror_count=True,
    )
    record_ids = tuple(resolved.get('record_ids') or ())
    already = (
        resolved.get('lifecycle') == LIFECYCLE_DISCONNECTED
        and not record_ids
    )
    fingerprint = _fingerprint(
        'disconnect',
        resolved['source_ref'],
        resolved['source_id'],
        resolved['paths'],
        resolved['segments'],
        record_ids,
        resolved.get('lifecycle'),
        resolved['consent_revision'],
    )
    return DisconnectPlan(
        source_ref=resolved['source_ref'],
        source_id=resolved['source_id'],
        consent_key=resolved['consent_key'],
        kind=resolved['kind'],
        paths=resolved['paths'],
        segments=resolved['segments'],
        workspace_id=resolved.get('workspace_id'),
        display_attribution=resolved['display'],
        already_disconnected=already,
        mirror_path=resolved['mirror_path'],
        consent_revision=resolved['consent_revision'],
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
    with _source_transition_guard(plan.source_id):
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
                plan=plan,
                reconciled=False,
                lifecycle=LIFECYCLE_PENDING,
                detail=f'consent committed; initial reconciliation failed: {exc}',
                errors=[str(exc)],
            )
        errors = [str(error) for error in getattr(report, 'errors', ()) or ()]
        if int(getattr(report, 'skipped_oversize', 0) or 0):
            errors.append(
                f'{int(report.skipped_oversize)} native-memory item(s) exceeded the size limit'
            )
        if int(getattr(report, 'transient_unavailable_sources', 0) or 0):
            errors.append('one or more native-memory directories could not be fully read')
        if errors:
            return ConsentOutcome(
                plan=plan,
                reconciled=False,
                lifecycle=LIFECYCLE_PENDING,
                detail='consent committed; initial reconciliation is incomplete',
                errors=errors,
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
        return ConsentOutcome(
            plan=plan,
            reconciled=True,
            lifecycle=LIFECYCLE_CURRENT,
            detail='consented and mirrored',
        )


def apply_disconnect(plan: DisconnectPlan) -> ConsentOutcome:
    """Revoke eligibility first, then remove only Daecore's mirror."""
    with _source_transition_guard(plan.source_id):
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


def grant_install_sources(sources: list[Any], *, names: dict[str, str] | None = None) -> None:
    """Persist first-time installation consent as one atomic pending transition."""
    from daecore.memory.native_import import consent_state
    from daecore.memory.native_import.consent import (
        _consent_write_guard,
        _save_consent_entries,
    )

    labels = names or {}
    grouped: dict[str, list[Any]] = {}
    for source in sources:
        grouped.setdefault(source.consent_key, []).append(source)
    if not grouped:
        return
    with _consent_write_guard():
        entries = consent_state()
        plans: list[ConnectPlan] = []
        for consent_key, source_group in grouped.items():
            if consent_key in entries:
                raise SourceConsentError(
                    'installation consent changed after source selection; rerun install'
                )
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
            )
            plans.append(ConnectPlan(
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
            ))
        for plan in plans:
            entries[plan.consent_key] = _next_consent_entry(
                plan,
                previous={},
                enabled=True,
                lifecycle=LIFECYCLE_PENDING,
            )
        _save_consent_entries(entries)


def _resolve_native(
    source_ref: str,
    *,
    require_discovery_for_new: bool,
    read_mirror_count: bool,
) -> dict[str, Any]:
    _reject_non_ref(source_ref)
    from daecore.memory.native_import import NativeConsentError, consent_state
    from daecore.sync.discovery import NativeDiscoveryError, read_native_discovery
    from daecore.sync.identity import is_transferred_family_key
    from daecore.workspace.registry import load_registry

    try:
        registry = load_registry()
        consent = consent_state()
        discovery_rows = read_native_discovery()
    except (NativeConsentError, NativeDiscoveryError, OSError, ValueError) as exc:
        raise SourceConsentError(
            f'native source state is unavailable: {exc}'
        ) from exc
    names = {
        entry.workspace_id: entry.display_name
        for entry in (registry.workspaces if registry is not None else ())
    }
    for row in discovery_rows:
        persisted = consent.get(row.consent_key)
        if persisted is not None and persisted.get('source_ref') != row.source_ref:
            raise SourceConsentError(
                f'source {row.consent_key!r} has conflicting persisted references; '
                'run `daecore sync` before changing its consent'
            )
    consent_matches: list[dict[str, Any]] = []
    for key, entry in consent.items():
        if is_transferred_family_key(key):
            identity = {
                'source_id': str(entry.get('source_id') or ''),
                'source_ref': str(entry.get('source_ref') or ''),
            }
        else:
            identity = consent_identity_fields(
                kind=str(entry.get('kind') or ''),
                consent_key=key,
                workspace_display=names.get(str(entry.get('workspace_id') or '')),
                workspace_id=entry.get('workspace_id') if isinstance(entry.get('workspace_id'), str) else None,
                existing=entry,
            )
        if identity['source_ref'] == source_ref:
            consent_matches.append({**entry, **identity, 'consent_key': key})
    matched_ids = {
        str(entry['source_id']) for entry in consent_matches
    }
    discovery_matches = [
        row for row in discovery_rows if row.source_ref == source_ref
    ]
    matched_ids.update(row.source_id for row in discovery_matches)
    if (
        len(matched_ids) > 1
        or len(consent_matches) > 1
        or len(discovery_matches) > 1
    ):
        raise SourceConsentError(
            f'source_ref {source_ref!r} is ambiguous; run `daecore sync status` '
            'to inspect the invalid source identities'
        )
    match_consent = consent_matches[0] if consent_matches else None
    match_discovery = discovery_matches[0] if discovery_matches else None
    if match_consent is None and match_discovery is None:
        raise SourceConsentError(f'unknown source_ref {source_ref!r}')
    if match_consent is not None and is_transferred_family_key(match_consent['consent_key']):
        if require_discovery_for_new:
            raise SourceConsentError(
                f'source {source_ref} is transferred history and cannot reconnect; '
                'connect the separately discovered local source shown by `daecore sync status`'
            )
    needs_local_discovery = match_consent is None
    if needs_local_discovery and require_discovery_for_new and (
        match_discovery is None or not match_discovery.readable
    ):
        raise SourceConsentError(
            f'source {source_ref} has no current readable discovery; '
            'rerun after the source is visible'
        )
    if match_consent is None:
        assert match_discovery is not None
        return {
            'source_ref': match_discovery.source_ref,
            'source_id': match_discovery.source_id,
            'consent_key': match_discovery.consent_key,
            'kind': match_discovery.kind,
            'paths': match_discovery.paths,
            'segments': match_discovery.segments,
            'workspace_id': match_discovery.workspace_id,
            'display': names.get(
                match_discovery.workspace_id or '',
                provider_for_kind(match_discovery.kind).display_name,
            ),
            'enabled': False,
            'lifecycle': None,
            'last_indexed_at': None,
            'readable': match_discovery.readable,
            'scan_complete': match_discovery.scan_complete,
            'file_count': match_discovery.file_count,
            'record_ids': (),
            'mirror_path': _mirror_label(match_discovery.kind, match_discovery.paths),
            'consent_revision': _entry_revision(None),
        }
    raw_paths = match_consent.get('source_paths')
    paths = tuple(
        str(path) for path in raw_paths
    ) if isinstance(raw_paths, list) else ()
    raw_segments = match_consent.get('source_segments')
    if not paths and match_discovery is not None:
        paths = match_discovery.paths
        segments = match_discovery.segments
    elif isinstance(raw_segments, dict):
        segments = tuple(sorted(
            (str(path), str(segment))
            for path, segment in raw_segments.items()
            if path in paths
        ))
    elif match_discovery is not None:
        segments = match_discovery.segments
    else:
        segments = tuple((path, '') for path in paths)
    readable = bool(match_discovery.readable) if match_discovery is not None else False
    scan_complete = (
        bool(match_discovery.scan_complete)
        if match_discovery is not None
        else False
    )
    record_ids = (
        _mirror_record_ids(match_consent['consent_key'])
        if read_mirror_count
        else ()
    )
    # A historical transferred family never gains local workspace attribution.
    # A pathless live-source disconnection may recover it from matching local
    # discovery when the operator reconnects that separate live source.
    workspace_id = match_consent.get('workspace_id')
    if (
        not is_transferred_family_key(match_consent['consent_key'])
        and (not isinstance(workspace_id, str) or not workspace_id)
        and match_discovery is not None
    ):
        workspace_id = match_discovery.workspace_id
    return {
        'source_ref': match_consent['source_ref'],
        'source_id': match_consent['source_id'],
        'consent_key': match_consent['consent_key'],
        'kind': str(match_consent.get('kind') or ''),
        'paths': paths,
        'segments': segments,
        'workspace_id': workspace_id,
        'display': names.get(
            str(workspace_id or ''),
            provider_for_kind(str(match_consent.get('kind') or '')).display_name,
        ),
        'enabled': match_consent.get('enabled') is True,
        'lifecycle': match_consent.get('lifecycle'),
        'last_indexed_at': match_consent.get('last_indexed_at'),
        'readable': readable,
        'scan_complete': scan_complete,
        'file_count': (
            match_discovery.file_count if match_discovery is not None else None
        ),
        'record_ids': record_ids,
        'mirror_path': _mirror_label(str(match_consent.get('kind') or ''), paths),
        'consent_revision': _entry_revision(match_consent),
    }


def _live_sources(resolved: dict[str, Any]) -> list[Any]:
    from daecore.memory.native_import import (
        NativeConsentError,
        NativeMemorySource,
        refresh_native_memory_source,
    )

    try:
        persisted_segments = dict(resolved['segments'])
        refreshed = [
            refresh_native_memory_source(
                NativeMemorySource(
                    kind=resolved['kind'],
                    path=Path(path),
                    files=(),
                    consent_key=resolved['consent_key'],
                    workspace_id=resolved.get('workspace_id'),
                    readable=True,
                    segment_key=str(persisted_segments[path]),
                )
            )
            for path in resolved['paths']
        ]
    except SourceConsentError:
        raise
    except (KeyError, NativeConsentError, OSError, ValueError) as exc:
        raise SourceConsentError(
            f"source {resolved['source_ref']} could not be refreshed: {exc}"
        ) from exc
    if not refreshed or not any(source.readable for source in refreshed):
        raise SourceConsentError(
            f"source {resolved['source_ref']} is not currently readable"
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
    from daecore.memory.native_import import NativeConsentError
    from daecore.memory.native_import import consent_state as _consent_state
    from daecore.memory.native_import.consent import (
        _consent_write_guard,
        _save_consent_entries,
    )

    consent_state = _consent_state

    try:
        with _consent_write_guard():
            entries = consent_state()
            previous = dict(entries.get(plan.consent_key) or {})
            if _entry_revision(previous or None) != expected_revision:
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
            _save_consent_entries(entries)
            return _entry_revision(entry)
    except SourceConsentError:
        raise
    except (NativeConsentError, OSError, TimeoutError) as exc:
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
    from daecore.memory.native_import.consent import _utc_now

    if previous.get('lifecycle') == LIFECYCLE_TRANSFERRED or str(plan.consent_key).startswith('transferred:'):
        identity = {'source_id': plan.source_id, 'source_ref': plan.source_ref}
    else:
        identity = consent_identity_fields(
            kind=plan.kind,
            consent_key=plan.consent_key,
            workspace_display=plan.display_attribution,
            workspace_id=plan.workspace_id,
            existing={**previous, 'source_id': plan.source_id, 'source_ref': plan.source_ref},
        )
    now = _utc_now()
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
    # A historical family can only be disconnected; it never becomes a live
    # source. Its transfer timestamp remains provenance after that removal.
    if not str(plan.consent_key).startswith('transferred:'):
        entry.pop('transferred_at', None)
    return entry


def _import_sources(sources: list[Any]):
    from daecore.config import load_config
    from daecore.memory.native_import import import_native_memory_sources

    return import_native_memory_sources(load_config(), sources)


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
    from daecore.memory.native_import import NativeConsentError, consent_state

    try:
        return dict(consent_state().get(consent_key) or {})
    except (NativeConsentError, OSError) as exc:
        raise SourceConsentError(
            f'native consent state could not be confirmed: {exc}'
        ) from exc


@contextmanager
def _source_transition_guard(source_id: str):
    """Serialize one source transition, including nested importer calls."""

    from daecore.memory.native_import.consent import _state_write_guard
    from daecore.paths import home

    depths = getattr(_SOURCE_TRANSITION_LOCAL, 'depths', None)
    if depths is None:
        depths = {}
        _SOURCE_TRANSITION_LOCAL.depths = depths
    depth = int(depths.get(source_id, 0))
    if depth:
        depths[source_id] = depth + 1
        try:
            yield
        finally:
            depths[source_id] -= 1
        return

    lock_path = home() / 'native-source-transitions' / f'{source_id}.state'
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise SourceConsentError(
            f'native source {source_id} is busy or unavailable: {exc}'
        ) from exc
    with _SOURCE_TRANSITION_LOCKS_GUARD:
        thread_lock = _SOURCE_TRANSITION_LOCKS.setdefault(
            source_id,
            threading.RLock(),
        )
    entered = False
    try:
        with _state_write_guard(lock_path, thread_lock):
            entered = True
            depths[source_id] = 1
            try:
                yield
            finally:
                depths.pop(source_id, None)
    except (OSError, TimeoutError) as exc:
        if entered:
            raise
        raise SourceConsentError(
            f'native source {source_id} is busy or unavailable: {exc}'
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
    'SourceConsentError',
    'apply_connect',
    'apply_disconnect',
    'filter_consent_eligible_records',
    'grant_install_sources',
    'imported_record_is_eligible',
    'plan_connect',
    'plan_disconnect',
]
