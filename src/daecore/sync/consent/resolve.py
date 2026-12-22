"""Find the one source a displayed source_ref names, and read what its folders hold now."""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from daecore.memory.consent import LIFECYCLE_CURRENT, LIFECYCLE_DISCONNECTED, SourceConsentError
from daecore.memory.native_providers import provider_for_kind
from daecore.sync.consent.contracts import entry_revision, mirror_label
from daecore.sync.recorded_sources import RecordedSource

_INTERNAL_KEYS = ('imported:', 'src_')
_PATH = re.compile(r'[/\\.]|[^\W\d_]:(?:[/\\]|\Z)')


@dataclass(frozen=True)
class ResolvedSource:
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
    consent_revision: str

    @property
    def current(self) -> bool:
        """Connected, mirrored and wholly readable at the last scan."""
        return (
            self.enabled and self.lifecycle == LIFECYCLE_CURRENT and bool(self.last_indexed_at)
            and self.readable and self.scan_complete
        )

    @property
    def mirror_path(self) -> str:
        return mirror_label(self.kind, self.paths)


def resolve_source(source_ref: str, *, connecting: bool) -> ResolvedSource:
    """Read one source from consent and the last scan. Connecting a new source needs a readable scan, and
    disconnecting any source needs the exact memories its mirror holds."""
    _reject_non_ref(source_ref)
    names, consent, scans = _read_records()
    _refuse_conflicting_identities(consent, scans)
    entry, scan = _match_source_ref(source_ref, consent, scans)
    if entry is not None:
        return _connected_source(entry, scan, names, connecting=connecting)
    if connecting and not scan.readable:
        raise SourceConsentError(
            f'source {source_ref} has no current readable discovery; '
            'rerun after the source is visible'
        )
    return _found_source(scan, names)


def _found_source(scan: Any, names: dict[str, str]) -> ResolvedSource:
    """A source only the last scan names."""
    return ResolvedSource(
        source_ref=scan.source_ref,
        source_id=scan.source_id,
        consent_key=scan.consent_key,
        kind=scan.kind,
        paths=scan.paths,
        segments=scan.segments,
        workspace_id=scan.workspace_id,
        display=_display(names, scan.workspace_id, scan.kind),
        enabled=False,
        lifecycle=None,
        last_indexed_at=None,
        readable=scan.readable,
        scan_complete=scan.scan_complete,
        file_count=scan.file_count,
        record_ids=(),
        consent_revision=entry_revision(None),
    )


def _connected_source(entry: dict[str, Any], scan: Any, names: dict[str, str], *, connecting: bool) -> ResolvedSource:
    """A source consent has decided about, connected or not."""
    recorded = RecordedSource(entry['consent_key'], entry=entry, scan=scan)
    # Reconnecting reads what is there now: a disconnected source has no mirror to keep.
    paths, segments = recorded.folders_to_plan(
        reconnecting=connecting and entry.get('lifecycle') == LIFECYCLE_DISCONNECTED,
    )
    # A pathless disconnection may recover workspace attribution from matching
    # local discovery when the operator reconnects that live source.
    workspace_id = recorded.workspace_to_plan
    kind = str(entry.get('kind') or '')
    seen = {} if scan is None else {
        'readable': bool(scan.readable), 'scan_complete': bool(scan.scan_complete), 'file_count': scan.file_count,
    }
    return ResolvedSource(
        source_ref=entry['source_ref'],
        source_id=entry['source_id'],
        consent_key=entry['consent_key'],
        kind=kind,
        paths=paths,
        segments=segments,
        workspace_id=workspace_id,
        display=_display(names, workspace_id, kind),
        enabled=entry.get('enabled') is True,
        lifecycle=entry.get('lifecycle'),
        last_indexed_at=entry.get('last_indexed_at'),
        record_ids=() if connecting else _mirror_record_ids(entry['consent_key']),
        consent_revision=entry_revision(entry),
        **{'readable': False, 'scan_complete': False, 'file_count': None, **seen},
    )


def _display(names: dict[str, str], workspace_id: Any, kind: str) -> str:
    return names.get(str(workspace_id or ''), provider_for_kind(kind).display_name)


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
    entries = [
        {**entry, 'consent_key': key} for key, entry in consent.items() if entry['source_ref'] == source_ref
    ]
    rows = [row for row in scans if row.source_ref == source_ref]
    ids = {str(entry['source_id']) for entry in entries} | {row.source_id for row in rows}
    if max(len(ids), len(entries), len(rows)) > 1:
        raise SourceConsentError(
            f'source_ref {source_ref!r} is ambiguous; run `daecore sources` '
            'to inspect the invalid source identities'
        )
    if not ids:
        raise SourceConsentError(f'unknown source_ref {source_ref!r}')
    return next(iter(entries), None), next(iter(rows), None)


def _reject_non_ref(source_ref: str) -> None:
    if not source_ref or source_ref.startswith(_INTERNAL_KEYS):
        raise SourceConsentError(
            'connect accepts only the exact displayed source_ref, never an internal key'
        )
    if _PATH.match(source_ref):
        raise SourceConsentError(
            'connect accepts only the exact displayed source_ref, never a path'
        )


def _mirror_record_ids(consent_key: str) -> tuple[str, ...]:
    try:
        from daecore.config import load_config
        from daecore.memory.native_import import native_mirror_record_ids

        return native_mirror_record_ids(load_config(), consent_key)
    except Exception as exc:  # noqa: BLE001 - deletion requires exact inventory
        raise SourceConsentError(
            f'native mirror inventory is unavailable: {exc}'
        ) from exc


def read_live(resolved: ResolvedSource) -> tuple[ResolvedSource, list[Any]]:
    """The source as its folders are now, with the folders read."""
    from daecore.memory.consent import NativeConsentError

    try:
        sources = _refreshed_folders(resolved)
    except SourceConsentError:
        raise
    except (KeyError, NativeConsentError, OSError, ValueError) as exc:
        raise SourceConsentError(
            f'source {resolved.source_ref} could not be refreshed: {exc}'
        ) from exc
    if not any(source.readable for source in sources):
        raise SourceConsentError(
            f'source {resolved.source_ref} is not currently readable'
        )
    return replace(resolved, **_live_state(sources)), sources


def _refreshed_folders(resolved: ResolvedSource) -> list[Any]:
    from daecore.memory.native_import import NativeMemorySource, refresh_native_memory_source

    segments = dict(resolved.segments)
    return [
        refresh_native_memory_source(
            NativeMemorySource(
                kind=resolved.kind,
                path=Path(path),
                files=(),
                consent_key=resolved.consent_key,
                workspace_id=resolved.workspace_id,
                readable=True,
                segment_key=str(segments[path]),
            )
        )
        for path in resolved.paths
    ]


def _live_state(sources: list[Any]) -> dict[str, Any]:
    identities = {(str(source.consent_key), str(source.kind), source.workspace_id) for source in sources}
    if len(identities) != 1:
        raise SourceConsentError(
            'native source discovery returned an inconsistent logical source'
        )
    paths = tuple(sorted({str(source.path) for source in sources}))
    if len(paths) != len(sources):
        raise SourceConsentError(
            'native source discovery returned the same path more than once'
        )
    [(_consent_key, kind, workspace_id)] = identities
    return {
        'kind': kind,
        'paths': paths,
        'segments': tuple(sorted((str(source.path), str(source.segment_key)) for source in sources)),
        'workspace_id': workspace_id,
        'readable': all(source.readable for source in sources),
        'scan_complete': all(source.scan_complete for source in sources),
        'file_count': sum(len(source.files) for source in sources),
    }
