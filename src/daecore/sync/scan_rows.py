"""Turn the folders a scan read into the rows its record keeps, one per source."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from daecore.memory.native_folders import waiting_folders
from daecore.memory.native_providers import validate_provider_identity
from daecore.memory.native_state import AgentMemoryFileError
from daecore.sync.discovered_source import DiscoveredNativeSource
from daecore.sync.identity import consent_identity_fields
from daecore.workspace.identity import root_key


class NativeDiscoveryError(AgentMemoryFileError):
    """The saved scan record cannot be used or written."""


@dataclass(frozen=True)
class ScanContext:
    """What was on record when the scan ended, and whether it looked at every provider."""

    complete_scan: bool
    consent: Mapping[str, Mapping[str, Any]]
    rows: tuple[DiscoveredNativeSource, ...]
    now: str
    # Workspace names by id, for the reference a new source gets.
    names: Mapping[str, str] = field(default_factory=dict)


def scanned_rows(sources: Iterable[Any], scan: ScanContext) -> tuple[DiscoveredNativeSource, ...]:
    """The scan record these sources give: one row per source, beside the rows a partial scan did not visit."""
    grouped: dict[str, list[Any]] = {}
    for source in sources:
        grouped.setdefault(source.consent_key, []).append(source)
    before = {row.consent_key: row for row in scan.rows}
    rows = {} if scan.complete_scan else dict(before)
    for consent_key, folders in grouped.items():
        rows[consent_key] = _row(consent_key, folders, scan, before.get(consent_key))
    return tuple(sorted(rows.values(), key=lambda row: (row.kind, row.source_ref, row.source_id)))


def _row(
    consent_key: str, folders: list[Any], scan: ScanContext, prior: DiscoveredNativeSource | None,
) -> DiscoveredNativeSource:
    """One source's row from the folders this scan read, dated as before when nothing in it changed."""
    entry = scan.consent.get(consent_key, {})
    row = _scanned_row(consent_key, folders, scan, prior)
    if prior is None:
        return row
    if not scan.complete_scan:
        row = _beside_earlier_scan(row, prior, entry.get('source_segments') or {})
    undated = replace(row, discovered_at=prior.discovered_at)
    return prior if undated == prior else row


def _scanned_row(
    consent_key: str, folders: list[Any], scan: ScanContext, prior: DiscoveredNativeSource | None,
) -> DiscoveredNativeSource:
    source = folders[0]
    if any((item.kind, item.workspace_id) != (source.kind, source.workspace_id) for item in folders):
        raise NativeDiscoveryError(f'native source {consent_key!r} spans incompatible source identities')
    entry = scan.consent.get(consent_key)
    segments = _folder_segments(folders)
    unseen = scan.complete_scan and _connected_folder_unseen((entry or {}).get('source_segments') or {}, segments)
    return DiscoveredNativeSource(
        **_identity(source, scan, entry, prior),
        kind=source.kind,
        consent_key=consent_key,
        paths=tuple(sorted(segments)),
        segments=tuple(sorted(segments.items())),
        file_count=sum(len(item.files) for item in folders),
        readable=any(item.readable for item in folders),
        scan_complete=not unseen and all(item.scan_complete for item in folders),
        discovered_at=scan.now,
        unrecognized=tuple(sorted({name for item in folders for name in item.unrecognized})),
    )


def _identity(
    source: Any, scan: ScanContext, entry: Mapping[str, Any] | None, prior: DiscoveredNativeSource | None,
) -> dict[str, str | None]:
    """The source's id, reference and workspace. Consent keeps them once granted and the row follows it, as after a
    reconnected source took back the identity its kept memory carries; before a grant the earlier scan keeps them."""
    provider = validate_provider_identity(source.kind, source.consent_key)
    known = dict(entry or ({} if prior is None else {'source_id': prior.source_id, 'source_ref': prior.source_ref}))
    workspace_id = source.workspace_id
    if known and not provider.valid_source_ref(
            known['source_ref'], source_id=known['source_id'], workspace_id=workspace_id):
        # The reference names another workspace, which changed since. A decision keeps both until the next scan
        # moves it; a source nobody decided about is named afresh.
        if entry:
            workspace_id = entry['workspace_id']
        else:
            del known['source_ref']
    identity = consent_identity_fields(
        kind=source.kind,
        consent_key=source.consent_key,
        workspace_display=scan.names.get(workspace_id or ''),
        workspace_id=workspace_id,
        existing=known,
    )
    return {**identity, 'workspace_id': workspace_id}


def _folder_segments(folders: list[Any]) -> dict[str, str]:
    """Each scanned folder's segment by its path; two spellings of one folder are refused."""
    segments: dict[str, str] = {}
    spellings: dict[str, str] = {}
    for item in folders:
        path = str(item.path)
        known = spellings.setdefault(root_key(path), path)
        if path in segments or known != path:
            raise NativeDiscoveryError(f'native source path {path!r} duplicates {known!r}')
        segments[path] = item.segment_key
    return segments


def _connected_folder_unseen(connected: Iterable[str], segments: Mapping[str, str]) -> bool:
    """Whether a full scan missed a folder the connection lists, other than one already counting down."""
    seen = set(map(root_key, segments))
    missed = [path for path in connected if root_key(path) not in seen]
    # A folder proved gone is already accounted for, and it owes no catch-up.
    return bool(set(missed) - set(waiting_folders(missed)))


def _beside_earlier_scan(
    row: DiscoveredNativeSource, prior: DiscoveredNativeSource, connected: Iterable[str],
) -> DiscoveredNativeSource:
    """A partial scan's row with the folders it did not visit kept from the earlier scan."""
    seen = set(map(root_key, row.paths))
    kept = {path: segment for path, segment in prior.segments if root_key(path) not in seen}
    segments = {**kept, **dict(row.segments)}
    # Every consented path counts, including one a full scan found missing.
    all_observed = not kept and seen.issuperset(map(root_key, connected))
    return replace(
        row,
        paths=tuple(sorted(segments)),
        segments=tuple(sorted(segments.items())),
        workspace_id=row.workspace_id or prior.workspace_id,
        file_count=row.file_count if all_observed else None,
        readable=row.readable or prior.readable,
        # A scan that re-read every path of the source judges it whole.
        scan_complete=row.scan_complete and (all_observed or prior.scan_complete),
        # Only a full scan looks beside the folders, so only it clears a name.
        unrecognized=tuple(sorted({*row.unrecognized, *prior.unrecognized})),
    )
