"""One native source as Daecore has it on record: the consent decision and the last scan's row.

The connect and disconnect planner and the `sources` view both read a source
this way. Consent says what a connection is made of; the scan says what the
last pass found. Where the two can differ, each answer has one name here.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from daecore.workspace.identity import root_key

if TYPE_CHECKING:
    from daecore.memory.native_providers import NativeMemoryProvider
    from daecore.sync.discovered_source import DiscoveredNativeSource


@dataclass(frozen=True)
class RecordedSource:
    """A source's consent entry, its scan row, or both; at least one is present."""

    consent_key: str
    entry: Mapping[str, Any] | None = None
    scan: DiscoveredNativeSource | None = None

    @property
    def identities_conflict(self) -> bool:
        """Whether consent and the scan name this source by different identities."""
        return self.entry is not None and self.scan is not None and (
            self.entry['source_id'] != self.scan.source_id or self.entry['source_ref'] != self.scan.source_ref
        )

    @property
    def consented_paths(self) -> tuple[str, ...]:
        """The folders the connection lists, or none when consent lists none."""
        paths = self.entry.get('source_paths') if self.entry is not None else None
        return tuple(str(path) for path in paths) if isinstance(paths, list) else ()

    def folders_to_plan(self, *, reconnecting: bool) -> tuple[tuple[str, ...], tuple[tuple[str, str], ...]]:
        """The paths and segments a connect or disconnect acts on.

        Consent's own list stands. The scan's folders replace it when consent
        lists none, and when a disconnected source is being connected again,
        because that source has no mirror to keep.
        """
        paths = self.consented_paths
        segments = self.entry.get('source_segments') if self.entry is not None else None
        if (not paths or reconnecting) and self.scan is not None:
            return self.scan.paths, self.scan.segments
        if isinstance(segments, dict):
            return paths, tuple(sorted(
                (str(path), str(segment)) for path, segment in segments.items() if path in paths
            ))
        if self.scan is not None:
            return paths, self.scan.segments
        return paths, tuple((path, '') for path in paths)

    @property
    def paths_last_seen(self) -> tuple[str, ...]:
        """The folders the last scan found, or consent's list when no scan names the source."""
        if self.scan is not None:
            return tuple(self.scan.paths)
        return tuple(str(path) for path in self.entry.get('source_paths', ()) if isinstance(path, str) and path)

    @property
    def workspace_to_plan(self) -> Any:
        """Consent's workspace, or the scan's when consent records none."""
        workspace_id = self.entry.get('workspace_id') if self.entry is not None else None
        if (not isinstance(workspace_id, str) or not workspace_id) and self.scan is not None:
            return self.scan.workspace_id
        return workspace_id


def attributed_to(
    names: Mapping[str, str], workspace_id: str | None, provider: NativeMemoryProvider, source_ref: str,
) -> str:
    """What a source's memory belongs to: its workspace, by the name it had once the workspace is gone, or the app."""
    return names.get(workspace_id or '') or provider.named_workspace(source_ref) or provider.display_name


def pair_recorded_sources(
    consent: Mapping[str, Mapping[str, Any]],
    scans: Iterable[DiscoveredNativeSource],
) -> tuple[RecordedSource, ...]:
    """Every source on record: consent's entries in their order, then sources only a scan names."""
    scans = tuple(scans)
    by_key = {row.consent_key: row for row in scans}
    paired = [RecordedSource(key, entry=entry, scan=by_key.get(key)) for key, entry in consent.items()]
    paired.extend(RecordedSource(row.consent_key, scan=row) for row in scans if row.consent_key not in consent)
    return tuple(paired)


def found_but_unconnected(on_record: Iterable[RecordedSource]) -> tuple[RecordedSource, ...]:
    """Sources only a scan names, leaving out one whose every folder a connection of the same tool lists.

    A scan can file a connected folder under a new name, for instance once its
    project directory is removed. Sync still reads that folder through its
    connection, so it is not a new source to offer. Another tool's connection
    does not count: each tool reads a folder by its own rules.
    """
    on_record = tuple(on_record)
    connected = {
        (recorded.entry.get('kind'), root_key(path))
        for recorded in on_record
        if recorded.entry is not None and recorded.entry.get('enabled') is True
        for path in recorded.consented_paths
    }
    return tuple(
        recorded for recorded in on_record
        if recorded.entry is None and not (
            recorded.scan.paths
            and all((recorded.scan.kind, root_key(path)) in connected for path in recorded.scan.paths)
        )
    )


__all__ = ['RecordedSource', 'attributed_to', 'found_but_unconnected', 'pair_recorded_sources']
