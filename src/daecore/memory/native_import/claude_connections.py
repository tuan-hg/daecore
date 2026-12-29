"""Keep each of Claude Code's memory folders with the connection that lists it, however workspaces change."""
from __future__ import annotations

import hashlib
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import count
from pathlib import Path
from typing import Any

from daecore.memory.consent import entry_segments
from daecore.memory.native_import.claude_projects import ProjectPlace, WorkspaceRoots
from daecore.memory.native_import.contracts import NativeMemorySource
from daecore.memory.native_providers import SOURCE_CLAUDE
from daecore.workspace.identity import root_key


def place_folders(
    folders: Sequence[Path], roots: WorkspaceRoots, entries: Mapping[str, Mapping[str, Any]],
    *, shared: Path | None = None,
) -> list[NativeMemorySource]:
    """Each folder with its consent key, workspace and segment, still unread.

    A folder that a consent entry lists stays with that entry, a refusal
    included. Any other folder joins the connection of its workspace, or
    starts one. ``shared`` is a folder Claude uses for every project: unless
    an entry lists it, it belongs to no workspace.
    """
    connections = [_Connection.recorded(key, entry, roots) for key, entry in entries.items()
                   if entry.get('kind') == SOURCE_CLAUDE]
    listing = _listing(connections)
    shared_key = None if shared is None else root_key(shared)
    units: dict[str, _Unit] = {}
    for folder in folders:
        key = root_key(folder)
        place = None if key == shared_key else roots.place(folder.parent.name)
        connection = listing.get(key) or _joined(connections, folder, place, shared=key == shared_key)
        if connection not in connections:
            connections.append(connection)
        units.setdefault(connection.key, _Unit(connection)).folders[folder] = place
    placed = {folder: source for unit in units.values() for folder, source in unit.sources()}
    return [placed[folder] for folder in folders]


@dataclass(frozen=True, eq=False)
class _Connection:
    """One consent entry, or the source a folder nobody decided about starts."""

    key: str
    workspace_id: str | None
    enabled: bool = True
    # Whether the decision was made for the whole workspace, not only for the folders it lists.
    for_workspace: bool = True
    # The listed folders' segments, by `root_key`.
    segments: Mapping[str, str] = field(default_factory=dict)

    @classmethod
    def recorded(cls, key: str, entry: Mapping[str, Any], roots: WorkspaceRoots) -> _Connection:
        listed = entry_segments(key, entry)
        recorded = entry.get('workspace_id')
        # An entry that lists no folder is still a decision about the project its key names.
        projects = [Path(path).parent.name for path in listed] or [key.rpartition(':')[2]]
        return cls(
            key,
            recorded if roots.registers(recorded) else roots.holding_all(projects) or recorded,
            enabled=entry.get('enabled') is True,
            for_workspace=recorded is not None,
            segments={root_key(path): segment for path, segment in listed.items()},
        )


def _listing(connections: Iterable[_Connection]) -> dict[str, _Connection]:
    """The connection each listed folder stays with; an active one goes before a refusal."""
    listing: dict[str, _Connection] = {}
    for connection in sorted(connections, key=lambda item: (not item.enabled, item.key)):
        for folder in connection.segments:
            listing.setdefault(folder, connection)
    return listing


def _joined(
    connections: Sequence[_Connection], folder: Path, place: ProjectPlace | None, *, shared: bool,
) -> _Connection:
    """The connection that takes in a folder no entry lists, or a new one."""
    workspace_id = None if place is None else place.workspace_id
    if shared:
        # No encoded project path starts with the prefix, and the hash keeps apart paths Claude's encoding would merge.
        name = f'custom-{_digest(root_key(folder))}'
    else:
        name = folder.parent.name if place is None else place.root_name
    natural = f'imported:{SOURCE_CLAUDE}:{name}'
    open_to_it = [
        connection for connection in connections if connection.workspace_id == workspace_id
        and (connection.key == natural or workspace_id is not None and (connection.enabled or connection.for_workspace))
    ]
    if open_to_it:
        return min(open_to_it, key=lambda item: (not item.enabled, item.key != natural, item.key))
    if any(connection.key == natural for connection in connections):
        # Another workspace's connection has this name, from before one of the two moved.
        natural = f'{natural}@{_digest(workspace_id or root_key(folder))}'
    return _Connection(natural, workspace_id)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]


@dataclass
class _Unit:
    """One connection with the folders this scan found for it."""

    connection: _Connection
    folders: dict[Path, ProjectPlace | None] = field(default_factory=dict)

    def sources(self) -> Iterator[tuple[Path, NativeMemorySource]]:
        """Each folder's source. No two folders on disk share a segment: it keeps their files' records apart."""
        listed, taken = self.connection.segments, set()
        # A listed folder keeps its segment, so its memories keep their identity. One that is gone leaves its segment
        # to the next folder, which is how a moved project keeps them.
        order = sorted(self.folders, key=lambda folder: (
            root_key(folder) not in listed, not self._at_its_place(folder), str(folder)))
        for folder in order:
            segment = self._segment(folder)
            if segment in taken:
                segment = _free_segment(folder.parent.name, taken)
            taken.add(segment)
            yield folder, NativeMemorySource(
                kind=SOURCE_CLAUDE, path=folder, files=(), workspace_id=self.connection.workspace_id,
                consent_key=self.connection.key, segment_key=segment,
            )

    def _segment(self, folder: Path) -> str:
        """The segment on record, or the folder's place below its workspace root."""
        listed, place = self.connection.segments.get(root_key(folder)), self.folders[folder]
        return listed if listed is not None else '' if place is None else place.relative

    def _at_its_place(self, folder: Path) -> bool:
        place = self.folders[folder]
        return place is not None and place.relative == self._segment(folder)


def _free_segment(name: str, taken: set[str]) -> str:
    return next(segment for segment in (name if n == 1 else f'{name}-{n}' for n in count(1)) if segment not in taken)
