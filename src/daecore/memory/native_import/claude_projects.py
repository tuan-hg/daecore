"""Match the folders Claude Code keeps per project to the registered workspaces that hold those projects."""
from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from daecore import file_probe


def project_dir_name(project_root: Path) -> str:
    """Claude Code's folder name for a project: every other character becomes a dash.

    Claude shortens names over 200 characters with a hash of its own, so those
    keep their memory but match no workspace.
    """
    return re.sub(r'[^a-zA-Z0-9]', '-', str(Path(project_root).expanduser().resolve()))


@dataclass(frozen=True, slots=True)
class ProjectPlace:
    """Where a project lies in the registered workspace that holds it."""

    workspace_id: str
    # Claude's folder name for the workspace root.
    root_name: str
    # The project's path below that root, empty for the root itself.
    relative: str


class WorkspaceRoots:
    """The registered roots, asked once for each project folder a scan visits."""

    def __init__(self, registry: object) -> None:
        roots = [(Path(entry.root_path).expanduser().resolve(), entry.workspace_id)
                 for entry in registry.workspaces if entry.root_path]
        # The deepest root wins, so a nested workspace keeps its own projects.
        self._roots = sorted(((project_dir_name(root), root, workspace_id) for root, workspace_id in roots),
                             key=lambda item: len(item[0]), reverse=True)
        self._registered = frozenset(entry.workspace_id for entry in registry.workspaces)
        self._places: dict[str, ProjectPlace | None] = {}

    @classmethod
    def registered(cls, registry: object | None = None) -> WorkspaceRoots:
        """The roots of ``registry``, or of the saved one. An unreadable one names none, and connections then keep
        the workspace they have on record."""
        from daecore.workspace.registry import Registry, load_registry

        if registry is not None:
            return cls(registry)
        try:
            return cls(load_registry())
        except Exception:  # noqa: BLE001 - durable consent preserves prior attribution
            return cls(Registry())

    def registers(self, workspace_id: str | None) -> bool:
        return workspace_id in self._registered

    def holding_all(self, project_names: Iterable[str]) -> str | None:
        """The one registered workspace that holds each of these projects, if there is one."""
        places = {self.place(name) for name in project_names}
        owners = {None if place is None else place.workspace_id for place in places}
        return owners.pop() if len(owners) == 1 else None

    def place(self, project_name: str) -> ProjectPlace | None:
        """The workspace holding the project Claude's folder ``project_name`` belongs to."""
        name = project_name.lower()
        if name not in self._places:
            self._places[name] = self._find(name)
        return self._places[name]

    def _find(self, name: str) -> ProjectPlace | None:
        for root_name, root, workspace_id in self._roots:
            encoded = root_name.lower()
            if name == encoded:
                return ProjectPlace(workspace_id, root_name, '')
            # Claude's encoding is lossy, so a matching prefix alone can name a sibling. Only a real folder counts.
            if name.startswith(f'{encoded}-') and (project := _descendant(root, name)) is not None:
                return ProjectPlace(workspace_id, root_name, project.relative_to(root).as_posix())
        return None


def _descendant(root: Path, name: str) -> Path | None:
    """The real folder below ``root`` whose encoded name is ``name``.

    Only branches whose encoded path is a prefix of the name are visited, so
    this does not turn a scan for agent memory into a recursive workspace scan.
    """
    pending, seen = [root], {root}
    while pending:
        for folder in _folders_in(pending.pop(), root):
            if folder in seen:
                continue
            seen.add(folder)
            encoded = project_dir_name(folder).lower()
            if encoded == name:
                return folder
            if name.startswith(f'{encoded}-'):
                pending.append(folder)
    return None


def _folders_in(parent: Path, root: Path) -> Iterator[Path]:
    """The real folders directly in ``parent`` that lie inside ``root``, without those that cannot be read."""
    try:
        children = list(parent.iterdir())
    except OSError:
        return
    for child in children:
        try:
            folder = child.resolve() if file_probe.path_is_dir(child) else None
        except OSError:
            continue
        if folder is not None and folder.is_relative_to(root):
            yield folder
