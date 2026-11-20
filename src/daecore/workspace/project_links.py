"""Project attribution and confirmed links to registered local folders."""
from __future__ import annotations

import platform
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import PureWindowsPath

from daecore.relay_support.protocol import is_lower_hex
from daecore.workspace.identity import is_workspace_id, portable_remote, qualified_name

UNKNOWN_PROJECT = 'Unknown project'


def project_label(identity, names):
    if identity is None:
        return None
    return names.get(identity, UNKNOWN_PROJECT if is_workspace_id(identity) else None)


def _portable_label(value: str) -> bool:
    return (isinstance(value, str) and bool(value.strip()) and value.isprintable()
            and not PureWindowsPath(value.strip()).drive and '/' not in value and '\\' not in value
            and value.strip() not in {'.', '..'})


def device_label() -> str:
    name = platform.node().strip()
    return name if _portable_label(name) else 'Device'


def portable_name(name: str) -> str:
    if not _portable_label(name) or is_workspace_id(name.strip()):
        return UNKNOWN_PROJECT
    return name.strip()


@dataclass(frozen=True)
class ProjectDescriptor:
    original_id: str
    display_name: str
    remote: str | None
    from_label: str
    first_export_id: str | None
    linked_id: str | None
    minted_here: bool

    def __post_init__(self):
        if not is_workspace_id(self.original_id) or self.display_name != portable_name(self.display_name):
            raise ValueError('invalid project descriptor')
        # The producer strips one transport suffix. A repository name can itself end in ".git".
        if self.remote is not None and portable_remote('https://' + self.remote + '.git') != self.remote:
            raise ValueError('invalid portable Git remote')
        if not _portable_label(self.from_label) or self.from_label != self.from_label.strip():
            raise ValueError('invalid project device label')
        if (self.minted_here not in (0, 1) or bool(self.minted_here) != (self.first_export_id is None)
                or self.first_export_id is not None and not is_lower_hex(self.first_export_id, 32)):
            raise ValueError('invalid project origin')
        if self.linked_id is not None and (self.linked_id == self.original_id or not is_workspace_id(self.linked_id)):
            raise ValueError('invalid project link')

    @classmethod
    def local(cls, entry, remote):
        return cls(entry.workspace_id, portable_name(entry.display_name), remote, device_label(), None, None, True)


class ProjectRoots(dict):
    """Registered roots and the attribution links observed alongside them."""

    def __init__(self, roots, projects):
        super().__init__(roots)
        self.projects = projects


class ProjectView:
    """One registry observation and one snapshot of retained project facts."""

    def __init__(self, registry, descriptors=(), *, version=None):
        self.registry = registry
        self.version = version
        self.descriptors = {d.original_id: d for d in descriptors}
        entries = registry.workspaces if registry is not None else ()
        self.registered = {e.workspace_id: e for e in entries}
        self.links = {d.original_id: d.linked_id for d in self.descriptors.values()
                      if d.original_id not in self.registered and d.linked_id in self.registered}
        labels = {e.workspace_id: e.display_name for e in entries}
        for key, d in self.descriptors.items():
            if key not in self.registered and key not in self.links:
                suffix = 'removed' if d.minted_here else f'from {d.from_label}'
                labels[key] = f'{d.display_name} ({suffix})'
        counts = Counter(labels.values())
        self.labels = {key: qualified_name(name, key) if counts[name] > 1 else name
                       for key, name in labels.items()}
        self.groups = defaultdict(list)
        for source, target in self.links.items():
            self.labels[source] = self.labels[target]
            self.groups[target].append(source)

    def label(self, identity):
        return project_label(identity, self.labels)

    def scope(self, identity):
        return self.links.get(identity, identity)

    def roots(self, paths=None):
        if paths is None:
            paths = {key: entry.root_path for key, entry in self.registered.items() if entry.root_path}
        return ProjectRoots(paths, self)

    def accessible(self, identity):
        entry = self.registered.get(self.scope(identity))
        if entry is None:
            return identity not in self.descriptors
        return not entry.disabled and entry.availability == 'available'

    def originals(self, identity):
        return (identity, *sorted(self.groups.get(identity, ())))

    def offers(self, entry, remote):
        peers = [e for e in self.registered.values() if e.workspace_id != entry.workspace_id]
        unique_name = not any(e.display_name.casefold() == entry.display_name.casefold() for e in peers)
        other_remotes = {d.remote for e in peers if (d := self.descriptors.get(e.workspace_id)) and d.remote}
        offers = []
        for key, d in sorted(self.descriptors.items()):
            if key in self.registered or key in self.links or key == entry.workspace_id:
                continue
            if d.remote and d.remote == remote:
                basis = 'same Git remote'
            elif (unique_name and d.display_name != UNKNOWN_PROJECT and d.remote not in other_remotes
                  and d.display_name.casefold() == entry.display_name.casefold()):
                basis = 'same name'
            else:
                continue
            offers.append((key, self.labels[key], basis))
        return offers
