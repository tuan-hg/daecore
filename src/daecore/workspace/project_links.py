"""Project attribution and confirmed links to registered local folders."""
from __future__ import annotations

import hashlib
import json
import platform
from collections import Counter, defaultdict
from dataclasses import astuple, dataclass, replace
from pathlib import PureWindowsPath
from typing import TYPE_CHECKING

from daecore.relay_support.protocol import is_lower_hex
from daecore.workspace.identity import is_workspace_id, portable_remote, qualified_name

if TYPE_CHECKING:
    from daecore.workspace.registry import Registry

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
class PortableProject:
    original_id: str
    display_name: str
    remote: str | None
    from_label: str

    def __post_init__(self):
        if (not isinstance(self.original_id, str) or not is_workspace_id(self.original_id)
                or self.display_name != portable_name(self.display_name)):
            raise ValueError('invalid project descriptor')
        # The producer strips one transport suffix. A repository name can itself end in ".git".
        if self.remote is not None and (not isinstance(self.remote, str)
                                        or portable_remote('https://' + self.remote + '.git') != self.remote):
            raise ValueError('invalid portable Git remote')
        if not _portable_label(self.from_label) or self.from_label != self.from_label.strip():
            raise ValueError('invalid project device label')

    def export_fields(self):
        return dict(workspace_id=self.original_id, display_name=self.display_name, remote=self.remote,
                    from_label=self.from_label)

    @classmethod
    def from_export(cls, fields):
        if not isinstance(fields, dict) or fields.keys() != {'workspace_id', 'display_name', 'remote', 'from_label'}:
            raise ValueError('invalid project descriptor fields')
        return cls(fields['workspace_id'], fields['display_name'], fields['remote'], fields['from_label'])


@dataclass(frozen=True)
class ProjectDescriptor(PortableProject):
    first_export_id: str | None
    linked_id: str | None
    minted_here: bool

    def __post_init__(self):
        super().__post_init__()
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


@dataclass(frozen=True)
class ProjectTarget:
    workspace_id: str
    label: str
    remote: str | None


@dataclass(frozen=True)
class ProjectOffer:
    original_id: str
    display_name: str
    reason: str
    targets: tuple[ProjectTarget, ...]


class _ProjectMatcher:
    """Index the observed local projects once, including a folder being added."""

    def __init__(self, view, *, adding=None, remote=None):
        by_remote, by_name = defaultdict(list), defaultdict(list)
        entries = dict(view.registered)
        if adding is not None:
            entries[adding.workspace_id] = adding
        for key, entry in sorted(entries.items()):
            if entry.availability == 'removing':
                continue
            retained = view.descriptors.get(key)
            observed = remote if entry is adding else retained.remote if retained else None
            target = ProjectTarget(key, view.labels.get(key, entry.display_name), observed)
            if observed is not None:
                by_remote[observed].append(target)
            by_name[entry.display_name.casefold()].append(target)
        self.remotes = {key: tuple(targets) for key, targets in by_remote.items()}
        self.names = {key: tuple(targets) for key, targets in by_name.items()}

    def match(self, project):
        if targets := self.remotes.get(project.remote):
            return ProjectOffer(project.original_id, project.display_name, 'same Git remote', targets)
        targets = self.names.get(project.display_name.casefold(), ())
        if project.display_name != UNKNOWN_PROJECT and len(targets) == 1:
            return ProjectOffer(project.original_id, project.display_name, 'same name', targets)
        return None


@dataclass(frozen=True)
class ImportProjects:
    registry: Registry | None
    rows: tuple[ProjectDescriptor, ...]
    missing: tuple[ProjectDescriptor, ...]
    offers: tuple[ProjectOffer, ...]
    observation: str
    citation_bytes: int = 0

    def confirmed(self, pairs):
        eligible = {(o.original_id, o.targets[0].workspace_id) for o in self.offers if len(o.targets) == 1}
        if len(set(pairs)) != len(pairs) or not set(pairs) <= eligible:
            raise ValueError('the selected project link is no longer offered')
        links = dict(pairs)
        return tuple(replace(row, linked_id=links[row.original_id]) if row.original_id in links else row
                     for row in self.rows)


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
        matcher = _ProjectMatcher(self, adding=entry, remote=remote)
        offers = []
        for key, d in sorted(self.descriptors.items()):
            if key in self.registered or key in self.links or key == entry.workspace_id:
                continue
            match = matcher.match(d)
            if match and any(target.workspace_id == entry.workspace_id for target in match.targets):
                offers.append((key, self.labels[key], match.reason))
        return offers

    def plan_import(self, projects, export_id):
        matcher = _ProjectMatcher(self)
        rows, missing, offers = [], [], []
        digest = hashlib.sha256()
        candidate_hashes = {}
        for project in projects:
            key = project.original_id
            local = self.registered.get(key)
            retained = self.descriptors.get(key)
            row = retained
            if row is None:
                row = (ProjectDescriptor.local(local, portable_remote(local.git_remote)) if local else
                       ProjectDescriptor(project.original_id, project.display_name, project.remote, project.from_label, first_export_id=export_id,
                                         linked_id=None, minted_here=False))
                missing.append(row)
            rows.append(row)
            candidates_digest = None
            if local is None and key not in self.links:
                match = matcher.match(row)
                group = ('remote', row.remote) if row.remote in matcher.remotes else ('name', row.display_name.casefold())
                if group not in candidate_hashes:
                    candidates = (matcher.remotes if group[0] == 'remote' else matcher.names).get(group[1], ())
                    facts = [(astuple(self.registered[t.workspace_id]), astuple(t),
                              astuple(self.descriptors[t.workspace_id]) if t.workspace_id in self.descriptors else None)
                             for t in candidates]
                    candidate_hashes[group] = hashlib.sha256(json.dumps(facts, separators=(',', ':')).encode()).hexdigest()
                candidates_digest = candidate_hashes[group]
                if match:
                    offers.append(match)
            facts = (astuple(row), retained is not None, bool(local), candidates_digest)
            digest.update(json.dumps(facts, separators=(',', ':')).encode() + b'\n')
        if offers:
            display = ProjectView(self.registry, (*self.descriptors.values(), *missing)) if missing else self
            offers = [replace(o, display_name=display.label(o.original_id)) for o in offers]
            digest.update(json.dumps([(o.original_id, o.display_name) for o in offers], separators=(',', ':')).encode())
        return ImportProjects(self.registry, tuple(rows), tuple(missing), tuple(offers), digest.hexdigest())
