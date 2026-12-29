"""One look at a workspace: what it saw, what it could not see, and which source owns each file.

The first declaration, in stanza order, that selects a file owns it, and discovery takes what none selects.
"""
from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path, PurePosixPath
from typing import Literal, Protocol

from daecore.ignore_policy import WorkspaceIgnore


class PreviousMembership(Protocol):
    """The two facts a survey can use from an earlier index, independent of its storage layout."""

    def selected_path(self, key: str) -> str | None: ...

    def selected_by(self, key: str, name: str) -> bool: ...


@dataclass(frozen=True)
class Observed:
    """One eligible file as its metadata shows it, read without opening the file."""
    lane: str                  # 'declared' or 'discovered'
    source_name: str | None    # the declaration that observed it
    size: int
    mtime_ns: int
    identity: str | None
    locality: str              # 'local', or 'nonlocal' when a cloud provider keeps the content elsewhere
    # Path from the declaration's anchor, or from the workspace for a discovered alias.
    # An empty spelling names a declared file directly. None means discovery used the ledger key.
    spelling: str | None = None

    def workspace_path(self, key: str, anchors) -> str:
        if self.source_name is None:
            return self.spelling or key
        return (Path(anchors[self.source_name][0]) / self.spelling).as_posix()


@dataclass(frozen=True)
class UnresolvedClaim:
    """Where one declaration lost evidence, including the destination if this spelling could be resolved."""
    kind: Literal['entry', 'subtree', 'declaration']
    path: str
    target: str | None
    reason: str


@dataclass(frozen=True)
class Unread:
    """One gap in an otherwise usable look: a ``folder`` it could not list, or a declaration's path; an ``entry``
    whose details it could not read; or a ``name`` in the folder at ``path`` that cannot be encoded."""
    kind: Literal['folder', 'entry', 'name']
    path: str
    reason: str

    def __post_init__(self) -> None:
        if self.kind not in ('folder', 'entry', 'name') or not all(isinstance(text, str) for text in (self.path, self.reason)):
            raise ValueError('invalid gap in a listing')


@dataclass(frozen=True)
class Ownership:
    """The observation authorized to supply this file, or the evidence that keeps it out or undecided."""
    file: Observed | None = None
    undecided: str | None = None
    excluded: str | None = None


@dataclass(frozen=True)
class Survey:
    """One look at a workspace: its eligible files by the path the index keys them by, and what it could not see.

    Each positive observation keeps its spelling and selection evidence. Another walk may have failed to list
    an ancestor; membership decides what the combined evidence establishes for the file's row.
    """
    observations: Mapping[str, list[Observed]]
    unexamined: dict[str, str]     # names whose details could not be read, with the reason
    unlisted: dict[str, str]       # reportable listing problems, including a hole in an otherwise listed folder
    pruned: tuple[str, ...]        # folders the rules left out
    complete: bool
    error: str | None = None
    # How many files each declaration's own lines select, whether or not an earlier declaration owns them.
    declared_matches: dict[str, int] = field(default_factory=dict)
    unlisted_declarations: frozenset[str] = frozenset()
    # Each ignore file the rules read: its path, whether it lies in a working tree, and its digest.
    ignore_files: tuple[tuple[str, bool, str | None], ...] = ()
    # The declarations in stanza order, the order in which they take files.
    declarations: tuple[str, ...] = ()
    # The declarations observed to select each key, in stanza order. An earlier claim can still be unresolved.
    selectors: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    # Original declaration path and the kind seen at that path, independent of who won a selected file.
    anchors: dict[str, tuple[str, str]] = field(default_factory=dict)
    unresolved_claims: dict[str, list[UnresolvedClaim]] = field(default_factory=dict)
    inaccessible: dict[str, str] = field(default_factory=dict)  # subtrees whose directory listing actually failed
    unfinished: tuple[str, ...] = ()  # scopes whose walk stopped early, at a limit or a cancellation
    holes: frozenset[str] = frozenset()  # listed folders that hold a name that cannot be encoded
    # The same operator-pattern matcher the walk used, including each repository's case rule.
    ignore_rules: WorkspaceIgnore | None = field(default=None, compare=False, repr=False)

    @property
    def unusable(self) -> str | None:
        """Why this look cannot stand for the workspace: its own folder could not be listed, or a walk stopped early
        and may have missed most of it."""
        if self.unfinished:
            return 'it holds more than Daecore can list in one look'
        reason = self.inaccessible.get('.')
        return reason and reason.removeprefix('unreadable: ')

    @property
    def unread(self) -> tuple[Unread, ...]:
        """What this look left out of the workspace, by path. It saw everything else."""
        folders = [Unread('name' if path in self.holes and path not in self.inaccessible else 'folder', path, reason)
                   for path, reason in self.unlisted.items()]
        entries = [Unread('entry', path, reason) for path, reason in self.unexamined.items() if path not in self.unlisted]
        return tuple(sorted((*folders, *entries), key=lambda gap: gap.path))

    @cached_property
    def _claim_scopes(self) -> dict[str, dict[str, str]]:
        """Index the facts once so a file can check its ancestors without visiting every failed entry."""
        scopes = {}
        for name, claims in self.unresolved_claims.items():
            paths = scopes[name] = {}
            for claim in claims:
                paths[claim.path] = claim.reason
                if claim.target is not None:
                    paths[claim.target] = claim.reason
        return scopes

    def ownership(self, key: str, previous: PreviousMembership | None = None) -> Ownership:
        """Choose the first selecting declaration, then discovery. An earlier unresolved claim holds this path."""
        return self.choose(key, self.observations.get(key, ()), self.selectors.get(key, ()), previous)

    def entries(self):
        """Keys in ledger order, with all their facts, including selectors of nonregular entries."""
        if isinstance(self.observations, dict):
            for key in sorted(self.observations.keys() | self.selectors.keys()):
                yield key, self.observations.get(key, ()), self.selectors.get(key, ())
        else:
            yield from self.observations.store.records()

    def choose(self, key, facts, selectors, previous=None) -> Ownership:
        """Decide from the supplied evidence; a streaming comparison already has it in hand."""
        owner = selectors[0] if selectors else None
        seen = _fact_of(owner, facts)
        previous_path = previous.selected_path(key) if previous and not self.complete else None
        if self.inaccessible and self._behind_failed_listing(key, owner, seen, previous_path):
            return Ownership(undecided='a folder above it could not be listed')
        paths = [key]
        if self.unresolved_claims:
            # A later observer can establish where a link leads even if the earlier one could not resolve it.
            paths.extend(fact.workspace_path(key, self.anchors) for fact in facts)
        if previous_path is not None:
            paths.append(previous_path)
        if self.unresolved_claims:
            held = self._earlier_claim(key, paths, self._declarations_until(owner, settled=seen is not None),
                                       previous if previous_path is None else None)
            if held:
                return Ownership(undecided=held)
        if seen is not None:
            return _taken(seen, declared=owner is not None)
        if reason := _first_covering(paths, self.unexamined):
            return Ownership(undecided=reason)
        return Ownership(excluded='not a regular file' if selectors else None)

    def _behind_failed_listing(self, key: str, owner: str | None, seen: Observed | None,
                               previous_path: str | None) -> bool:
        path = None
        if seen is not None:
            path = seen.workspace_path(key, self.anchors)
        elif owner is not None:
            path = self.anchors[owner][0]
        if below_failed_listing(key, self.inaccessible, path):
            return True
        return bool(seen is None and previous_path and _covering(previous_path, self.inaccessible))

    def _declarations_until(self, owner: str | None, *, settled: bool) -> tuple[str, ...]:
        """The declarations that come before the owner, and the owner itself unless its file is already settled."""
        if owner is None or owner not in self.declarations:
            return self.declarations
        place = self.declarations.index(owner)
        return self.declarations[:place if settled else place + 1]

    def _earlier_claim(self, key: str, paths: list[str], names: tuple[str, ...],
                       previous: PreviousMembership | None) -> str | None:
        """Why a declaration that takes files first could still select this one, though it was not seen to."""
        for name in names:
            scopes = self._claim_scopes.get(name)
            if not scopes:
                continue
            if reason := _first_covering(paths, scopes):
                return reason
            if previous and previous.selected_by(key, name):
                return f'the earlier declaration {name!r} could not be checked'
        return None

    @cached_property
    def files(self) -> dict[str, Observed]:
        """Files with an established owner. Undecided positives remain in observations."""
        return {key: seen for key, facts, names in self.entries()
                if (seen := self.choose(key, facts, names).file) is not None}

    @cached_property
    def empty_declared(self) -> frozenset[str]:
        return frozenset(key for key, facts, names in self.entries()
                         if names and self.choose(key, facts, names).excluded == 'empty file')

    def restricted_to(self, roster: Collection[str]) -> Survey:
        """Keep evidence of uncertainty while limiting positive selections to an approved roster."""
        return replace(self, observations={key: facts for key in roster if (facts := self.observations.get(key))},
                       selectors={key: names for key in roster if (names := self.selectors.get(key))})

    def anchor_evidence(self, previous: dict) -> dict:
        """Keep the last known kind for the same declaration path while it cannot be observed."""
        if '.' in self.inaccessible:
            return previous
        evidence = {}
        for name, (path, kind) in self.anchors.items():
            earlier = previous.get(name)
            evidence[name] = earlier if kind not in ('file', 'folder') and earlier and earlier[0] == path else (path, kind)
        return evidence

    def missing_file_anchor(self, name: str, previous: dict) -> bool:
        """A listed parent proved its entry absent and an earlier look established it was a file."""
        current = self.anchors.get(name)
        return bool(current and current[1] == 'missing' and tuple(previous.get(name, ())) == (current[0], 'file'))


def _fact_of(owner: str | None, facts) -> Observed | None:
    """What the owning source observed. It is usually the first fact, so that one is tried before the others."""
    if facts and facts[0].source_name == owner:
        return facts[0]
    return next((fact for fact in facts if fact.source_name == owner), None)


def _taken(seen: Observed, *, declared: bool) -> Ownership:
    if seen.size == 0:
        return Ownership(excluded='empty file')
    # A discovered row has no selecting declaration or selection spelling.
    return Ownership(file=seen if declared or not seen.spelling else replace(seen, spelling=None))


def _first_covering(paths: list[str], scopes: dict[str, str]) -> str | None:
    """The reason recorded at the first of these paths that has one, at the path or an ancestor."""
    return next((reason for path in paths if (reason := _covering(path, scopes))), None)


def _covering[T](key: str, scopes: dict[str, T]) -> T | None:
    """Evidence at this path or an ancestor, including an entry whose kind could not be examined."""
    if scopes:
        path = PurePosixPath(key)
        for ancestor in (path, *path.parents):
            if (value := scopes.get(ancestor.as_posix())) is not None:
                return value
    return None


def below_failed_listing(key: str, folders: Collection[str], selected_path: str | None) -> bool:
    """Whether the resolved key or the path a declaration used is behind a failed listing."""
    if not folders:
        return False
    paths = [PurePosixPath(key)]
    if selected_path is not None:
        paths.append(PurePosixPath(selected_path))
    return any(parent.as_posix() in folders for path in paths for parent in (path, *path.parents))


__all__ = [
    'Observed',
    'Ownership',
    'PreviousMembership',
    'Survey',
    'Unread',
    'UnresolvedClaim',
    'below_failed_listing',
]
