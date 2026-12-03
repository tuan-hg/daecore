"""Bounded, deterministic filesystem traversal.

The traversal keeps Windows extended-length paths internal while exposing
stable logical paths to callers.  Convention discovery and declared recursive
sources share this implementation so they cannot disagree about which files
exist or whether enumeration completed. One walk can serve several callers at
once, each from the root or from a folder below it, listing each folder a
single time for all of them.
"""
from __future__ import annotations

import os
import stat
from collections.abc import Callable, Iterable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from daecore import exception_text, file_probe
from daecore._survey_store import WINDOW, scratch_database

# Safety limits, not eligibility rules: crossing one makes the traversal
# incomplete and callers must refuse publication. Cost grows with the folders
# listed: discovery over a real 553,952-file, 71,843-folder tree took about
# 12 s with the folders in the disk cache and peaked near 53 MB.
MAX_TRAVERSAL_FILES = 1_000_000
MAX_TRAVERSAL_DIRECTORIES = 500_000

# Intrinsic safety boundaries shared by every intake path: VCS metadata and
# Daecore's own mutable workspace state. Never configurable, never negatable
# by ignore policy, and declared sources cannot resolve into them.
INTRINSIC_SKIP_DIRS: frozenset[str] = frozenset({
    '.git',
    '.svn',
    '.hg',
    '.bzr',
    '.jj',
    '.daecore',
})

_WINDOWS_EXTENDED_PREFIX = '\\\\?\\'
_WINDOWS_UNC_PREFIX = '\\\\?\\UNC\\'


@dataclass(frozen=True)
class TraversalLimits:
    """Maximum work one traversal may accept as complete."""

    files: int
    directories: int

    @classmethod
    def production(cls) -> TraversalLimits:
        return cls(
            files=MAX_TRAVERSAL_FILES,
            directories=MAX_TRAVERSAL_DIRECTORIES,
        )


@dataclass(frozen=True)
class TraversalIssue:
    """One skipped or unreadable path observed during traversal.

    ``kind`` says what the walk knows about the path: ``unlisted``, a folder that exists but could not be
    listed; ``unexamined``, an entry whose details could not be read; ``hole``, a folder holding a name that
    cannot be encoded; ``pruned``, a folder a rule or the caller's policy left out; ``outside``, a link leading
    out of the boundary; ``cycle``, a link back to a folder above it; ``limit`` and ``cancelled``, where the walk
    stopped.
    """

    rel_path: str
    reason: str
    affects_completeness: bool
    kind: str = ''


@dataclass(frozen=True)
class TraversedFile:
    """One physical file plus its logical path below the traversal root."""

    path: Path
    rel_path: str


@dataclass(frozen=True)
class TraversalReport:
    """Completeness and bounded-work evidence for one traversal."""

    complete: bool
    directories_seen: int
    files_seen: int
    files_returned: int
    issues: tuple[TraversalIssue, ...] = ()
    error: str | None = None


@dataclass(frozen=True)
class TraversalResult:
    """Deterministic files and their enumeration receipt."""

    files: tuple[TraversedFile, ...]
    report: TraversalReport


@dataclass(frozen=True)
class WalkRules:
    """What one caller takes from a walk; each field means what the `walk_files` argument of that name means.

    ``start``, a normalized POSIX path below the walk root, makes the caller walk only that folder, as a
    `walk_files` call from it would; empty, the caller walks from the root.
    """

    recursive: bool
    start: str = ''
    max_depth: int | None = None
    skip_dirs: frozenset[str] = frozenset()
    limits: TraversalLimits | None = None
    should_descend: Callable[[str], bool] | None = None
    directory_prune_reason: Callable[[str], str | None] | None = None
    keep_file: Callable[[str], bool] | None = None
    cancelled: Callable[[], bool] | None = None
    preserve_aliases: bool = False
    # A caller proving which names are absent needs just one complete directory listing, without any entry stats.
    listed_names: Callable[[Iterable[str]], None] | None = None
    # Discovery checks current targets after enumeration. Give it the spellings in encounter order
    # so it can collapse file aliases at that check, still visiting each directory only once.
    defer_file_identity: bool = False


@dataclass(frozen=True)
class WalkOutcome:
    """One caller's part of a shared walk: its result, or the exception one of its own callbacks raised."""

    traversal: TraversalResult
    raised: Exception | None = None

    def result(self) -> TraversalResult:
        if self.raised is not None:
            raise self.raised
        return self.traversal


class TraversalIncompleteError(OSError):
    """Raised when an authoritative declared-source traversal is incomplete."""

    def __init__(self, report: TraversalReport, *, source: Path | str | None = None):
        self.report = report
        detail = report.error or 'filesystem traversal incomplete'
        if source is not None:
            detail = f'{source}: {detail}'
        super().__init__(
            f'{detail}; directories={report.directories_seen:,}, '
            f'files={report.files_seen:,}, returned={report.files_returned:,}'
        )


def logical_path(path: Path | str) -> Path:
    """Strip a Windows extended-length prefix without touching the filesystem."""

    text = os.fspath(path)
    if os.name != 'nt':
        return Path(text)
    if text.startswith(_WINDOWS_UNC_PREFIX):
        return Path('\\\\' + text[len(_WINDOWS_UNC_PREFIX):])
    if text.startswith(_WINDOWS_EXTENDED_PREFIX):
        return Path(text[len(_WINDOWS_EXTENDED_PREFIX):])
    return Path(text)


def physical_path(path: Path | str) -> Path:
    """Return an absolute path that can reach long files on Windows."""

    text = os.path.abspath(os.fspath(logical_path(path)))
    if os.name != 'nt' or text.startswith(_WINDOWS_EXTENDED_PREFIX):
        return Path(text)
    if text.startswith('\\\\'):
        return Path(_WINDOWS_UNC_PREFIX + text[2:])
    return Path(_WINDOWS_EXTENDED_PREFIX + text)


def resolved_logical_path(path: Path | str) -> Path:
    """Resolve aliases while returning a prefix-free path for identity/output."""

    resolved = os.path.realpath(os.fspath(physical_path(path)))
    return Path(os.path.abspath(os.fspath(logical_path(resolved))))


def logical_relative_path(path: Path | str, root: Path | str) -> str:
    """Return a resolved, prefix-free POSIX path below ``root``."""

    resolved = resolved_logical_path(path)
    root_resolved = resolved_logical_path(root)
    return resolved.relative_to(root_resolved).as_posix()


def renamed_by_case(path: Path, root: Path, *, reported: str | None = None, deletion_hint: bool = False) -> bool:
    """Whether the filesystem reports a different case spelling of this workspace path.

    Windows realpath obtains the stored spelling. POSIX realpath can echo the caller's case on a
    case-insensitive mount. There, check directory entries for ambiguous components. An unpaired delete
    hint may name an already absent entry on a case-sensitive mount as well.
    """
    relative = logical_path(path).relative_to(logical_path(root))
    if reported is None:
        try:
            reported = logical_relative_path(path, root)
        except ValueError:
            return False  # A link leading elsewhere is handled by the caller's containment rules.
    spelling = relative.as_posix()
    if reported != spelling:
        return reported.casefold() == spelling.casefold()
    if os.name == 'nt' and (not deletion_hint or file_probe.path_exists(path, follow_symlinks=False)):
        return False
    parent = root
    for name in relative.parts:
        other = name.swapcase()
        if name != other and (file_probe.path_exists(parent / other, follow_symlinks=False)
                              or (deletion_hint and not file_probe.path_exists(parent / name, follow_symlinks=False))):
            try:
                with os.scandir(parent) as entries:
                    folded, found = name.casefold(), False
                    for entry in entries:
                        if entry.name == name:
                            break
                        if entry.name.casefold() == folded:
                            found = True
                    else:
                        if found:
                            return True
            except (FileNotFoundError, NotADirectoryError):
                return False
        parent = parent / name
    return False


def usable_path(path: Path | str) -> Path:
    """Use ordinary paths when safe and extended paths only when required."""

    logical = logical_path(path)
    if os.name == 'nt' and len(str(logical)) >= 260:
        return physical_path(logical)
    return logical


def _normal_name(name: str) -> str:
    return os.path.normcase(name) if os.name == 'nt' else name


def _identity(physical: str) -> tuple[int, int] | str:
    """A directory's identity from its physical path, so aliases collapse."""
    try:
        info = os.stat(physical, follow_symlinks=True)
    except OSError:
        return _normal_name(str(resolved_logical_path(physical)))
    return info.st_dev, info.st_ino


def _resolved_path_identity(path: Path | str) -> str:
    """Collapse path aliases without collapsing distinct hardlink names."""

    return _normal_name(str(resolved_logical_path(path)))


def _resolves_within(path: Path | str, boundary: str) -> bool:
    """Whether ``path`` resolves inside ``boundary``, a normalized resolved path."""
    candidate = _normal_name(str(resolved_logical_path(path)))
    try:
        return os.path.commonpath((candidate, boundary)) == boundary
    except ValueError:
        return False


def _leads_elsewhere(entry: os.DirEntry) -> bool:
    """Whether a listed directory is a link or another reparse point.

    Only such a directory can resolve outside the folder that lists it; the
    answer comes from the listing itself, so ordinary folders cost nothing.
    """
    if isinstance(entry, _SpilledEntry):
        return entry.kind == 'link'
    try:
        if entry.is_symlink():
            return True
        if os.name == 'nt':
            attributes = entry.stat(follow_symlinks=False).st_file_attributes
            return bool(attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)
    except OSError:
        return True
    return False


def _report_path(rel_path: str) -> str:
    return rel_path or '.'


def _depth(rel_path: str) -> int:
    return rel_path.count('/') + 1 if rel_path else 0


class _Walk:
    """One caller's state in a walk: its own limits, counters, alias records, files, issues and first error.

    A caller's walk ends on its own: at one of its safety limits, at a cancellation it observes, or when one of
    its callbacks raises. The other callers walk on. Its methods take paths below the walk root and hand the
    caller paths below the folder its walk began at.
    """

    def __init__(self, rules: WalkRules):
        limits = rules.limits or TraversalLimits.production()
        if limits.files < 1 or limits.directories < 1:
            raise ValueError('traversal limits must be positive')
        if rules.max_depth is not None and rules.max_depth < 0:
            raise ValueError('maximum traversal depth cannot be negative')
        self.rules = rules
        self.limits = limits
        self.entry_limit = limits.files + limits.directories
        self.skips = {_normal_name(name) for name in rules.skip_dirs}
        self.visited_dirs: set[tuple[int, int] | str] = set()
        self.visited_files: set[tuple[int, int] | str] = set()
        self.files: list[TraversedFile] = []
        self.issues: list[TraversalIssue] = []
        self.directories_seen = 0
        self.files_seen = 0
        self.error: str | None = None
        self.ended = False
        self.raised: Exception | None = None
        self.base = ''
        self.base_depth = 0

    def begin(self, rel_path: str, depth: int) -> None:
        """Begin this caller's walk at a folder the walk reached, as spelled there and at that depth."""
        self.base, self.base_depth = rel_path, depth

    def local(self, rel_path: str) -> str:
        """A path below the walk root as this caller's own walk names it: below the folder it began at."""
        return rel_path[len(self.base) + 1:] if self.base else rel_path

    def call(self, callback: Callable, *args):
        """Run one of this caller's callbacks; an exception ends this caller's walk and is kept for its outcome."""
        try:
            return callback(*args)
        except Exception as exc:  # noqa: BLE001 - handed back unchanged by WalkOutcome.result
            self.raised, self.ended = exc, True
            return None

    def note(self, rel_path: str, reason: str, affects_completeness: bool, kind: str, *,
             error: str | None = None) -> None:
        """Record what this caller's walk met at a path; ``error`` becomes its error unless it already has one."""
        if error is not None:
            self.error = self.error or error
        self.issues.append(TraversalIssue(_report_path(self.local(rel_path)), reason, affects_completeness, kind))

    def end(self, error: str, rel_path: str, reason: str, kind: str) -> None:
        self.note(rel_path, reason, True, kind)
        self.error, self.ended = error, True

    def stopped(self, rel_path: str) -> bool:
        """Whether this caller's walk has ended; a cancellation observed now ends it."""
        if self.ended:
            return True
        if self.rules.cancelled is None or not self.call(self.rules.cancelled):
            return self.ended
        self.end('TraversalCancelled', rel_path, 'traversal cancelled', 'cancelled')
        return True

    def enter(self, identity, ancestors: frozenset, rel_path: str) -> frozenset | None:
        """The folders above this one on this caller's path, now with it; None when this caller does not list it."""
        if self.rules.preserve_aliases:
            if identity in ancestors:
                self.note(rel_path, 'directory alias cycle', False, 'cycle')
                return None
            ancestors = ancestors | {identity}
        elif identity in self.visited_dirs:
            return None
        else:
            self.visited_dirs.add(identity)
        self.directories_seen += 1
        if self.directories_seen > self.limits.directories:
            self.end('TraversalDirectoryLimitExceeded', rel_path,
                     f'directory safety limit exceeded ({self.limits.directories:,})', 'limit')
            return None
        return ancestors

    def descends(self, name: str, rel_path: str, depth: int) -> bool:
        """Whether this caller walks into a folder its listing holds, recording why when its policy prunes it."""
        if _normal_name(name) in self.skips:
            self.note(rel_path, f'matched skip-dir {name!r}', False, 'pruned')
            return False
        depth -= self.base_depth
        in_scope = self.rules.recursive and (self.rules.max_depth is None or depth < self.rules.max_depth)
        if in_scope and self.rules.directory_prune_reason is not None:
            reason = self.call(self.rules.directory_prune_reason, self.local(rel_path))
            if reason is not None:
                self.note(rel_path, reason, False, 'pruned')
                return False
        return (in_scope and not self.ended and (
            self.rules.should_descend is None or bool(self.call(self.rules.should_descend, self.local(rel_path)))))

    def take(self, entry: os.DirEntry, rel_path: str, resolved: Callable[[], str]) -> None:
        """Count one file this caller's walk reached, and hold it when the caller keeps it."""
        self.files_seen += 1
        if self.files_seen > self.limits.files:
            self.end('TraversalFileLimitExceeded', rel_path, f'file safety limit exceeded ({self.limits.files:,})',
                     'limit')
            return
        rel_path = self.local(rel_path)
        if self.rules.keep_file is not None and not self.call(self.rules.keep_file, rel_path):
            return
        if not self.rules.preserve_aliases and not self.rules.defer_file_identity:
            identity = resolved()
            if identity in self.visited_files:
                return
            self.visited_files.add(identity)
        self.files.append(TraversedFile(path=usable_path(entry.path), rel_path=rel_path))

    def outcome(self) -> WalkOutcome:
        if not self.rules.defer_file_identity:
            self.files.sort(key=lambda item: item.rel_path)
        self.issues.sort(key=lambda item: (item.rel_path, item.reason))
        report = TraversalReport(
            complete=self.error is None,
            directories_seen=self.directories_seen,
            files_seen=self.files_seen,
            files_returned=len(self.files),
            issues=tuple(self.issues),
            error=self.error,
        )
        return WalkOutcome(TraversalResult(files=tuple(self.files), report=report), self.raised)


class _SpilledEntry:
    """The same directory-entry classification that the in-memory listing exposes."""

    def __init__(self, folder, name, kind, error):
        self.name, self.path = name, os.path.join(folder, name)
        self.kind, self.error = kind, error

    def is_dir(self, *, follow_symlinks):
        if self.error is not None:
            raise self.error
        return self.kind in ('folder', 'link')

    def is_file(self, *, follow_symlinks):
        return self.kind == 'file'


class _SpilledListing:
    def __init__(self, conn, folder, *, names_only):
        self.conn, self.folder, self.names_only = conn, folder, names_only
        self.errors = {}
        conn.execute('CREATE TABLE names(folded TEXT,name TEXT,kind TEXT,PRIMARY KEY(folded,name)) WITHOUT ROWID')

    def add(self, entries):
        def records():
            for entry in entries:
                kind = 'other'
                if not self.names_only:
                    try:
                        if entry.is_dir(follow_symlinks=True):
                            kind = 'link' if _leads_elsewhere(entry) else 'folder'
                        elif entry.is_file(follow_symlinks=True):
                            kind = 'file'
                    except OSError as exc:
                        self.errors[entry.name] = exc.with_traceback(None)
                yield _normal_name(entry.name), entry.name, kind

        self.conn.executemany('INSERT INTO names VALUES(?,?,?)', records())

    def __iter__(self):
        return (_SpilledEntry(self.folder, name, kind, self.errors.get(name)) for name, kind in self.conn.execute(
            'SELECT name,kind FROM names ORDER BY folded,name'))


def _listed(physical: str, rel_path: str, listing: dict, scope):
    """List once for all observers. Spill a high-fanout folder in sorted windows."""
    try:
        with os.scandir(physical) as iterator:
            entries = []
            count, spilled = 0, None
            limit = min(walk.entry_limit for walk in listing)
            cancellable = [walk for walk in listing if walk.rules.cancelled is not None]

            for entry in iterator:
                for walk in tuple(cancellable):
                    if walk.stopped(rel_path):
                        if walk.raised is None:
                            walk.note(rel_path, 'TraversalCancelled', True, 'cancelled')
                        del listing[walk]
                        cancellable.remove(walk)
                if count >= limit:
                    for walk in tuple(listing):
                        if count >= walk.entry_limit:
                            walk.end('TraversalEntryLimitExceeded', rel_path, 'TraversalEntryLimitExceeded', 'limit')
                            del listing[walk]
                            if walk in cancellable:
                                cancellable.remove(walk)
                    limit = min((walk.entry_limit for walk in listing), default=0)
                if not listing:
                    return None
                try:
                    entry.name.encode('utf-8')
                except UnicodeError:
                    for walk in listing:
                        walk.note(rel_path, 'a name that cannot be encoded', True, 'hole',
                                  error='TraversalNameEncodingError')
                    continue
                entries.append(entry)
                count += 1
                if len(entries) == WINDOW:
                    if spilled is None:
                        spilled = _SpilledListing(scratch_database(scope), physical,
                                                  names_only=all(w.rules.listed_names for w in listing))
                    spilled.add(entries)
                    entries.clear()
            if spilled is not None:
                spilled.add(entries)
                return spilled
            entries.sort(key=lambda entry: (_normal_name(entry.name), entry.name))
            return entries
    except OSError as exc:
        for walk in listing:
            walk.note(rel_path, f'unreadable: {exception_text.error_kind(exc)}', True, 'unlisted',
                      error=exception_text.type_name(exc))
        return None


def walk_shared(
    root: Path,
    rules: Sequence[WalkRules],
    *,
    containment_root: Path | None = None,
) -> tuple[WalkOutcome, ...]:
    """Walk the files below ``root`` once for several callers, each under its own rules.

    Each folder any caller walks into is listed once, and each caller receives exactly what a walk of its own
    would give it, in the same order: its callbacks run only for the folders and files its own walk reaches, and
    its limits, alias records, issues and first error are its own. A caller that preserves aliases walks every
    spelling of a folder while another skips a folder it already walked. A safety limit, a cancellation or an
    exception from one caller's callback ends that caller's walk alone; the exception is raised again by its
    outcome's ``result()``.

    A caller with a ``start`` gets what a walk of its own from that folder gives, with paths below it: it joins
    where the walk reaches the folder by that path, or walks it once the walk is done when no caller's walk
    reached it. Its files' paths are spelled through the folders the walk took.
    """
    walks = [_Walk(item) for item in rules]
    root_logical = resolved_logical_path(root)
    root_physical = str(physical_path(root_logical))
    boundary_root = root_logical
    if containment_root is not None and os.fspath(containment_root) != os.fspath(root):
        boundary_root = resolved_logical_path(containment_root)
    boundary = _normal_name(str(boundary_root))
    # The callers yet to begin, by the folder they begin at as the platform compares names.
    waiting: dict[str, list[_Walk]] = {}
    for walk in walks:
        waiting.setdefault(_normal_name(walk.rules.start), []).append(walk)
    # Each entry: physical path, path below the root, depth, whether the folder may resolve elsewhere, and the
    # callers walking into it, each with the folders above it on its own path. Folders below a checked folder
    # stay inside it unless they are links themselves, so only a folder a walk begins at and links resolve.
    stack: list[tuple[str, str, int, bool, dict]] = []

    while stack or waiting:
        if not stack:
            # No walk reached these folders: begin at the shallowest, whose walk may reach the others.
            group = waiting.pop(min(waiting, key=lambda key: (_depth(waiting[key][0].rules.start), key)))
            start = group[0].rules.start
            physical = os.path.join(root_physical, *start.split('/')) if start else root_physical
            for walk in group:
                walk.begin(start, _depth(start))
            stack.append((physical, start, _depth(start), True, dict.fromkeys(group, frozenset())))
        current_physical, current_rel, current_depth, may_lead_elsewhere, interest = stack.pop()
        for walk in waiting.pop(_normal_name(current_rel), ()) if waiting else ():
            walk.begin(current_rel, current_depth)
            interest[walk] = frozenset()
        interest = {walk: ancestors for walk, ancestors in interest.items() if not walk.stopped(current_rel)}
        if not interest:
            continue
        if may_lead_elsewhere and not _resolves_within(current_physical, boundary):
            for walk in interest:
                walk.note(current_rel, 'resolves outside traversal boundary (symlink/junction)', False, 'outside')
            continue

        directory_identity = _identity(current_physical)
        listing = {}
        for walk, ancestors in interest.items():
            entered = walk.enter(directory_identity, ancestors, current_rel)
            if entered is not None:
                listing[walk] = entered
        if not listing:
            continue
        with ExitStack() as scope:
            entries = _listed(current_physical, current_rel, listing, scope)
            if entries is None:
                continue
            for walk in tuple(listing):
                if walk.rules.listed_names is not None:
                    if walk.error is None:
                        walk.call(walk.rules.listed_names, (entry.name for entry in entries))
                    del listing[walk]

            child_directories = []
            for entry in entries:
                entry_rel = f'{current_rel}/{entry.name}' if current_rel else entry.name
                listing = {walk: ancestors for walk, ancestors in listing.items() if not walk.stopped(entry_rel)}
                if not listing:
                    break
                try:
                    is_directory = entry.is_dir(follow_symlinks=True)
                    is_file = (
                        False
                        if is_directory
                        else entry.is_file(follow_symlinks=True)
                    )
                except OSError as exc:
                    for walk in listing:
                        walk.note(entry_rel, f'unreadable: {exception_text.error_kind(exc)}', True, 'unexamined',
                                  error=exception_text.type_name(exc))
                    continue

                if is_directory:
                    inside = {walk: ancestors for walk, ancestors in listing.items()
                              if walk.descends(entry.name, entry_rel, current_depth)}
                    if inside:
                        child_directories.append((entry.path, entry_rel, current_depth + 1, _leads_elsewhere(entry),
                                                  inside))
                    continue
                if not is_file:
                    continue
                resolved: list[str] = []

                def identity(entry: os.DirEntry = entry, resolved: list[str] = resolved) -> str:
                    if not resolved:
                        resolved.append(_resolved_path_identity(entry.path))
                    return resolved[0]

                for walk in listing:
                    walk.take(entry, entry_rel, identity)

        # The stack is LIFO; reverse to visit the sorted first directory first.
        stack.extend(reversed(child_directories))

    return tuple(walk.outcome() for walk in walks)


def walk_files(
    root: Path,
    *,
    recursive: bool,
    max_depth: int | None = None,
    skip_dirs: frozenset[str] = frozenset(),
    containment_root: Path | None = None,
    limits: TraversalLimits | None = None,
    should_descend: Callable[[str], bool] | None = None,
    directory_prune_reason: Callable[[str], str | None] | None = None,
    keep_file: Callable[[str], bool] | None = None,
    cancelled: Callable[[], bool] | None = None,
    preserve_aliases: bool = False,
    defer_file_identity: bool = False,
) -> TraversalResult:
    """Walk files below ``root`` with deterministic ordering and a receipt.

    Directory aliases are followed only while their resolved target remains
    inside ``containment_root``.  File and directory identities prevent aliases
    or junction cycles from multiplying results. ``directory_prune_reason``
    applies caller policy before descent and records its returned reason as a
    non-completeness issue; ``should_descend`` remains a silent search-pruning
    predicate for paths that cannot match a requested pattern. ``keep_file``
    receives each visited file's relative path and decides whether the result
    holds it; every visited file still counts toward ``files_seen`` and the
    safety limits, so a caller that needs few files holds only those.
    ``cancelled`` interrupts enumeration with an incomplete receipt. Name
    inventories use ``preserve_aliases`` to keep each eligible lexical path;
    that mode prunes ancestor cycles instead of every repeated directory.
    ``defer_file_identity`` leaves file aliases for the caller to collapse after the walk.
    """
    rules = WalkRules(
        recursive=recursive, max_depth=max_depth, skip_dirs=skip_dirs, limits=limits, should_descend=should_descend,
        directory_prune_reason=directory_prune_reason, keep_file=keep_file, cancelled=cancelled,
        preserve_aliases=preserve_aliases, defer_file_identity=defer_file_identity,
    )
    return walk_shared(root, (rules,), containment_root=containment_root)[0].result()


__all__ = [
    'MAX_TRAVERSAL_DIRECTORIES',
    'MAX_TRAVERSAL_FILES',
    'TraversalIncompleteError',
    'TraversalIssue',
    'TraversalLimits',
    'TraversalReport',
    'TraversalResult',
    'TraversedFile',
    'WalkOutcome',
    'WalkRules',
    'logical_path',
    'logical_relative_path',
    'physical_path',
    'renamed_by_case',
    'resolved_logical_path',
    'usable_path',
    'walk_files',
    'walk_shared',
]
