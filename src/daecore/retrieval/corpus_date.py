"""Per-document temporal stamp resolution for the corpus index.

A document's `corpus_date` is derived once at ingest and stamped onto every
chunk of that document: a day (``YYYY-MM-DD``) where only a day is known, or a
UTC instant (with fractional seconds when present) where a timestamp exists. A
timestamp keeps its instant: a day filter places it on the day that instant falls
on in the request's calendar, never on the day written beside its offset. It
orders corpus hits in browse's date order. Resolution order (first non-None wins) reflects
descending author intent:

  1. frontmatter `date:` (or `updated:`) — explicit, authored.
  2. a design-doc `> **Date:**` header, or an in-body supersession/update
     marker, near the document head.
  3. the file's last commit instant, in the repository that actually contains
     it (a nested repository, or one whose top level lies above the workspace,
     included), and only while the file is at HEAD with no uncommitted change,
     so the date describes the text being indexed.

The first two tiers are dated in the document; the third was last committed.
That basis travels with the date as an optional passage metadata key.

`corpus_date` is temporal metadata only: it is deliberately NOT part of the
content identity, so a git-derived date changing across rebuilds (the doc
was recommitted) does not replace the content or its vectors. Every tier is fail-soft — none may raise into the ingest
path, so an unresolved date degrades to None (NULL column), never an exception.
"""
from __future__ import annotations

import hashlib
import os
import re
import subprocess
import tempfile
import time
from collections.abc import Callable
from contextlib import ExitStack, closing, nullcontext
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from daecore.documents._markdown import front_matter
from daecore.evidence_dates import DATED_IN_DOCUMENT, LAST_COMMITTED
from daecore.relay_support.diagnostics import stderr_note
from daecore.relay_support.environment import child_environment
from daecore.subprocesses import executable_path, no_window_kwargs
from daecore.time_utils import leading_instant, utc_instant

# Anchored YYYY-MM-DD. Used to take the day out of a frontmatter or marker value
# that names no offset. Not a full calendar check — a structurally-valid date is
# enough for ordering; date order treats an impossible day as no date.
_ISO_DATE_RE = re.compile(r"(\d{4}-\d{2}-\d{2})")

# In-body marker: an explicit `superseded`/`updated`-prefixed date only. Kept
# deliberately narrow — scanning the whole body for any date would false-match
# an unrelated date mentioned in prose. Searched against the document head only.
_BODY_MARKER_RE = re.compile(
    r"(?im)^\s*(?:>?\s*)?(?:\*{0,2})(?:superseded|updated)\b[^\n]*?"
    r"(\d{4}-\d{2}-\d{2})",
)
# The design docs' status block: `> **Date:** 2026-10-06`.
_DATE_HEADER_RE = re.compile(r"(?im)^\s*(?:>\s*)?\*\*Date:\*\*\s*(\d{4}-\d{2}-\d{2})")

# Git fallback timeout. A hung `git log` must never stall a rebuild; a few
# seconds is ample for a single-file last-commit lookup on any real repo.
_GIT_TIMEOUT_SECONDS = 5.0

# Full-history walk timeout for the batched date map. In a linear history one
# bounded walk per (repo, HEAD) replaces a subprocess per undated document; a
# failed walk or a merge leaves the per-file lookup, so a huge-history timeout
# costs nothing but that lookup.
_GIT_BATCH_TIMEOUT_SECONDS = 30.0

# Keep one history map per repository between ingests. Each ingest retains
# its own map, so overlapping reads of different HEADs never evict each other.
_REPO_DATES_CACHE: dict[str, tuple[str, dict[str, str] | None]] = {}

# repo top level str -> (head sha, the paths at that head). Only each
# repository's latest HEAD is kept: an ingest always reads the current one.
_TRACKED_CACHE: dict[str, tuple[str, dict[str, str]]] = {}


def parse_frontmatter(text: str | None) -> dict[str, str]:
    """Read only date and updated from a leading YAML front matter block.

    Values retain the existing lowercase timestamp convention. Other keys
    have no structured meaning here; the source text is never changed.
    """
    if not text:
        return {}
    block_match = front_matter(text)
    # A TOML block's multi-line strings can hold a `date:` line; these YAML-line
    # reads would take it for the field.
    if not block_match or block_match.group(1) != '---':
        return {}
    block = block_match.group(2)
    out: dict[str, str] = {}
    for key in ("date", "updated"):
        km = re.search(rf'^{key}:\s*["\']?(.+?)["\']?\s*$', block, re.MULTILINE | re.IGNORECASE)
        if km:
            out[key] = km.group(1).strip().lower()
    return out


def _normalize_iso_date(raw: str | None) -> str | None:
    """The UTC instant of a timestamp that names its offset, else its day, else None.

    An author's full timestamp keeps its time; a bare date or a time with no
    offset keeps only its leading day; anything without a date shape is None.
    """
    if not raw or not isinstance(raw, str):
        return None
    instant = leading_instant(raw)
    if instant is not None:
        return instant
    m = _ISO_DATE_RE.search(raw)
    if m is None:
        return None
    return leading_instant(raw[m.start():]) or m.group(1)


def _date_from_frontmatter(frontmatter: dict[str, str] | None) -> str | None:
    """Frontmatter `date:` then `updated:` — explicit author intent.

    Reads the dict produced by `parse_frontmatter`. Values are validated to a date shape so a
    free-text `date: soon` falls through instead of stamping garbage.
    """
    if not frontmatter:
        return None
    for key in ("date", "updated"):
        resolved = _normalize_iso_date(frontmatter.get(key))
        if resolved is not None:
            return resolved
    return None


def _date_from_body(content: str | None) -> str | None:
    """A `> **Date:**` header, else an explicit `superseded`/`updated`-prefixed
    date, in the document head."""
    if not content:
        return None
    m = _DATE_HEADER_RE.search(content) or _BODY_MARKER_RE.search(content)
    return (leading_instant(content[m.start(1):]) or m.group(1)) if m else None


def _git_probe(start: Path, *, with_paths=False, budget=None) -> tuple[Path, str, list[str]] | None:
    """The top level and HEAD, with the objects and index paths when opening an inspection.

    The probe doubles as the repo-presence check: outside a work tree (or
    without a git binary, or before a first commit) it fails and the git tier
    degrades to None.
    """
    try:
        command = [executable_path("git"), "rev-parse", "--is-inside-work-tree", "--show-toplevel", "HEAD"]
        if with_paths:
            command.extend(["--path-format=absolute", "--git-path", "objects", "--git-path", "index"])
        probe = subprocess.run(
            command,
            env=child_environment(), cwd=str(start),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_GIT_TIMEOUT_SECONDS if budget is None else budget(_GIT_TIMEOUT_SECONDS),
            check=True,
            **no_window_kwargs(),
        )
    except Exception:  # noqa: BLE001 - an unreadable repository never vouches for a commit date
        return None
    lines = probe.stdout.splitlines()
    if len(lines) != (5 if with_paths else 3) or lines[0] != "true" or not all(lines[1:]):
        return None
    return Path(lines[1]), lines[2], lines[3:]


def _tracked_paths(top: Path, head: str, inspect) -> dict[str, str] | None:
    """Committed regular files and their blob IDs, obtained from the same tree listing."""
    cached = _TRACKED_CACHE.get(str(top))
    if cached is not None and cached[0] == head:
        return cached[1]
    try:
        listing = inspect(['ls-tree', '-r', '-z', head], timeout=_GIT_BATCH_TIMEOUT_SECONDS)
        tracked = {}
        for entry in listing.stdout.split('\0'):
            if entry:
                header, path = entry.split('\t', 1)
                mode, kind, blob = header.split()
                if kind == 'blob' and mode in ('100644', '100755'):
                    tracked[path] = blob
    except Exception:  # noqa: BLE001 - an unread tree never vouches for a commit date
        return None
    _TRACKED_CACHE[str(top)] = (head, tracked)
    return tracked


def _git_repo_dates(root: Path, head: str, inspect) -> dict[str, str] | None:
    """One full-history `git log --name-only` walk -> {posix relpath: UTC instant}.

    Newest-first, so the first commit listing a path is its last-touch date
    (`setdefault`). NUL framing preserves exact filenames, including characters
    Git would quote even with core.quotePath=false.
    Returns None (cached) when the walk fails or meets a merge, whose entry
    names no paths, so content a merge resolved would take an older parent's
    date; callers then degrade to the per-file lookup, which dates a file by
    the last commit that changed it.
    """
    key = str(root)
    cached = _REPO_DATES_CACHE.get(key)
    if cached is not None and cached[0] == head:
        return cached[1]
    try:
        walk = inspect(['log', '-z', '--format=%x00%x01%cI %P', '--name-only', head],
                            timeout=_GIT_BATCH_TIMEOUT_SECONDS)
    except Exception:  # noqa: BLE001 - dating is best-effort; a failed walk takes the per-file lookup
        _REPO_DATES_CACHE[key] = (head, None)
        return None
    dates: dict[str, str] = {}
    current: str | None = None
    header = first_path = False
    for field in walk.stdout.split('\0'):
        if not field:
            header = True
            continue
        if header:
            if not field.startswith('\x01'):
                _REPO_DATES_CACHE[key] = (head, None)
                return None
            instant, _, parents = field[1:].partition(" ")
            if len(parents.split()) > 1:
                _REPO_DATES_CACHE[key] = (head, None)
                return None
            current = utc_instant(instant)
            header, first_path = False, True
        elif current:
            # Git inserts one newline before a commit's first path. A newline
            # belonging to the filename itself must survive it.
            path = field.removeprefix('\n') if first_path else field
            first_path = False
            if path:
                dates.setdefault(path, current)
    _REPO_DATES_CACHE[key] = (head, dates)
    return dates


def _git_commit_date_single(source_path: str, head: str, inspect) -> str | None:
    """Per-file `git log -1`, used when the batch walk failed or met a merge."""
    try:
        result = inspect(['log', '-1', '--format=%cI', head, '--', f':(literal){source_path}'],
                              timeout=_GIT_TIMEOUT_SECONDS)
    except Exception:  # noqa: BLE001 - dating is best-effort; any git failure reads undated
        return None
    return utc_instant(result.stdout.strip())


def _repository_start(path: Path, boundary: Path) -> Path:
    """Where to ask git about ``path``.

    The nearest directory below ``boundary`` (the workspace root) with a
    ``.git`` entry owns a nested repository's files, which the workspace's own
    repository does not track. Anything else is asked from the workspace root,
    and git finds that repository wherever it lies, above the root included.
    """
    directory = path.parent
    while directory != boundary and boundary in directory.parents:
        if (directory / ".git").exists():
            return directory
        directory = directory.parent
    return boundary


def _git_inspection(root: Path, head: str, paths: list[str], resources: ExitStack, *, budget=None):
    """Read Git objects and status without source-controlled executable settings.

    Retain only built-in checkout conversions. The private control directory
    disables helpers and lazy fetch for every history and working-tree read.
    Its owner keeps it for one ingest and removes it when that ingest closes.
    """
    options = dict(cwd=str(root), capture_output=True, text=True, encoding='utf-8',
                   errors='replace', timeout=_GIT_TIMEOUT_SECONDS, **no_window_kwargs())
    def remaining(limit):
        return limit if budget is None else budget(limit)

    options['timeout'] = remaining(_GIT_TIMEOUT_SECONDS)
    settings = subprocess.run([executable_path('git'), 'config', '--null', '--get-regexp',
                               r'^core\.(autocrlf|eol|filemode|ignorecase|symlinks)$'],
                              env=child_environment(), check=False, **options)
    if settings.returncode not in (0, 1):
        raise OSError('unsupported Git inspection settings')
    config = ['[core]', 'bare = false', 'fsmonitor = false', 'quotePath = false']
    for item in settings.stdout.split('\0'):
        if not item:
            continue
        key, value = item.split('\n', 1)
        if key not in {'core.autocrlf', 'core.eol', 'core.filemode', 'core.ignorecase', 'core.symlinks'}:
            raise OSError('unsupported Git inspection settings')
        if value.lower() not in {'true', 'false', 'yes', 'no', 'on', 'off', '0', '1', 'input', 'lf', 'crlf', 'native'}:
            raise OSError('unsupported Git inspection settings')
        config.append(f'{key[5:]} = {value.lower()}')
    environment = {key: value for key, value in child_environment().items()
                   if not key.startswith('GIT_')}
    environment.update(GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL=os.devnull,
                       GIT_CONFIG_SYSTEM=os.devnull, GIT_INDEX_FILE=paths[1],
                       GIT_OBJECT_DIRECTORY=paths[0], GIT_NO_LAZY_FETCH='1')
    temporary = resources.enter_context(tempfile.TemporaryDirectory(prefix='daecore-git-read-'))
    control = Path(temporary)
    (control / 'objects').mkdir()
    (control / 'refs').mkdir()
    (control / 'HEAD').write_text(head + '\n', encoding='ascii')
    (control / 'config').write_text('\n'.join(config) + '\n', encoding='ascii')
    # Decode NUL-framed output ourselves: text mode normalizes CR/CRLF, which
    # would change valid POSIX filenames and can collapse distinct paths.
    raw_options = {key: value for key, value in options.items() if key not in {'text', 'encoding', 'errors'}}

    def inspect(arguments: list[str], *, timeout: float, stdin=None):
        result = subprocess.run(
            [executable_path('git'), '--no-optional-locks', f'--git-dir={control}', f'--work-tree={root}',
             *arguments],
            env=environment, check=True, stdin=stdin, **dict(raw_options, timeout=remaining(timeout), **no_window_kwargs()),
        )
        # Keep undecodable filename bytes distinct from valid Unicode paths.
        result.stdout = result.stdout.decode('utf-8', errors='surrogateescape')
        return result

    return inspect


def _uncommitted_paths(inspect, paths: list[str] | None = None) -> frozenset[str] | None:
    """Tracked paths whose working copy differs from HEAD, among ``paths`` (relative to the repository's top) when
    given, or None when unknown."""
    if paths is not None and not paths:
        return frozenset()
    scope = [] if paths is None else ['--', *(f':(literal){path}' for path in paths)]
    try:
        status = inspect([
            'status', '--porcelain=v1', '-z', '--untracked-files=no', '--ignore-submodules=all', *scope,
        ], timeout=_GIT_BATCH_TIMEOUT_SECONDS)
    except Exception:  # noqa: BLE001 - an unknown state never vouches for a commit date
        return None
    entries = status.stdout.split("\x00")
    changed: set[str] = set()
    index = 0
    while index < len(entries):
        entry = entries[index]
        index += 1
        if len(entry) < 4:
            continue
        changed.add(entry[3:])
        if "R" in entry[:2] or "C" in entry[:2]:
            # A rename or copy names its source in the next field.
            if index < len(entries):
                changed.add(entries[index])
            index += 1
    return frozenset(changed)


@dataclass(frozen=True)
class _Repository:
    """One repository as one ingest read it. ``scope`` names the paths whose working-tree state was read, when the
    read was for those files alone; None means every path."""

    top: Path
    head: str
    uncommitted: frozenset[str]
    inspect: Callable[..., subprocess.CompletedProcess[str]]
    scope: frozenset[str] | None = None

    @cached_property
    def tracked(self) -> dict[str, str]:
        """Only a potentially clean path needs the inventory of the whole committed tree."""
        return _tracked_paths(self.top, self.head, self.inspect) or {}

    def matches_capture(self, relative: str, capture: Path) -> bool:
        """Compare the private copy to HEAD, even if the working tree changed after status ran."""
        expected = self.tracked[relative]
        try:
            with capture.open('rb') as stream:
                digest = hashlib.new('sha256' if len(expected) == 64 else 'sha1', usedforsecurity=False)
                digest.update(f'blob {os.fstat(stream.fileno()).st_size}\0'.encode('ascii'))
                if hashlib.file_digest(stream, lambda: digest).hexdigest() == expected:
                    return True
                # Git may normalize checkout bytes. Use only the isolated inspector's built-in conversions.
                stream.seek(0)
                result = self.inspect(['hash-object', '--stdin', f'--path={relative}'],
                                      timeout=_GIT_TIMEOUT_SECONDS, stdin=stream)
                return result.stdout.strip() == expected
        except (OSError, ValueError, subprocess.SubprocessError):
            return False

    @cached_property
    def dates(self) -> dict[str, str] | None:
        return _git_repo_dates(self.top, self.head, self.inspect)


# Past this many files, reading the whole working tree's state once costs less than naming each file.
_SCOPED_STATUS_LIMIT = 64


def _read_repository(start: Path, resources: ExitStack, *, budget=None,
                     scope: frozenset[Path] | None = None) -> _Repository | None:
    probe = _git_probe(start, with_paths=True, budget=budget)
    if probe is None:
        return None
    top, head, paths = probe
    inside = None
    if scope is not None and len(scope) <= _SCOPED_STATUS_LIMIT:
        inside = set()
        for path in scope:
            try:
                inside.add(path.relative_to(top).as_posix())
            except ValueError:
                continue  # Outside this repository's tree: it has no state here.
    try:
        inspect = _git_inspection(top, head, paths, resources, budget=budget)
    except Exception:  # noqa: BLE001 - an unreadable repository never vouches for a commit date
        return None
    # The working tree is read before HEAD: a commit landing in between leaves
    # the files it touched uncommitted, never vouched for by an older HEAD.
    uncommitted = _uncommitted_paths(inspect, None if inside is None else sorted(inside))
    probe = _git_probe(start, budget=budget) if uncommitted is not None else None
    if probe is None or probe[0] != top:
        return None
    _, head, _ = probe
    return _Repository(top, head, uncommitted, inspect, None if inside is None else frozenset(inside))


class GitState:
    """One ingest's reads of the repositories its files live in.

    Each repository is read once per ingest, fresh: a commit date describes a
    file only while the file still matches that commit, so no read is reused
    across ingests. Close the state at the ingest boundary to release its
    sanitized Git control directories. A state made for a few files
    (``paths``) reads the working-tree state of those files alone, so dating
    one edited file costs the same in any size of repository; it dates those
    files and no other.
    """

    def __init__(self, *, deadline: float | None = None, cancelled=None, paths=None) -> None:
        self._repositories: dict[Path, _Repository | None] = {}
        self._resources = ExitStack()
        self._deadline, self._cancelled = deadline, cancelled
        self._scope = None if paths is None else frozenset(Path(path) for path in paths)

    def _budget(self, limit: float) -> float:
        if self._cancelled is not None and self._cancelled():
            raise InterruptedError('Git inspection cancelled')
        remaining = limit if self._deadline is None else min(limit, self._deadline - time.monotonic())
        if remaining <= 0:
            raise TimeoutError('Git inspection deadline reached')
        return remaining

    def close(self) -> None:
        try:
            self._resources.close()
        except OSError as exc:
            # Optional dating must not break an ingest on a cleanup failure.
            stderr_note(f'daecore: Git inspection cleanup failed: {exc}')
        finally:
            self._repositories.clear()

    def repository(self, start: Path) -> _Repository | None:
        if start not in self._repositories:
            self._repositories[start] = _read_repository(start, self._resources, budget=self._budget,
                                                         scope=self._scope)
        return self._repositories[start]

    def repository_for(self, path: Path, *, boundary: Path) -> _Repository | None:
        """Use the nearest owning repository, including nested repositories."""
        return self.repository(_repository_start(path, boundary))

    def unchanged(self, repository: _Repository) -> bool:
        """Whether the real repository still has the captured top level and HEAD."""
        probe = _git_probe(repository.top, budget=self._budget)
        return probe is not None and probe[:2] == (repository.top, repository.head)


def _git_commit_date(
    source_path: str | None, repo_root: Path | str | None, git_state: GitState | None = None,
    captured: Path | None = None,
) -> str | None:
    """Last commit instant for `source_path`, in UTC, or None — never raises.

    Read in the repository that contains the file, and only while the file is
    at HEAD with no uncommitted change: otherwise no commit describes the text
    being indexed. In a linear history it is served from a per-(repo, HEAD)
    date map built by ONE bounded history walk, so a full rebuild over an
    undated corpus costs a few subprocesses per repository; a history with a
    merge costs one per document. Fail-soft on every failure mode: a non-git
    repo, a missing git binary, a failed walk (degrades to the per-file
    lookup), a file absent from HEAD or an unreadable working tree all map to
    None. This tier is best-effort temporal metadata, not a correctness gate.
    """
    if not source_path or repo_root is None:
        return None
    boundary = Path(repo_root)
    path = boundary / str(source_path)
    with closing(GitState(paths=[path])) if git_state is None else nullcontext(git_state) as state:
        repository = state.repository(_repository_start(path, boundary))
        if repository is None:
            return None
        try:
            relative = path.relative_to(repository.top).as_posix()
        except ValueError:
            return None  # Reached through a link outside the repository's own tree.
        if repository.scope is not None and relative not in repository.scope:
            return None  # A state read for other files says nothing of this one's working tree.
        if relative in repository.uncommitted or relative not in repository.tracked:
            return None
        if captured is not None and not repository.matches_capture(relative, captured):
            return None
        dates = repository.dates
        if dates is None:
            return _git_commit_date_single(relative, repository.head, repository.inspect)
        return dates.get(relative)


def resolve_corpus_date(
    source_path: str | None,
    content: str | None,
    frontmatter: dict[str, str] | None,
    *,
    repo_root: Path | str | None = None,
    git_state: GitState | None = None,
    captured: Path | None = None,
) -> tuple[str | None, str | None]:
    """A document's `corpus_date` (a day or a UTC instant) and its basis.

    First of: frontmatter `date:`/`updated:`, then a `> **Date:**` header or
    supersession/update marker (searched in `content`, expected to be the
    document head), both `dated_in_document`; then the last commit,
    `last_committed`. `content` must be the file head text, not a parsed
    section body, so the head tiers see real markers. ``(None, None)`` when no
    tier applies.
    """
    authored = _date_from_frontmatter(frontmatter) or _date_from_body(content)
    if authored is not None:
        return authored, DATED_IN_DOCUMENT
    committed = _git_commit_date(source_path, repo_root, git_state, captured)
    return (committed, LAST_COMMITTED) if committed is not None else (None, None)
