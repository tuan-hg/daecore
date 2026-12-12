"""Per-document temporal stamp resolution for the corpus index.

A document's `corpus_date` is derived once at ingest and stamped onto every
chunk of that document: a day (``YYYY-MM-DD``) where only a day is known, or a
UTC instant (with fractional seconds when present) where a timestamp exists. A
timestamp keeps its instant: a day filter places it on the day that instant falls
on in the request's calendar, never on the day written beside its offset. It
orders corpus hits in browse's date order. The first valid date of these wins,
in descending order of author intent:

  1. the front matter's date field: ``date``, or the field the source's
     ``date_field`` option names.
  2. the front matter's ``updated`` field.
  3. a design-doc `> **Date:**` header, then an in-text supersession/update
     marker, near the top of the text after any front matter.
  4. a day the file name starts with, unless the source's
     ``date_from_filename`` option is false.
  5. the file's last commit instant, in the repository that actually contains
     it (a nested repository, or one whose top level lies above the workspace,
     included), and only while the file is at HEAD with no uncommitted change,
     so the date describes the text being indexed.

The first four tiers are dated in the document; the fifth was last committed.
That basis travels with the date as an optional passage metadata key. A file
no tier dates is shown with the time it was first indexed.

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
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack, closing, nullcontext
from dataclasses import dataclass
from datetime import date, datetime
from functools import cached_property
from pathlib import Path, PurePosixPath

import yaml

from daecore.documents._markdown import front_matter, front_matter_scalars
from daecore.evidence_dates import DATED_IN_DOCUMENT, LAST_COMMITTED
from daecore.relay_support.diagnostics import stderr_note
from daecore.relay_support.environment import child_environment
from daecore.subprocesses import executable_path, no_window_kwargs
from daecore.time_utils import leading_instant, utc_instant

# A written day, as YYYY-MM-DD; a day the calendar does not hold dates nothing.
_DAY_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
# The top of the text the date lines are searched in: a dated header sits near the top of a file.
_DATE_HEAD_CHARS = 4096

# Each line gets its own match attempt. Keep indentation on that line so
# blank lines are scanned once. Only a blockquote can introduce a second
# stretch of whitespace, which may include a line break.
_DATE_LINE_START = r"(?im)^[^\S\n]*(?:>\s*)?"

# In-text marker: an explicit `superseded`/`updated`-prefixed date only. Kept
# deliberately narrow — scanning the whole text for any date would false-match
# an unrelated date mentioned in prose. Searched against the top of the text only.
_BODY_MARKER_RE = re.compile(
    _DATE_LINE_START + r"\*{0,2}(?:superseded|updated)\b[^\n]*?"
    r"(\d{4}-\d{2}-\d{2})",
)
# The design docs' status block: `> **Date:** 2026-10-06`.
_DATE_HEADER_RE = re.compile(_DATE_LINE_START + r"\*\*Date:\*\*\s*(\d{4}-\d{2}-\d{2})")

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


def _day(value: str) -> str | None:
    """The real calendar day a value starts with, or None."""
    match = _DAY_RE.match(value)
    if match is None:
        return None
    try:
        return date.fromisoformat(match.group()).isoformat()
    except ValueError:
        return None


def _stated(value: object) -> str | None:
    """A written date: the first date a value holds, as the UTC instant of a timestamp that names its offset, else
    as its day; None when that date is not a real one.

    A timestamp with no offset keeps only its day, since the moment it names depends on a calendar it does not give.
    """
    found = _DAY_RE.search(value) if isinstance(value, str) else None
    if found is None:
        return None
    written = value[found.start():]
    return leading_instant(written) or _day(written)


def _yaml_time(value: object) -> object:
    """A YAML timestamp as YAML reads it, such as ``2001-12-14 21:59:43.10 -5``: one that names its offset in ISO
    form, so its UTC instant is kept; None for one the calendar does not hold; any other value as written."""
    if not isinstance(value, str) or not yaml.SafeLoader.timestamp_regexp.fullmatch(value.strip()):
        return value
    try:
        parsed = yaml.safe_load(value)
    except (yaml.YAMLError, ValueError, OverflowError):
        return None
    return parsed.isoformat() if isinstance(parsed, datetime) and parsed.tzinfo is not None else value


def _written_dates(text: str, *, reads_front_matter: bool, options: Mapping) -> Iterator[object]:
    """The dates the text states, as written, in the order they count: the front matter's date field and its
    ``updated`` field, where the reader reads front matter, then each dated header and each marker near the top of
    the text after it."""
    block = front_matter(text) if reads_front_matter else None
    if block is not None:
        fields: dict[str, object] = {}
        written = Counter()
        for key, value in front_matter_scalars(block.group(2), block.group(1), text_only=False) or ():
            written[key.casefold()] += 1
            fields.setdefault(key.casefold(), _yaml_time(value) if block.group(1) == '---' else value)
        named = options.get('date_field', 'date')
        # A field written more than once, in any case, states no one date.
        for field in ((named.casefold(),) if isinstance(named, str) else ()) + ('updated',):
            yield fields.get(field) if written[field] == 1 else None
    head = text[block.end() if block is not None else 0:][:_DATE_HEAD_CHARS]
    for pattern in (_DATE_HEADER_RE, _BODY_MARKER_RE):
        for match in pattern.finditer(head):
            yield head[match.start(1):]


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
    text: str | None,
    *,
    reads_front_matter: bool = False,
    options: Mapping | None = None,
    repo_root: Path | str | None = None,
    git_state: GitState | None = None,
    captured: Path | None = None,
) -> tuple[str | None, str | None]:
    """A document's `corpus_date` (a day or a UTC instant) and its basis.

    The first valid date of: the date ``text`` states (``reads_front_matter`` when the file's reader takes its
    leading block as front matter), and the day the file name starts with, both `dated_in_document`; then the last
    commit, `last_committed`. ``options`` are the source's parser options. ``(None, None)`` when no tier applies.
    """
    options = options or {}
    for written in _written_dates(text or '', reads_front_matter=reads_front_matter, options=options):
        stated = _stated(written)
        if stated is not None:
            return stated, DATED_IN_DOCUMENT
    if source_path and options.get('date_from_filename', True):
        named = _day(PurePosixPath(source_path).stem)
        if named is not None:
            return named, DATED_IN_DOCUMENT
    committed = _git_commit_date(source_path, repo_root, git_state, captured)
    return (committed, LAST_COMMITTED) if committed is not None else (None, None)
