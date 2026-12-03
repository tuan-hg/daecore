"""Match ignore patterns exactly as git matches `.gitignore` lines.

A pattern list holds the lines of one `.gitignore` file, or the patterns of a
`daecore.toml` list joined as lines, read relative to the folder in ``base``.
Lines follow gitignore(5): blank lines and lines starting with ``#`` match
nothing; unescaped trailing spaces are dropped; ``!`` brings back a path an
earlier line excluded; a trailing ``/`` matches folders only; a ``/`` at the
start or in the middle anchors the pattern to ``base``, while any other
pattern matches a name at any depth; ``*``, ``?`` and ``[...]`` never match
``/``; ``**/`` matches zero or more folders and a trailing ``/**`` everything
inside; a backslash makes the next character literal.

The last matching line decides, and, as in git, nothing inside an excluded
folder can be brought back. Matching compares UTF-8 bytes like git does, so
``?`` and ``[...]`` match one byte and a case-insensitive list folds ASCII
letters only.

`WorkspaceIgnore` applies a workspace's repository ignore files first and its
`daecore.toml` patterns on top, reading the files itself so git is never
needed at run time. `workspace_ignore_case` gives the case rule every
`daecore.toml` pattern list of a workspace follows.
"""
from __future__ import annotations

import hashlib
import os
import re
import stat
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

_SLASH = ord('/')
_BACKSLASH = ord('\\')
_STAR = ord('*')
_QUESTION = ord('?')
_OPEN_SET = ord('[')
_CLOSE_SET = ord(']')
_COLON = ord(':')
_DASH = ord('-')
_SPACE = ord(' ')
_WILDCARDS = frozenset(b'*?[\\')
_UTF8_BOM = b'\xef\xbb\xbf'
_FOLDER_CACHE_LIMIT = 65_536


def pattern_problem(pattern: object) -> str | None:
    """Why ``pattern`` cannot be one line of a `daecore.toml` pattern list, or None.

    Every list reads as the lines of a .gitignore file, so each entry must be
    one trimmed line holding a rule: not blank, not a comment, not a bare `!`.
    """
    if not isinstance(pattern, str):
        return f'entries must be strings (got {pattern!r})'
    if not pattern.strip():
        return 'must not contain empty patterns'
    if pattern != pattern.strip() or '\n' in pattern or '\r' in pattern:
        return 'entries must be one trimmed pattern each'
    if pattern.startswith('#') or pattern == '!':
        return (
            'contains a non-rule; use TOML comments outside the array '
            f'(got {pattern!r})'
        )
    return None


def _upper(byte: int) -> bool:
    return 0x41 <= byte <= 0x5A


def _lower(byte: int) -> bool:
    return 0x61 <= byte <= 0x7A


def _digit(byte: int) -> bool:
    return 0x30 <= byte <= 0x39


# `[:name:]` classes over ASCII, as git defines them. The flag is true for a
# case-insensitive list, where `[:upper:]` also takes lowercase letters.
_NAMED_SETS: dict[bytes, Callable[[int, bool], bool]] = {
    b'alnum': lambda c, fold: _upper(c) or _lower(c) or _digit(c),
    b'alpha': lambda c, fold: _upper(c) or _lower(c),
    b'blank': lambda c, fold: c in (0x09, 0x20),
    b'cntrl': lambda c, fold: c < 0x20 or c == 0x7F,
    b'digit': lambda c, fold: _digit(c),
    b'graph': lambda c, fold: 0x21 <= c <= 0x7E,
    b'lower': lambda c, fold: _lower(c),
    b'print': lambda c, fold: 0x20 <= c <= 0x7E,
    b'punct': lambda c, fold: 0x21 <= c <= 0x7E and not (_upper(c) or _lower(c) or _digit(c)),
    b'space': lambda c, fold: c in (0x09, 0x0A, 0x0D, 0x20),
    b'upper': lambda c, fold: _upper(c) or (fold and _lower(c)),
    b'xdigit': lambda c, fold: _digit(c) or 0x41 <= c <= 0x46 or 0x61 <= c <= 0x66,
}


def _encode(text: str) -> bytes:
    """The UTF-8 bytes git compares; a lone surrogate never raises."""
    try:
        return text.encode('utf-8', 'surrogateescape')
    except UnicodeEncodeError:
        return text.encode('utf-8', 'surrogatepass')


def _drop_trailing_spaces(line: bytes) -> bytes:
    """Remove unescaped trailing spaces; a backslash protects the next byte."""
    space_run = None
    index = 0
    while index < len(line):
        byte = line[index]
        if byte == _SPACE:
            if space_run is None:
                space_run = index
        else:
            space_run = None
            if byte == _BACKSLASH:
                index += 1
                if index == len(line):
                    return line
        index += 1
    return line if space_run is None else line[:space_run]


def _literal(byte: int, fold: bool) -> bytes:
    if fold and (_upper(byte) or _lower(byte)):
        return b'[%c%c]' % (byte | 0x20, byte & 0xDF)
    return re.escape(bytes((byte,)))


def _set_bytes(
    pattern: bytes, start: int, fold: bool,
) -> tuple[frozenset[int], int] | None:
    """The bytes one ``[...]`` set accepts and the index after its ``]``.

    None means git treats the set as malformed, so the whole pattern never
    matches: an unterminated set, a dangling escape or an unknown class name.
    """
    end = len(pattern)
    index = start + 1
    negated = index < end and pattern[index] in b'!^'
    if negated:
        index += 1
    singles: set[int] = set()
    ranges: list[tuple[int, int]] = []
    named: list[Callable[[int, bool], bool]] = []
    previous = 0
    first = True
    while True:
        if index >= end:
            return None
        byte = pattern[index]
        if byte == _CLOSE_SET and not first:
            break
        first = False
        if byte == _BACKSLASH:
            index += 1
            if index >= end:
                return None
            previous = pattern[index]
            singles.add(previous)
        elif (
            byte == _DASH and previous
            and index + 1 < end and pattern[index + 1] != _CLOSE_SET
        ):
            index += 1
            high = pattern[index]
            if high == _BACKSLASH:
                index += 1
                if index >= end:
                    return None
                high = pattern[index]
            ranges.append((previous, high))
            previous = 0
        elif byte == _OPEN_SET and pattern[index + 1:index + 2] == b':':
            close = pattern.find(b']', index + 2)
            if close < 0:
                return None
            if close < index + 3 or pattern[close - 1] != _COLON:
                # Not a `[:name:]` class: the `[` is an ordinary member.
                previous = _OPEN_SET
                singles.add(previous)
                index += 1
                continue
            test = _NAMED_SETS.get(pattern[index + 2:close - 1])
            if test is None:
                return None
            named.append(test)
            previous = 0
            index = close
        else:
            previous = byte
            singles.add(byte)
        index += 1

    def accepts(byte: int) -> bool:
        # A case-insensitive list lowers the text byte, never the members.
        if fold and _upper(byte):
            byte += 0x20
        matched = (
            byte in singles
            or any(
                low <= byte <= high
                or (fold and _lower(byte) and low <= byte - 0x20 <= high)
                for low, high in ranges
            )
            or any(test(byte, fold) for test in named)
        )
        return matched != negated and byte != _SLASH

    return frozenset(filter(accepts, range(256))), index + 1


def _byte_set_regex(accepted: frozenset[int]) -> bytes:
    """A regex set for exactly ``accepted``; an empty set never matches."""
    if not accepted:
        return b'(?!)'
    runs: list[tuple[int, int]] = []
    for byte in sorted(accepted):
        if runs and runs[-1][1] == byte - 1:
            runs[-1] = (runs[-1][0], byte)
        else:
            runs.append((byte, byte))
    return b'[' + b''.join(
        b'\\x%02x' % low if low == high else b'\\x%02x-\\x%02x' % (low, high)
        for low, high in runs
    ) + b']'


def _regex(
    pattern: bytes, *, whole_path: bool, fold: bool,
) -> re.Pattern[bytes] | None:
    """Compile one wildcard pattern as git matches it; None if it never matches.

    A ``**`` run spans folders only in a pattern matched against the whole
    path, when it starts the pattern or follows a ``/``, and ends the pattern
    or comes before a ``/``. Any other run of stars matches within one name.
    """
    end = len(pattern)
    pieces: list[bytes] = []
    index = 0
    while index < end:
        byte = pattern[index]
        if byte == _BACKSLASH:
            if index + 1 == end:
                return None
            pieces.append(_literal(pattern[index + 1], fold))
            index += 2
        elif byte == _QUESTION:
            pieces.append(b'[^/]')
            index += 1
        elif byte == _STAR:
            run_end = index
            while run_end < end and pattern[run_end] == _STAR:
                run_end += 1
            spans_folders = (
                whole_path
                and run_end - index > 1
                and (index == 0 or pattern[index - 1] == _SLASH)
            )
            if spans_folders and run_end == end:
                pieces.append(b'.*')
            elif spans_folders and pattern[run_end] == _SLASH:
                pieces.append(b'(?:.*/)?')
                run_end += 1
            elif spans_folders and pattern[run_end:run_end + 2] == b'\\/':
                pieces.append(b'.*')
            else:
                pieces.append(b'[^/]*')
            index = run_end
        elif byte == _OPEN_SET:
            parsed = _set_bytes(pattern, index, fold)
            if parsed is None:
                return None
            accepted, index = parsed
            pieces.append(_byte_set_regex(accepted))
        else:
            pieces.append(_literal(byte, fold))
            index += 1
    return re.compile(b''.join(pieces), re.DOTALL)


class _Decision(NamedTuple):
    index: int
    excludes: bool


@dataclass(frozen=True)
class _Rule:
    """A wildcard line, tried only when no later line already matched."""

    index: int
    excludes: bool
    folders_only: bool
    whole_path: bool
    suffix: bytes | None = None
    regex: re.Pattern[bytes] | None = None

    def matches(self, path: bytes, name: bytes, name_key: bytes) -> bool:
        if self.suffix is not None:
            return name_key.endswith(self.suffix)
        return self.regex.fullmatch(path if self.whole_path else name) is not None


@dataclass(frozen=True, eq=False)
class _CompiledLines:
    """Lines indexed so literal names and paths cost one lookup each."""

    prefix: bytes
    names: dict[bytes, _Decision]
    folder_names: dict[bytes, _Decision]
    paths: dict[bytes, _Decision]
    folder_paths: dict[bytes, _Decision]
    wildcards: tuple[_Rule, ...]
    # The path segments each line without `!` can match below the base, or
    # None for a line that can match at any depth.
    reaches: tuple[tuple[bytes, ...] | None, ...]
    # Parsed matching rules, without comments, line numbers or insignificant
    # whitespace. Their order still controls exclusion and negation.
    matching_rules: tuple[tuple[bytes, bool, bool, bool], ...]


def _reach(line: bytes, whole_path: bool, fold: bool) -> tuple[bytes, ...] | None:
    """The segments a line matches, or None when it can match at any depth.

    Only ``**`` crosses folders, so a line anchored by a ``/`` and free of it
    matches exactly as many segments as it has. A set or an escape may hide a
    ``/``, so a line holding one counts as reaching any depth.
    """
    if not whole_path or b'**' in line or b'[' in line or b'\\' in line:
        return None
    return tuple((line.lower() if fold else line).split(b'/'))


def _compile(text: str, base: str, fold: bool) -> _CompiledLines:
    names: dict[bytes, _Decision] = {}
    folder_names: dict[bytes, _Decision] = {}
    paths: dict[bytes, _Decision] = {}
    folder_paths: dict[bytes, _Decision] = {}
    wildcards: list[_Rule] = []
    reaches: list[tuple[bytes, ...] | None] = []
    matching_rules: list[tuple[bytes, bool, bool, bool]] = []
    data = _encode(text)
    if data.startswith(_UTF8_BOM):
        data = data[len(_UTF8_BOM):]
    for index, line in enumerate(data.split(b'\n')):
        if line.endswith(b'\r'):
            line = line[:-1]
        if not line or line.startswith(b'#'):
            continue
        line = _drop_trailing_spaces(line)
        excludes = not line.startswith(b'!')
        if not excludes:
            line = line[1:]
        folders_only = line.endswith(b'/')
        if folders_only:
            line = line[:-1]
        whole_path = b'/' in line
        if whole_path and line.startswith(b'/'):
            line = line[1:]
        if not line:
            continue
        if excludes:
            reaches.append(_reach(line, whole_path, fold))
        if not _WILDCARDS.intersection(line):
            if whole_path:
                table = folder_paths if folders_only else paths
            else:
                table = folder_names if folders_only else names
            table[line.lower() if fold else line] = _Decision(index, excludes)
        elif not whole_path and line[0] == _STAR and not _WILDCARDS.intersection(line[1:]):
            suffix = line[1:]
            wildcards.append(_Rule(
                index, excludes, folders_only, whole_path=False,
                suffix=suffix.lower() if fold else suffix,
            ))
        else:
            regex = _regex(line, whole_path=whole_path, fold=fold)
            if regex is not None:
                wildcards.append(_Rule(
                    index, excludes, folders_only, whole_path, regex=regex,
                ))
            else:
                continue
        matching_rules.append((line, excludes, folders_only, whole_path))
    prefix = _encode(base.strip('/'))
    if prefix:
        prefix = (prefix.lower() if fold else prefix) + b'/'
    return _CompiledLines(
        prefix, names, folder_names, paths, folder_paths, tuple(wildcards),
        tuple(reaches), tuple(matching_rules),
    )


@dataclass(frozen=True)
class PatternList:
    """The lines of one `.gitignore` file or one `daecore.toml` pattern list.

    ``base`` is the folder the lines are relative to, as a path from the top of
    the tree being matched; they apply only to paths inside it.
    ``ignore_case`` folds ASCII letters, as git does under ``core.ignoreCase``.
    """

    text: str
    base: str = ''
    ignore_case: bool = False
    source: str = field(default='', compare=False)
    _lines: _CompiledLines = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, '_lines', _compile(self.text, self.base, self.ignore_case),
        )

    @property
    def matching_rules(self) -> tuple:
        """Serializable parsed rules, preserving scope, case and precedence."""
        return tuple((self._lines.prefix.hex(), self.ignore_case, line.hex(), excludes, folders, whole)
                     for line, excludes, folders, whole in self._lines.matching_rules)

    @property
    def matching_digest(self) -> str | None:
        """Identity of parsed matching rules; an empty list has no effect.

        This is conservative for different rule spellings with the same
        effect. It ignores only syntax the matcher itself discards.
        """
        if not self._lines.matching_rules:
            return None
        material = (self._lines.prefix, self.ignore_case, self._lines.matching_rules)
        return hashlib.sha256(repr(material).encode('ascii')).hexdigest()

    def _last_match(self, path: bytes, folded: bytes, *, is_dir: bool) -> _Decision | None:
        """The winning line index and its decision."""
        lines = self._lines
        key = folded if self.ignore_case else path
        if lines.prefix:
            if not key.startswith(lines.prefix):
                return None
            path = path[len(lines.prefix):]
            key = key[len(lines.prefix):]
        name = path[path.rfind(b'/') + 1:]
        name_key = key[key.rfind(b'/') + 1:]
        hits = [lines.names.get(name_key), lines.paths.get(key)]
        if is_dir:
            hits.append(lines.folder_names.get(name_key))
            hits.append(lines.folder_paths.get(key))
        best = None
        for hit in hits:
            if hit is not None and (best is None or hit.index > best.index):
                best = hit
        for rule in reversed(lines.wildcards):
            if best is not None and rule.index < best.index:
                break
            if (is_dir or not rule.folders_only) and rule.matches(path, name, name_key):
                return _Decision(rule.index, rule.excludes)
        return best

    def may_match_inside(self, folder: str) -> bool:
        """Whether a line without `!` could match a path inside ``folder``.

        ``folder`` is a path from the top of the tree, as ``base`` is. A yes
        can be wrong but a no never is, so a walk may skip each folder ruled
        out once it has checked whether a line matches the folder itself.
        """
        lines = self._lines
        key = _encode(_normalized(folder))
        if self.ignore_case:
            key = key.lower()
        if lines.prefix:
            inside = key + b'/' if key else b''
            if not inside.startswith(lines.prefix):
                # Above the base every line may match inside it; beside it none.
                return bool(lines.reaches) and lines.prefix.startswith(inside)
            key = inside[len(lines.prefix):-1]
        depth = key.split(b'/') if key else []
        return any(
            reach is None or (
                len(reach) > len(depth)
                and all(
                    segment == name or _WILDCARDS.intersection(segment)
                    for segment, name in zip(reach, depth, strict=False)
                )
            )
            for reach in lines.reaches
        )


class _FolderChecks:
    """Folder-aware checks shared by the rule sets: git never looks inside an
    excluded folder, so a path is ignored when it or any folder above it is."""

    _excluded_folders: dict[str, bool]

    def excludes(self, rel_path: str, *, is_dir: bool) -> bool:
        raise NotImplementedError

    def _folder_excluded(self, folder: str) -> bool:
        excluded = self._excluded_folders.get(folder)
        if excluded is None:
            if len(self._excluded_folders) >= _FOLDER_CACHE_LIMIT:
                self._excluded_folders.clear()
            excluded = self._excluded_folders[folder] = self.excludes(folder, is_dir=True)
        return excluded

    def excluded_ancestor(self, rel_path: str) -> str | None:
        """The highest folder above ``rel_path`` that is excluded, if any."""
        parts = [part for part in rel_path.split('/') if part]
        for depth in range(1, len(parts)):
            folder = '/'.join(parts[:depth])
            if self._folder_excluded(folder):
                return folder
        return None

    def is_ignored(self, rel_path: str, *, is_dir: bool = False) -> bool:
        """Whether git would ignore ``rel_path``: it or a folder above it is excluded."""
        return (
            self.excluded_ancestor(rel_path) is not None
            or self.excludes(rel_path, is_dir=is_dir)
        )


@dataclass(frozen=True)
class IgnoreRules(_FolderChecks):
    """Pattern lists in precedence order: a later list overrides an earlier one."""

    lists: tuple[PatternList, ...] = ()
    _excluded_folders: dict[str, bool] = field(
        default_factory=dict, init=False, repr=False, compare=False,
    )

    def coverage_rules(self, *, strip: str = '', add: str = '') -> tuple:
        """Parsed precedence with the workspace-to-rule path transformation."""
        return tuple((strip, add, *rule) for patterns in self.lists for rule in patterns.matching_rules)

    def decide(self, rel_path: str, *, is_dir: bool) -> bool | None:
        """Whether the last line matching ``rel_path`` excludes it; None if none matches."""
        hit = self.match(rel_path, is_dir=is_dir)
        return hit[1].excludes if hit else None

    def match(self, rel_path: str, *, is_dir: bool) -> tuple[PatternList, _Decision] | None:
        """The list and line that decide the path after precedence and negation."""
        path = _encode(_normalized(rel_path))
        if not path:
            return None
        folded = path.lower()
        for patterns in reversed(self.lists):
            decision = patterns._last_match(path, folded, is_dir=is_dir)
            if decision is not None:
                return patterns, decision
        return None

    def excludes(self, rel_path: str, *, is_dir: bool) -> bool:
        """Whether the last line matching ``rel_path`` itself excludes it.

        Folders above the path are not consulted; a walk that never enters an
        excluded folder needs nothing more.
        """
        return bool(self.decide(rel_path, is_dir=is_dir))


def _normalized(rel_path: str) -> str:
    return '/'.join(part for part in rel_path.split('/') if part)


@lru_cache(maxsize=4096)
def _coverage_pattern(rule: tuple) -> PatternList | None:
    prefix, fold, line, excludes, folders, whole = rule
    text = ('' if excludes else '!') + ('/' if whole else '')
    text += bytes.fromhex(line).decode('utf-8', 'surrogateescape') + ('/' if folders else '')
    patterns = PatternList(text, base=bytes.fromhex(prefix).decode('utf-8', 'surrogateescape').rstrip('/'),
                           ignore_case=fold)
    # Parsed bytes may still contain a literal BOM or CR. Whole-file parsing
    # must not strip those a second time and manufacture an old exclusion.
    return patterns if patterns.matching_rules == (rule,) else None


def coverage_excludes(scopes: tuple, rel_path: str, *, is_dir: bool) -> bool | None:
    """Evaluate saved rule stacks, including ancestor pruning, without I/O.

    A case-only scope mismatch is ambiguous: the old tree may have had a
    distinct folder or a negation that no longer appears at this spelling.
    None preserves that uncertainty instead of assuming the scope vanished.
    """
    parts = _normalized(rel_path).split('/')
    for length in range(1, len(parts) + 1):
        path = '/'.join(parts[:length])
        parent = path.rpartition('/')[0]
        if any(base and base != parent[:len(base)]
               and (parent.casefold() == base.casefold() or parent.casefold().startswith(base.casefold() + '/'))
               for base, _ in scopes):
            return None
        matches = [(base, rules) for base, rules in scopes
                   if not base or parent == base or parent.startswith(base + '/')]
        if not matches:
            return None
        _, rules = max(matches, key=lambda item: len(item[0]))
        for strip, add, *rule in reversed(rules):
            if strip and not path.startswith(strip):
                continue
            actual = _encode(add + path[len(strip):])
            patterns = _coverage_pattern(tuple(rule))
            if patterns is None:
                return None
            decision = patterns._last_match(
                actual, actual.lower(), is_dir=length < len(parts) or is_dir,
            )
            if decision is not None:
                if decision.excludes:
                    return True
                break
    return False


# --- repositories -------------------------------------------------------------

_PLATFORM_IGNORES_CASE = sys.platform in ('win32', 'darwin')
_MAX_IGNORE_FILE_BYTES = 100 * 1024 * 1024
_CONFIG_KEYS = ('core.excludesfile', 'core.ignorecase')


@dataclass(frozen=True)
class _Repository:
    """Where one repository keeps its ignore files and settings."""

    top: Path
    common_dir: Path
    ignore_case: bool
    excludes_file: Path | None


def _git_dir(folder: Path) -> Path | None:
    """The git directory a `.git` entry in ``folder`` names, or None.

    A `.git` folder needs a HEAD file; a `.git` file, as in a linked worktree
    or a submodule, names its git directory on a `gitdir:` line.
    """
    entry = folder / '.git'
    try:
        mode = os.stat(entry).st_mode
    except OSError:
        return None
    if stat.S_ISDIR(mode):
        return entry if os.path.isfile(entry / 'HEAD') else None
    if not stat.S_ISREG(mode):
        return None
    try:
        with open(entry, 'rb') as handle:
            line = handle.readline(4096).strip()
    except OSError:
        return None
    if not line.startswith(b'gitdir:'):
        return None
    try:
        target = Path(os.fsdecode(line[len(b'gitdir:'):].strip()))
    except UnicodeDecodeError:  # Windows decodes strictly; these bytes name no directory.
        return None
    if not target.is_absolute():
        target = folder / target
    return target if os.path.isfile(target / 'HEAD') else None


def _common_dir(git_dir: Path) -> Path:
    """Where a repository keeps its shared files: `commondir` in a linked worktree."""
    try:
        common = (git_dir / 'commondir').read_text(encoding='utf-8').strip()
    except OSError:
        return git_dir
    return Path(common) if Path(common).is_absolute() else git_dir / common


def is_linked_worktree(folder: Path) -> bool:
    """Whether ``folder`` is the top of a linked worktree.

    Git keeps a `commondir` file only in a linked worktree's own git directory,
    so a main checkout and a submodule answer False.
    """
    git_dir = _git_dir(folder)
    return git_dir is not None and os.path.isfile(git_dir / 'commondir')


def linked_worktree_common_dir(path: Path) -> Path | None:
    """The shared git directory of the linked worktree holding ``path``, or None.

    The nearest repository at or above ``path`` answers, as git finds it, so a
    submodule inside a linked worktree is not one. This reads files only, and
    an undecodable `commondir` answers None: callers use it to describe a
    folder, and a description is never worth failing over.
    """
    folder = Path(path)
    while (git_dir := _git_dir(folder)) is None:
        if folder.parent == folder:
            return None
        folder = folder.parent
    if not os.path.isfile(git_dir / 'commondir'):
        return None
    try:
        return Path(os.path.normpath(_common_dir(git_dir)))
    except ValueError:
        return None


def _git_home() -> Path:
    home = os.environ.get('HOME')
    return Path(home) if home else Path.home()


def _config_value(raw: str) -> str:
    """A git config value without its quotes, escapes or trailing comment."""
    out: list[str] = []
    quoted = False
    raw = raw.strip()
    index = 0
    while index < len(raw):
        char = raw[index]
        if char == '"':
            quoted = not quoted
        elif char == '\\' and index + 1 < len(raw):
            index += 1
            out.append({'n': '\n', 't': '\t', 'b': '\b'}.get(raw[index], raw[index]))
        elif char in '#;' and not quoted:
            break
        else:
            out.append(char)
        index += 1
    return ''.join(out).strip()


def _config_path(value: str, relative_to: Path, home: Path) -> Path:
    if value == '~' or value.startswith('~/'):
        return home / value[2:]
    path = Path(os.path.expanduser(value))
    return path if path.is_absolute() else relative_to / path


def _read_git_config(
    path: Path, values: dict[str, str | None], home: Path, depth: int = 0,
) -> None:
    """Collect the ignore settings from one git config file and its plain includes.

    A key without ``=`` is stored as None, git's spelling of true. Conditional
    includes are not followed.
    """
    try:
        text = path.read_bytes().decode('utf-8', 'surrogateescape')
    except OSError:
        return
    section = ''
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith('['):
            end = line.find(']')
            header = line[1:end].strip() if end > 0 else ''
            name, _space, subsection = header.partition(' ')
            section = '' if subsection else name.lower()
            line = line[end + 1:].strip() if end > 0 else ''
        if not section or not line or line[0] in '#;':
            continue
        key, equals, value = line.partition('=')
        name = f'{section}.{key.strip().lower()}'
        setting = _config_value(value) if equals else None
        if name == 'include.path' and setting and depth < 10:
            _read_git_config(_config_path(setting, path.parent, home), values, home, depth + 1)
        elif name in _CONFIG_KEYS:
            values[name] = setting


def _repository(top: Path, git_dir: Path) -> _Repository:
    """Read where a repository's ignore files live and how it compares case.

    Settings come from the global git config (``$XDG_CONFIG_HOME/git/config``
    and ``~/.gitconfig``) and the repository's own config, later files
    winning, as git reads them; the system-wide config is not read.
    """
    common_dir = _common_dir(git_dir)
    home = _git_home()
    xdg = os.environ.get('XDG_CONFIG_HOME')
    git_config_dir = (Path(xdg) if xdg else home / '.config') / 'git'
    values: dict[str, str | None] = {}
    for path in (git_config_dir / 'config', home / '.gitconfig', common_dir / 'config'):
        _read_git_config(path, values, home)
    flag = values.get('core.ignorecase', 'false')
    ignore_case = flag is None or flag.lower() in ('true', 'yes', 'on', '1')
    if 'core.excludesfile' not in values:
        excludes_file: Path | None = git_config_dir / 'ignore'
    else:
        setting = values['core.excludesfile']
        excludes_file = _config_path(setting, top, home) if setting else None
    return _Repository(top, common_dir, ignore_case, excludes_file)


def _read_ignore_file(path: Path, *, in_tree: bool) -> tuple[bool, bytes | None]:
    """Whether an ignore file exists, and its bytes when git would read them.

    Git skips a `.gitignore` inside the working tree that is a symbolic link,
    and any ignore file over 100 MB; an unreadable file is read as empty.
    """
    try:
        info = os.lstat(path) if in_tree else os.stat(path)
    except OSError:
        return False, None
    if not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_IGNORE_FILE_BYTES:
        return True, None
    try:
        return True, path.read_bytes()
    except OSError:
        return True, None


def ignore_file_digest(path: Path, *, in_tree: bool) -> str | None:
    """The SHA-256 of an ignore file as discovery reads it; None when it reads nothing.

    ``in_tree`` marks a `.gitignore` inside a working tree, which git skips
    when it is a symbolic link.
    """
    _exists, data = _read_ignore_file(path, in_tree=in_tree)
    return None if data is None else hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class _FolderRules:
    """The rules for the entries of one folder.

    ``rules`` hold the repository's lists in repository coordinates; a
    workspace path becomes one by removing ``strip`` and adding ``add``.
    """

    repository: _Repository | None
    strip: str
    add: str
    rules: IgnoreRules
    ignore_case: bool

    def repository_path(self, path: str) -> str:
        return self.add + path[len(self.strip):]


class WorkspaceIgnore(_FolderChecks):
    """One workspace's ignore decisions: repository rules, then `daecore.toml`.

    The repository that holds the workspace contributes the global excludes
    file, `.git/info/exclude` and the `.gitignore` files of the folders a path
    passes through, with git's precedence and its ``core.ignoreCase``. The
    workspace's `daecore.toml` patterns apply on top and win. A workspace
    outside any repository, or in a folder its repository ignores, uses the
    patterns alone with the platform's case rule; a repository nested inside
    the workspace applies its own rules below its folder. A linked worktree
    inside the workspace is always excluded: it is a separate source boundary,
    so no pattern brings it back. Ignore files are read when first needed, so a
    long-lived instance keeps what it read, and `ignore_files` lists every file
    read with its digest.
    """

    def __init__(self, root: Path, patterns: Sequence[str] = ()) -> None:
        self._root = Path(os.path.abspath(root))
        self._text = '\n'.join(patterns)
        self._has_inclusions = any(line.removeprefix('\ufeff').startswith('!') for line in patterns)
        self._patterns: dict[bool, IgnoreRules] = {}
        self._excluded_folders: dict[str, bool] = {}
        self._read: dict[str, tuple[bool, str | None]] = {}
        self._coverage: dict[str, tuple[bool, str | None]] = {}
        self._repositories: dict[str, _Repository] = {}
        self._folders: dict[str, _FolderRules] = {'': self._root_rules()}
        self._scopes: dict[str, _FolderRules] = {'': self._folders['']}

    def coverage_rules(self) -> tuple:
        """Effective rule stacks at each traversed scope boundary.

        Unlike file digests, these retain enough meaning to prove that an
        edit expanded visibility. Absolute Git storage paths are irrelevant
        to matching; repository/workspace coordinate transforms are not.
        """
        result = []
        for base, scope in sorted(self._scopes.items()):
            rules = scope.rules.coverage_rules(strip=scope.strip, add=scope.add)
            rules += self._toml_rules(scope.ignore_case).coverage_rules()
            result.append((base, rules))
        return tuple(result)

    def coverage_inputs(self) -> tuple:
        """The effective comparison rules and ignore inputs this walk used.

        Repository settings include nested repositories and plain Git config
        includes. Capturing the resulting case/exclude decisions avoids
        treating a configuration-driven narrowing as a file deletion.
        """
        root = self._folders['']
        repositories = tuple((str(item.top), str(item.common_dir), item.ignore_case,
                              None if item.excludes_file is None else str(item.excludes_file))
                             for _key, item in sorted(self._repositories.items()))
        rules = tuple((path, in_tree, digest) for path, (in_tree, digest) in sorted(self._coverage.items())
                      if digest is not None)
        return (root.ignore_case, None if root.repository is None else str(root.repository.top),
                repositories, rules)

    def coverage_unchanged(self) -> bool:
        """Recheck observed ignore bytes and effective Git comparison settings."""
        for path, in_tree, digest in self.ignore_files():
            if ignore_file_digest(Path(path), in_tree=in_tree) != digest:
                return False
        current_root = WorkspaceIgnore(self._root)._folders['']
        original_root = self._folders['']
        if (current_root.repository != original_root.repository
                or current_root.ignore_case != original_root.ignore_case):
            return False
        for repository in self._repositories.values():
            git_dir = _git_dir(repository.top)
            if git_dir is None or _repository(repository.top, git_dir) != repository:
                return False
        return True

    def ignore_files(self) -> tuple[tuple[str, bool, str | None], ...]:
        """Each ignore file this instance consulted: path, in-tree flag and digest.

        A repository's excludes files and the `.gitignore` files from its top
        down to the workspace root are listed even when absent (digest None),
        so creating one later is noticed; a deeper folder's `.gitignore` is
        listed only when it exists.
        """
        return tuple((path, in_tree, digest) for path, (in_tree, digest) in sorted(self._read.items()))

    def excludes(self, rel_path: str, *, is_dir: bool) -> bool:
        """Whether ``rel_path`` is a linked worktree or the last line matching it excludes it.

        Folders above the path are not consulted; a walk that never enters an
        excluded folder needs nothing more.
        """
        path = _normalized(rel_path)
        if not path:
            return False
        rules = self._folder_rules(path.rpartition('/')[0])
        if is_dir and is_linked_worktree(self._root / path):
            return True
        match = self._match(rules, path, is_dir=is_dir)
        return bool(match and match[1].excludes)

    def files_in(self, folder: str):
        """The file-only decision for canonical names inside an already admitted folder."""
        rules = self._folder_rules(folder)
        patterns = self._toml_rules(rules.ignore_case).lists
        if rules.repository is not None:
            patterns += rules.rules.lists
        if not any(pattern.matching_rules for pattern in patterns):
            return lambda path: False

        def excludes(path):
            match = self._match(rules, path, is_dir=False)
            return bool(match and match[1].excludes)

        return excludes

    def _match(self, rules, path, *, is_dir):
        match = self._toml_rules(rules.ignore_case).match(path, is_dir=is_dir)
        if match is None and rules.repository is not None:
            match = rules.rules.match(rules.repository_path(path), is_dir=is_dir)
        return match

    def operator_includes(self, rel_path: str) -> bool:
        """Whether the operator's winning TOML line explicitly includes this eligible file."""
        if not self._has_inclusions:
            return False
        path = _normalized(rel_path)
        rules = self._folder_rules(path.rpartition('/')[0])
        return self._toml_rules(rules.ignore_case).decide(path, is_dir=False) is False

    def exclusion_rule(self, rel_path: str, *, is_dir: bool = False) -> dict | None:
        """Explain the same winning rule as a walk, including an excluded ancestor."""
        folder = self.excluded_ancestor(rel_path)
        path = folder or rel_path
        is_dir = folder is not None or is_dir
        if is_dir and is_linked_worktree(self._root / path):
            return {'source': 'linked worktree', 'pattern': None, 'path': path}
        match = self._match(self._folder_rules(path.rpartition('/')[0]), path, is_dir=is_dir)
        if match is None or not match[1].excludes:
            return None
        patterns, (index, _) = match
        line = patterns.text.removeprefix('\ufeff').split('\n')[index].removesuffix('\r')
        return {'source': patterns.source, 'pattern': line, 'path': path}

    def read_rules_for(self, rel_path: str) -> None:
        """Read the ignore files that decide ``rel_path`` itself, without deciding it.

        Admission decides each discovered file after the walk; reading its
        folder's rules during the walk lists them in `ignore_files` too.
        """
        path = _normalized(rel_path)
        if path:
            self._folder_rules(path.rpartition('/')[0])

    def _toml_rules(self, ignore_case: bool) -> IgnoreRules:
        rules = self._patterns.get(ignore_case)
        if rules is None:
            rules = self._patterns[ignore_case] = IgnoreRules(
                (PatternList(self._text, ignore_case=ignore_case, source='daecore.toml'),),
            )
        return rules

    def _ignore_text(self, path: Path, *, in_tree: bool, listed_when_absent: bool) -> str | None:
        exists, data = _read_ignore_file(path, in_tree=in_tree)
        text = None if data is None else data.decode('utf-8', 'surrogateescape')
        if exists or listed_when_absent:
            digest = None if data is None else hashlib.sha256(data).hexdigest()
            self._read[str(path)] = (in_tree, digest)
            self._coverage[str(path)] = (in_tree, None if text is None else PatternList(text).matching_digest)
        return text

    def _repository_lists(self, repository: _Repository) -> list[PatternList]:
        self._repositories[str(repository.top)] = repository
        lists = []
        for path in (repository.excludes_file, repository.common_dir / 'info' / 'exclude'):
            if path is None:
                continue
            text = self._ignore_text(path, in_tree=False, listed_when_absent=True)
            if text is not None:
                lists.append(PatternList(text, ignore_case=repository.ignore_case, source=str(path)))
        return lists

    def _root_rules(self) -> _FolderRules:
        outside = _FolderRules(None, '', '', IgnoreRules(), _PLATFORM_IGNORES_CASE)
        top = self._root
        git_dir = _git_dir(top)
        while git_dir is None:
            if top.parent == top:
                return outside
            top = top.parent
            git_dir = _git_dir(top)
        repository = _repository(top, git_dir)
        relative = self._root.relative_to(top).as_posix()
        offset = '' if relative == '.' else relative
        lists = self._repository_lists(repository)
        parts = offset.split('/') if offset else []
        for depth in range(len(parts)):
            base = '/'.join(parts[:depth])
            text = self._ignore_text(top / base / '.gitignore', in_tree=True, listed_when_absent=True)
            if text is not None:
                lists.append(PatternList(text, base=base, ignore_case=repository.ignore_case, source=str(top / base / '.gitignore')))
        # A registered folder its repository ignores stays outside that repository.
        if offset and IgnoreRules(tuple(lists)).is_ignored(offset, is_dir=True):
            return outside
        text = self._ignore_text(self._root / '.gitignore', in_tree=True, listed_when_absent=True)
        if text is not None:
            lists.append(PatternList(text, base=offset, ignore_case=repository.ignore_case, source=str(self._root / '.gitignore')))
        return _FolderRules(
            repository, '', f'{offset}/' if offset else '', IgnoreRules(tuple(lists)),
            repository.ignore_case,
        )

    def _folder_rules(self, folder: str) -> _FolderRules:
        """The rules for entries directly inside ``folder``, building its parents first."""
        missing: list[str] = []
        current = folder
        while current not in self._folders:
            missing.append(current)
            current = current.rpartition('/')[0]
        rules = self._folders[current]
        for path in reversed(missing):
            child = self._child_rules(rules, path)
            if child != rules:
                self._scopes[path] = child
            rules = child
            if len(self._folders) >= _FOLDER_CACHE_LIMIT:
                root_rules = self._folders['']
                self._folders.clear()
                self._folders[''] = root_rules
            self._folders[path] = rules
        return rules

    def _child_rules(self, parent: _FolderRules, folder: str) -> _FolderRules:
        path = self._root / folder
        git_dir = _git_dir(path)
        if git_dir is not None:
            repository = _repository(path, git_dir)
            lists = self._repository_lists(repository)
            text = self._ignore_text(path / '.gitignore', in_tree=True, listed_when_absent=True)
            if text is not None:
                lists.append(PatternList(text, ignore_case=repository.ignore_case, source=str(path / '.gitignore')))
            return _FolderRules(
                repository, f'{folder}/', '', IgnoreRules(tuple(lists)), repository.ignore_case,
            )
        if parent.repository is None:
            return parent
        text = self._ignore_text(path / '.gitignore', in_tree=True, listed_when_absent=False)
        if text is None:
            return parent
        own = PatternList(
            text, base=parent.repository_path(folder), ignore_case=parent.ignore_case, source=str(path / '.gitignore'),
        )
        return replace(parent, rules=IgnoreRules(parent.rules.lists + (own,)))


@lru_cache(maxsize=256)
def workspace_ignore_case(root: Path) -> bool:
    """Whether the `daecore.toml` patterns of the workspace at ``root`` ignore case.

    Every pattern list of a workspace follows the case rule its ignore rules
    use: the repository's ``core.ignoreCase``, else the platform's default.
    The answer is read once per process, so a changed setting applies after a
    restart.
    """
    return WorkspaceIgnore(root)._folders[''].ignore_case
