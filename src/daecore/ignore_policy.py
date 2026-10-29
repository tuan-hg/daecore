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
"""
from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache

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
    path, when it starts the pattern, follows a ``/`` or is the pattern's first
    wildcard, and ends the pattern or comes before a ``/``. Any other run of
    stars matches within one name.
    """
    end = len(pattern)
    first_wildcard = next(
        (index for index, byte in enumerate(pattern) if byte in _WILDCARDS), end,
    )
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
                and (index == first_wildcard or pattern[index - 1] == _SLASH)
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


_Decision = tuple[int, bool]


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


def _compile(text: str, base: str, fold: bool) -> _CompiledLines:
    names: dict[bytes, _Decision] = {}
    folder_names: dict[bytes, _Decision] = {}
    paths: dict[bytes, _Decision] = {}
    folder_paths: dict[bytes, _Decision] = {}
    wildcards: list[_Rule] = []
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
        if not _WILDCARDS.intersection(line):
            if whole_path:
                table = folder_paths if folders_only else paths
            else:
                table = folder_names if folders_only else names
            table[line.lower() if fold else line] = (index, excludes)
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
    prefix = _encode(base.strip('/'))
    if prefix:
        prefix = (prefix.lower() if fold else prefix) + b'/'
    return _CompiledLines(
        prefix, names, folder_names, paths, folder_paths, tuple(wildcards),
    )


@dataclass(frozen=True)
class PatternList:
    """The lines of one `.gitignore` file or one `daecore.toml` pattern list.

    ``base`` is the folder the lines are relative to, as a path from the
    workspace root; they apply only to paths inside it. ``ignore_case`` folds
    ASCII letters, as git does under ``core.ignoreCase``.
    """

    text: str
    base: str = ''
    ignore_case: bool = False
    _lines: _CompiledLines = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, '_lines', _compile(self.text, self.base, self.ignore_case),
        )

    def _last_match(self, path: bytes, folded: bytes, *, is_dir: bool) -> bool | None:
        """Whether the last line matching ``path`` excludes it; None if none does."""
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
        best_index, best = -1, None
        for hit in hits:
            if hit is not None and hit[0] > best_index:
                best_index, best = hit
        for rule in reversed(lines.wildcards):
            if rule.index < best_index:
                break
            if (is_dir or not rule.folders_only) and rule.matches(path, name, name_key):
                return rule.excludes
        return best


@dataclass(frozen=True)
class IgnoreRules:
    """Pattern lists in precedence order: a later list overrides an earlier one."""

    lists: tuple[PatternList, ...] = ()
    _excluded_folders: dict[str, bool] = field(
        default_factory=dict, init=False, repr=False, compare=False,
    )

    def excludes(self, rel_path: str, *, is_dir: bool) -> bool:
        """Whether the last line matching ``rel_path`` itself excludes it.

        Folders above the path are not consulted; a walk that never enters an
        excluded folder needs nothing more.
        """
        path = _encode('/'.join(part for part in rel_path.split('/') if part))
        if not path:
            return False
        folded = path.lower()
        for patterns in reversed(self.lists):
            decision = patterns._last_match(path, folded, is_dir=is_dir)
            if decision is not None:
                return decision
        return False

    def excluded_ancestor(self, rel_path: str) -> str | None:
        """The highest folder above ``rel_path`` that is excluded, if any."""
        parts = [part for part in rel_path.split('/') if part]
        for depth in range(1, len(parts)):
            folder = '/'.join(parts[:depth])
            excluded = self._excluded_folders.get(folder)
            if excluded is None:
                if len(self._excluded_folders) >= _FOLDER_CACHE_LIMIT:
                    self._excluded_folders.clear()
                excluded = self._excluded_folders[folder] = self.excludes(
                    folder, is_dir=True,
                )
            if excluded:
                return folder
        return None

    def is_ignored(self, rel_path: str, *, is_dir: bool = False) -> bool:
        """Whether git would ignore ``rel_path``: it or a folder above it is excluded."""
        return (
            self.excluded_ancestor(rel_path) is not None
            or self.excludes(rel_path, is_dir=is_dir)
        )


def compile_pattern_layers(*layers: Sequence[str]) -> IgnoreRules:
    """Rules for ordered `daecore.toml` pattern layers; a later layer wins."""
    return compiled_patterns_cached(
        tuple(pattern for layer in layers for pattern in layer),
    )


@lru_cache(maxsize=64)
def compiled_patterns_cached(patterns: tuple[str, ...]) -> IgnoreRules:
    """Memoized rules for one composed `daecore.toml` pattern tuple.

    Hot paths (the watcher routes every filesystem event through the served
    config's ignore policy) re-evaluate the same small tuple constantly; the
    tuple itself is the cache key, so a new served config with different
    patterns compiles fresh.
    """
    return IgnoreRules((PatternList('\n'.join(patterns)),))
