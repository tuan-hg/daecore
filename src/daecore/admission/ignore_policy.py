"""Compile and evaluate authority-carried ignore-pattern layers."""
from __future__ import annotations

import fnmatch
import functools
from collections.abc import Sequence

_GLOB_METACHARS = frozenset('*?[')
_RuleKey = tuple[bool, tuple[str, ...]]
_RuleDecision = tuple[int, bool]
_RuleTable = dict[_RuleKey, _RuleDecision]


def _compile_ignore(text: str) -> list[tuple[bool, str]]:
    """Compile gitignore-subset lines into ordered match rules.

    Supported gitignore subset:
      - `# comment` and blank lines -> skipped
      - `dir/`                      -> the directory and its complete tree
      - `*.ext` / `name`            -> matches that basename at any depth
      - `/anchored`                 -> matches only at the repo root
      - `!pattern`                  -> negation (re-allow), same translation
    Patterns are matched against POSIX repo-relative paths, last-match-wins.
    """
    rules: list[tuple[bool, str]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        negated = line.startswith('!')
        if negated:
            line = line[1:].strip()
        if not line:
            continue
        anchored = line.startswith('/')
        if anchored:
            line = line[1:]
        is_dir = line.endswith('/')
        if is_dir:
            line = line[:-1]
        base = line
        globs = [base] if anchored else [base, f'**/{base}']
        for g in globs:
            if is_dir:
                # Keep a trailing marker so file-vs-directory evaluation does
                # not make `cache/` hide a regular file named `cache`.
                rules.append((negated, f'{g}/'))
                rules.append((negated, f'{g}/**'))
            else:
                rules.append((negated, g))
                # A basename/glob may match a directory; Git-style exclusion
                # then carries through its descendants even when a later
                # negation forces the walker to enter that directory.
                rules.append((negated, f'{g}/**'))
    return rules


@functools.lru_cache(maxsize=4096)
def _glob_matches(rel_path: str, glob: str) -> bool:
    """Segment-aware glob match: ``*`` never crosses `/`; ``**`` may."""
    path_parts = tuple(part for part in rel_path.split('/') if part)
    glob_parts = tuple(part for part in glob.split('/') if part)

    @functools.cache
    def match(pattern_index: int, path_index: int) -> bool:
        if pattern_index == len(glob_parts):
            return path_index == len(path_parts)
        pattern = glob_parts[pattern_index]
        if pattern == '**':
            if pattern_index + 1 == len(glob_parts):
                # A compiler-emitted trailing ``/**`` means descendants,
                # not the directory entry itself.  Requiring one remaining
                # component preserves directory-only rules such as
                # ``cache/`` for a regular file named ``cache`` while an
                # interior ``**`` (``docs/**/*.md``) still spans zero or
                # more directories.
                return path_index < len(path_parts)
            return (
                match(pattern_index + 1, path_index)
                or (
                    path_index < len(path_parts)
                    and match(pattern_index, path_index + 1)
                )
            )
        return bool(
            path_index < len(path_parts)
            and fnmatch.fnmatchcase(path_parts[path_index], pattern)
            and match(pattern_index + 1, path_index + 1)
        )

    return match(0, 0)


@functools.lru_cache(maxsize=64)
def _indexed_rules(
    rules: tuple[tuple[bool, str], ...],
) -> tuple[
    _RuleTable,
    _RuleTable,
    _RuleTable,
    _RuleTable,
    tuple[tuple[int, bool, str, bool], ...],
]:
    """Index literal rule shapes without changing their global order.

    The shipped noise floor is almost entirely literal directory names. Its
    compiler expands each name into exact, descendant-prefix, nested-suffix,
    and nested-descendant rules. Looking all of those up from path segments is
    equivalent to recursive glob matching but avoids hundreds of recursive
    calls for every newly discovered path. Rules containing real metacharacters
    stay on the canonical glob matcher.
    """
    exact: _RuleTable = {}
    prefix: _RuleTable = {}
    suffix: _RuleTable = {}
    contained: _RuleTable = {}
    complex_rules: list[tuple[int, bool, str, bool]] = []

    for index, (negated, glob) in enumerate(rules):
        directory_only = glob.endswith('/')
        effective_glob = glob[:-1] if directory_only else glob
        parts = tuple(part for part in effective_glob.split('/') if part)
        literal = bool(parts) and all(
            part == '**' or not _GLOB_METACHARS.intersection(part)
            for part in parts
        )
        decision = (index, not negated)
        if literal and '**' not in parts:
            exact[(directory_only, parts)] = decision
        elif (
            literal
            and len(parts) > 1
            and parts[-1] == '**'
            and parts.count('**') == 1
        ):
            prefix[(directory_only, parts[:-1])] = decision
        elif (
            literal
            and len(parts) > 1
            and parts[0] == '**'
            and parts.count('**') == 1
        ):
            suffix[(directory_only, parts[1:])] = decision
        elif (
            literal
            and len(parts) > 2
            and parts[0] == '**'
            and parts[-1] == '**'
            and parts.count('**') == 2
        ):
            contained[(directory_only, parts[1:-1])] = decision
        else:
            complex_rules.append(
                (index, not negated, effective_glob, directory_only)
            )
    return exact, prefix, suffix, contained, tuple(complex_rules)


def _is_ignored(
    rel_path: str,
    rules: list[tuple[bool, str]],
    *,
    is_dir: bool = False,
) -> bool:
    """Last-match-wins evaluation of compiled ignore rules against `rel_path`.

    Uses segment-aware `fnmatch.fnmatchcase`, NOT `fnmatch.fnmatch`: the latter
    normalizes case via `os.path.normcase`, which is a no-op on POSIX but
    case-INSENSITIVE on Windows -- the same pattern set would silently ignore
    a differently-cased match only on some operators' machines.
    `fnmatchcase` is case-sensitive everywhere, matching gitignore semantics.
    """
    path_parts = tuple(part for part in rel_path.split('/') if part)
    exact, prefix, suffix, contained, complex_rules = _indexed_rules(
        tuple(rules)
    )
    best_index = -1
    ignored = False

    def consider(decision: _RuleDecision | None) -> None:
        nonlocal best_index, ignored
        if decision is not None and decision[0] > best_index:
            best_index, ignored = decision

    directory_kinds = (False, True) if is_dir else (False,)
    for directory_only in directory_kinds:
        consider(exact.get((directory_only, path_parts)))
        for end in range(1, len(path_parts)):
            consider(prefix.get((directory_only, path_parts[:end])))
        for start in range(len(path_parts)):
            consider(suffix.get((directory_only, path_parts[start:])))
        for start in range(len(path_parts) - 1):
            for end in range(start + 1, len(path_parts)):
                consider(
                    contained.get((directory_only, path_parts[start:end]))
                )

    for index, matched_ignored, glob, directory_only in complex_rules:
        if directory_only and not is_dir:
            continue
        if _glob_matches(rel_path, glob):
            consider((index, matched_ignored))
    return ignored


def compile_pattern_layers(
    *layers: Sequence[str],
) -> list[tuple[bool, str]]:
    """Compile ordered pattern layers into one last-match-wins rule list.

    Each authority pattern list keeps the documented gitignore subset;
    layers concatenate in
    call order, so a later layer (the workspace stanza) has the final word
    over an earlier one (the installation ``[ignore]`` table), including
    ``!`` re-allows.
    """
    rules: list[tuple[bool, str]] = []
    for layer in layers:
        rules.extend(_compile_ignore('\n'.join(layer)))
    return rules


@functools.lru_cache(maxsize=64)
def compiled_patterns_cached(
    patterns: tuple[str, ...],
) -> tuple[tuple[bool, str], ...]:
    """Memoized compile for a config-carried pattern tuple.

    Hot paths (the watcher routes every filesystem event through the served
    config's ignore policy) re-evaluate the same small tuple constantly; the
    tuple itself is the cache key, so a new served config with different
    patterns compiles fresh.
    """
    return tuple(compile_pattern_layers(patterns))


def negation_descend_prefixes(
    rules: Sequence[tuple[bool, str]],
) -> tuple[tuple[str, bool], ...]:
    """Static descend-prefixes derived from the negated rules.

    Each entry is ``(prefix, open)``: the slash-joined path components that
    precede the first glob metacharacter of a negated rule, and whether the
    rule continues past that prefix with wildcards (``open`` — anything under
    the prefix could be re-allowed). An empty prefix means the negation can
    match anywhere; its presence disables directory pruning entirely.
    Used by the discovery walker so an ignored directory is pruned only when
    no negation could re-allow content beneath it.
    """
    prefixes: dict[str, bool] = {}
    for negated, glob in rules:
        if not negated:
            continue
        g = glob.rstrip('/')
        depth_expanded = g.startswith('**/')
        g = g[3:] if depth_expanded else g
        if depth_expanded and '/' not in g:
            # A depth-expanded basename pattern (`!keep.md` -> `*/keep.md`)
            # can re-allow content anywhere; pruning must stand down.
            prefixes[''] = True
            continue
        cut = len(g)
        for index, ch in enumerate(g):
            if ch in _GLOB_METACHARS:
                cut = index
                break
        static = g[:cut]
        is_open = cut < len(g)
        if is_open:
            # Drop the trailing partial (or empty) component the metachar
            # interrupted; without any complete component the negation can
            # land anywhere.
            prefix = static[: static.rfind('/')] if '/' in static else ''
        else:
            prefix = static.rstrip('/')
        prefixes[prefix] = prefixes.get(prefix, False) or is_open
    return tuple(sorted(prefixes.items()))


def dir_is_pruned(
    rel_dir: str,
    rules: Sequence[tuple[bool, str]],
    neg_prefixes: Sequence[tuple[str, bool]],
) -> bool:
    """Whether the walker may skip ``rel_dir``'s subtree entirely.

    True only when the directory is ignored under last-match-wins AND no
    negation prefix could place re-allowed content beneath it. File-level
    evaluation stays authoritative; this gate is an enumeration optimization
    that must never hide a re-allowed path.
    """
    if not _is_ignored(rel_dir, list(rules), is_dir=True):
        return False
    if not neg_prefixes:
        return True
    ds = rel_dir.split('/')
    for prefix, is_open in neg_prefixes:
        if prefix == '':
            return False
        parts = prefix.split('/')
        # The directory sits on the negation's ancestor chain — either from
        # the root or as a nested occurrence (unanchored patterns match at
        # any depth): its trailing components spell a prefix of the target.
        for k in range(1, min(len(ds), len(parts)) + 1):
            if ds[-k:] == parts[:k]:
                return False
        # Open prefixes re-allow an entire subtree: any directory containing
        # the full prefix run may hold re-allowed content.
        if is_open and len(ds) >= len(parts):
            for start in range(len(ds) - len(parts) + 1):
                if ds[start:start + len(parts)] == parts:
                    return False
    return True
