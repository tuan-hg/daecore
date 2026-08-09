"""Read and evaluate `.daecoreignore` without importing inference code.

This module owns the ordered, last-match-wins ignore semantics used by both
registry fingerprinting and corpus admission.
"""
from __future__ import annotations

import fnmatch
import hashlib
from pathlib import Path

from daecore.filesystem_walk import resolved_logical_path, usable_path

IGNORE_FILENAME = '.daecoreignore'


def _compile_ignore(text: str) -> list[tuple[bool, str]]:
    """Compile `.daecoreignore` text into ordered (negated, fnmatch_glob) rules.

    Supported gitignore subset:
      - `# comment` and blank lines -> skipped
      - `dir/`                      -> `dir/*` and `dir` (the dir and its tree)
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
        if anchored:
            base = line
        else:
            # Unanchored: match at any depth. fnmatch has no `**`, so admit both
            # a root-level hit (`line`) and a nested hit (`*/line`).
            base = line
        globs = [base] if anchored else [base, f'*/{base}']
        for g in globs:
            if is_dir:
                # The directory itself and everything under it.
                rules.append((negated, g))
                rules.append((negated, f'{g}/*'))
            else:
                rules.append((negated, g))
    return rules


def _is_ignored(rel_path: str, rules: list[tuple[bool, str]]) -> bool:
    """Last-match-wins evaluation of compiled ignore rules against `rel_path`.

    Uses `fnmatch.fnmatchcase`, NOT `fnmatch.fnmatch`: the latter
    normalizes case via `os.path.normcase`, which is a no-op on POSIX but
    case-INSENSITIVE on Windows -- the same pattern set would silently ignore
    a differently-cased match only on some operators' machines.
    `fnmatchcase` is case-sensitive everywhere, matching gitignore semantics.
    """
    ignored = False
    for negated, glob in rules:
        if fnmatch.fnmatchcase(rel_path, glob):
            ignored = not negated
    return ignored


class InvalidIgnoreFileError(ValueError):
    """The workspace ignore policy exists but is not valid UTF-8."""


class UnreadableIgnoreFileError(OSError):
    """The workspace ignore policy exists but could not be read."""


def load_ignore_rules(root: Path) -> list[tuple[bool, str]]:
    """Read and compile `<root>/.daecoreignore`; absent files are a no-op."""
    rules, _sha256 = load_ignore_policy(root)
    return rules


def load_ignore_policy(
    root: Path,
) -> tuple[list[tuple[bool, str]], str | None]:
    """Read one ignore-policy snapshot and return its rules and content hash."""
    path = usable_path(resolved_logical_path(root) / IGNORE_FILENAME)
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return [], None
    except OSError as exc:
        raise UnreadableIgnoreFileError(
            f"could not read {IGNORE_FILENAME}: {type(exc).__name__}"
        ) from exc
    try:
        text = raw.decode('utf-8')
    except UnicodeError as exc:
        raise InvalidIgnoreFileError(
            f"{IGNORE_FILENAME} must be valid UTF-8"
        ) from exc
    return _compile_ignore(text), hashlib.sha256(raw).hexdigest()
