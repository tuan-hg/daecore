"""Recognize the same declared hook across host encodings and marker removal."""
from __future__ import annotations

import copy
import os
from typing import Any

from ._json_patch_values import SENTINEL_KEY


def find_by_sentinel(array: list[Any], sentinel: str) -> int | None:
    for idx, item in enumerate(array):
        if isinstance(item, dict) and item.get(SENTINEL_KEY) == sentinel:
            return idx
    return None


def find_legacy_equivalent_entries(
    array: list[Any],
    value: dict[str, Any],
) -> tuple[list[int], bool]:
    """Find pre-sentinel entries whose hook invocation matches `value`.

    Earlier setup generations wrote the same hook group under a different
    JSON encoding — a `command`+`args` split instead of one quoted
    `command` string, forward slashes instead of backslashes, a different
    drive-letter case, or an older `matcher`/`timeout`. `hook_group_identity`
    normalises past those so a re-encoded (or re-configured) registration of
    the same script is still recognised as the same hook.

    `matcher` and per-command metadata are deliberately NOT part of the
    match. `value` is always a Daecore-owned template entry, so a
    sentinel-less peer that invokes the SAME script path is Daecore's own
    stale registration, not user content — Daecore owns that hook and its
    current template `matcher` must win on adoption. Excluding `matcher` is
    what lets Daecore update its own hooks (e.g. widen the PostToolUse
    matcher to add a tool); keying on it instead would strand the old entry
    as a permanent duplicate the update can never reconcile.

    Returns `(matches, canonical)`. When `canonical` is True the match was
    made on script identity: `value`'s script path is Daecore's own, so
    every matching entry is a stale form of that exact hook and all of them
    collapse, however many. When the shape can't be canonicalised, matching
    falls back to raw structural equality and the caller keeps the old
    single-match guard, since a byte-identical peer outside a recognisable
    hook shape can't be safely claimed sight unseen.
    """
    comparable = without_sentinel(value)
    value_identity = hook_group_identity(comparable)
    matches: list[int] = []
    for idx, item in enumerate(array):
        if is_unmarked_equivalent(item, comparable, value_identity):
            matches.append(idx)
    return matches, value_identity is not None


def is_unmarked_equivalent(item, comparable, value_identity) -> bool:
    """Match an unmarked peer; any marker key prevents adoption."""
    if not isinstance(item, dict) or SENTINEL_KEY in item:
        return False
    if value_identity is not None:
        return hook_group_identity(item) == value_identity
    return item == comparable


def without_sentinel(value: dict[str, Any]) -> dict[str, Any]:
    clone = copy.deepcopy(value)
    clone.pop(SENTINEL_KEY, None)
    return clone


def hook_group_identity(entry: dict[str, Any]) -> tuple[Any, ...] | None:
    """Canonical identity for a `/hooks/<Event>` array entry.

    Keyed on the `hooks` list's parsed invocations only, in order —
    `matcher` and any other sibling keys never enter the comparison.
    Returns None when `entry` doesn't have the expected hook-group shape
    (no `hooks` list, or a command inside it that doesn't parse), so
    callers fall back to raw structural equality.
    """
    hooks = entry.get('hooks')
    if not isinstance(hooks, list) or not hooks:
        return None
    identities: list[tuple[str, str, tuple[str, ...]]] = []
    for cmd in hooks:
        if not isinstance(cmd, dict):
            return None
        identity = canonical_hook_invocation(cmd)
        if identity is None:
            return None
        identities.append(identity)
    return tuple(identities)


def canonical_hook_invocation(cmd: dict[str, Any]) -> tuple[str, str, tuple[str, ...]] | None:
    """Parse a hook command dict into `(executable, script_path, extra_args)`.

    Handles both encodings a Claude `settings.json` carries in practice:
    a single `command` string (optionally `node "quoted path"` for a path
    with spaces), or a bare `command` executable plus a separate `args`
    list carrying the script path. Returns None when there's no script to
    compare — a missing/blank `command`, or a bare executable with
    nothing after it.
    """
    command = cmd.get('command')
    if not isinstance(command, str) or not command.strip():
        return None
    args = cmd.get('args')
    if isinstance(args, list) and args and all(isinstance(a, str) for a in args):
        executable = command.strip().casefold()
        script, *extra = args
    else:
        tokens = tokenize_command_string(command)
        if len(tokens) < 2:
            return None
        executable, script, *extra = tokens
        executable = executable.casefold()
    return (executable, canonical_script_path(script), tuple(extra))


def canonical_script_path(path: str) -> str:
    """Normalise a hook script path for cross-encoding identity comparison.

    Unifies `/` and `\\` separators and collapses `.`/`..` segments via
    `os.path.normpath`. Windows paths are case-insensitive, so they are folded;
    POSIX paths retain case because two spellings can name different files.
    """
    unified = path.replace('\\', '/')
    normalized = os.path.normpath(unified).replace('\\', '/')
    return normalized.casefold() if os.name == 'nt' else normalized


def tokenize_command_string(command: str) -> list[str]:
    """Split a shell-style command string into tokens, honouring quotes.

    Handles `node "C:\\Program Files\\example app\\foo.js"` — a quoted
    argument that itself contains spaces — without treating backslashes
    as escape characters, since Windows paths use them as separators.
    """
    tokens: list[str] = []
    i, n = 0, len(command)
    while i < n:
        while i < n and command[i].isspace():
            i += 1
        if i >= n:
            break
        if command[i] in ('"', "'"):
            quote = command[i]
            i += 1
            start = i
            while i < n and command[i] != quote:
                i += 1
            tokens.append(command[start:i])
            i += 1
        else:
            start = i
            while i < n and not command[i].isspace():
                i += 1
            tokens.append(command[start:i])
    return tokens


def strip_owned_sentinels(node: Any) -> Any:
    """Deep copy with every in-band `_daecore_owned` marker removed.

    The normalisation basis for every plan-time comparison: hosts that
    re-serialize their config through a typed schema drop the marker keys,
    so two documents that differ only in markers must compare equal.
    """
    if isinstance(node, dict):
        return {
            key: strip_owned_sentinels(value)
            for key, value in node.items()
            if key != SENTINEL_KEY
        }
    if isinstance(node, list):
        return [strip_owned_sentinels(value) for value in node]
    return node
