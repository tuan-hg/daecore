"""JSON-pointer + sentinel-key merge engine.

Target: `.claude/settings.json` (and any future JSON-shaped host config
that adopts the sentinel-key convention).

Ownership model: each Daecore-owned object
carries a `_daecore_owned` sentinel string. The engine upserts by that
sentinel rather than by array index — adjacent user-authored entries
are never reordered or dropped.

Patch file shape:

    {
      "_daecore_setup_version": "<v>",
      "patches": [
        {
          "op": "upsert-by-sentinel" | "remove-by-sentinel" | "ensure-value",
          "path": "/hooks/SessionStart",
          "sentinel": "claude.hooks.session-start-banner@1",
          "value": { "_daecore_owned": "claude.hooks.session-start-banner@1", ... }
        }
      ]
    }
"""
from __future__ import annotations

import copy
import difflib
import json
import os
from pathlib import Path
from typing import Any

from daecore.sentinel.hashing import compute_content_hash

from .types import (
    DetectionResult,
    MergeAction,
    MergePlan,
    SetupError,
    require_setup_write_authority,
)

SENTINEL_KEY = '_daecore_owned'
SETUP_VERSION_KEY = '_daecore_setup_version'
SETUP_TEMPLATE_HASH_KEY = '_daecore_setup_template_hash'
SETUP_CONTENT_HASH_KEY = '_daecore_setup_content_hash'

VALID_OPS = frozenset({
    'upsert-by-sentinel',
    'remove-by-sentinel',
    'upsert-by-key',
    'remove-by-key',
    'ensure-value',
})


class JsonPatchEngine:
    """Apply sentinel-aware patches to a JSON document.

    The engine is conservative: any node it didn't put there it leaves
    alone. Even within an owned array, only entries matching a known
    sentinel are touched — peer entries (user-authored or third-party
    plugin) survive unmodified.
    """

    name = 'json-patch'

    def detect(self, path: Path) -> DetectionResult:
        if not path.exists():
            return DetectionResult(present=False)
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
        except json.JSONDecodeError as exc:
            raise SetupError(
                f'Failed to parse JSON at {path}: {exc.msg} (line {exc.lineno})',
            ) from exc

        installed_version = data.get(SETUP_VERSION_KEY) if isinstance(data, dict) else None
        owned_payload = _collect_owned_payload(data) if isinstance(data, dict) else {}
        content_hash = compute_content_hash(_canonical_json(owned_payload)) if owned_payload else None
        recorded_template_hash = data.get(SETUP_TEMPLATE_HASH_KEY) if isinstance(data, dict) else None
        return DetectionResult(
            present=True,
            installed_version=installed_version,
            installed_hash=content_hash,
            template_hash_recorded=recorded_template_hash,
        )

    def plan(
        self,
        existing: str | None,
        template: str,
        version: str,
        *,
        template_hash: str,
    ) -> MergePlan:
        try:
            patch_doc = json.loads(template)
        except json.JSONDecodeError as exc:
            raise SetupError(f'Patch template is not valid JSON: {exc.msg}') from exc
        patches = patch_doc.get('patches', [])
        if not isinstance(patches, list):
            raise SetupError('Patch template is missing a top-level `patches` array.')

        if existing is None:
            base: dict[str, Any] = {}
        else:
            try:
                base = json.loads(existing)
            except json.JSONDecodeError as exc:
                raise SetupError(f'Existing settings.json is not valid JSON: {exc.msg}') from exc
            if not isinstance(base, dict):
                raise SetupError('Existing settings.json must be a JSON object at root.')

        # Hash the CURRENT on-disk owned payload before re-applying the
        # patch. Customisation detection needs the pre-patch state —
        # otherwise reapplying the patch silently undoes the user edit.
        current_owned_payload = _collect_owned_payload(base)
        current_owned_hash = (
            compute_content_hash(_canonical_json(current_owned_payload)) if current_owned_payload else None
        )

        expected_doc: dict[str, Any] = {}
        self._apply_patches(expected_doc, patches)
        expected_owned_payload = _collect_owned_payload(expected_doc)

        new_doc = copy.deepcopy(base)
        self._apply_patches(new_doc, patches)

        new_doc[SETUP_VERSION_KEY] = version
        new_doc[SETUP_TEMPLATE_HASH_KEY] = template_hash
        owned_payload = _collect_owned_payload(new_doc)
        installed_hash = compute_content_hash(_canonical_json(owned_payload))
        new_doc[SETUP_CONTENT_HASH_KEY] = installed_hash

        new_text = _canonical_json(new_doc, indent=2) + '\n'
        existing_text = '' if existing is None else existing
        if existing is not None and _canonical_json(base) == _canonical_json(new_doc):
            return MergePlan(
                action=MergeAction.NOOP,
                target_path=Path('<unbound>'),
                payload=None,
                rationale='settings.json already carries the current Daecore patches.',
            )

        recorded_content_hash = base.get(SETUP_CONTENT_HASH_KEY)
        recorded_template_hash = base.get(SETUP_TEMPLATE_HASH_KEY)

        if existing is None:
            action = MergeAction.CREATE
            rationale = 'No settings.json present; creating with Daecore patches.'
        elif (
            recorded_content_hash is not None
            and recorded_content_hash != current_owned_hash
            and recorded_template_hash == template_hash
        ):
            if current_owned_payload != expected_owned_payload:
                # The template itself is unchanged, and the semantic owned
                # projection differs from what that template declares.
                action = MergeAction.CUSTOMIZED
                rationale = (
                    'Daecore-owned settings.json entries have been edited since install. '
                    'Run `daecore setup --refresh-templates` to resolve (prompts first).'
                )
            else:
                action = MergeAction.STALE_REFRESH
                rationale = (
                    'Daecore-owned entries match the current template; refreshing '
                    'ownership hash metadata.'
                )
        elif base.get(SETUP_VERSION_KEY) is None:
            action = MergeAction.MERGE_KEYS
            rationale = 'Daecore patches absent; inserting alongside existing entries.'
        else:
            action = MergeAction.STALE_REFRESH
            rationale = 'Older Daecore template recorded; refreshing patches in place.'

        return MergePlan(
            action=action,
            target_path=Path('<unbound>'),
            payload=new_text,
            diff_preview=_unified_diff(existing_text, new_text),
            rationale=rationale,
            metadata={
                'installed_hash': installed_hash,
                'patch_count': len(patches),
            },
        )

    def apply(self, path: Path, plan: MergePlan) -> None:
        if plan.action == MergeAction.NOOP or plan.payload is None:
            return
        require_setup_write_authority()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + '.daecore-tmp')
        tmp.write_text(plan.payload, encoding='utf-8', newline='\n')
        tmp.replace(path)

    def _apply_patches(
        self,
        doc: dict[str, Any],
        patches: list[dict[str, Any]],
    ) -> None:
        for patch in patches:
            self._apply_patch(doc, patch)
        _converge_owned_array_order(doc, patches)

    def _apply_patch(self, doc: dict[str, Any], patch: dict[str, Any]) -> None:
        op = patch.get('op')
        if op not in VALID_OPS:
            raise SetupError(f'Unsupported patch op: {op!r}')
        pointer = patch.get('path')
        sentinel = patch.get('sentinel')
        if not isinstance(pointer, str) or not pointer.startswith('/'):
            raise SetupError(f'Patch path must be a JSON pointer; got {pointer!r}')
        if not isinstance(sentinel, str) or not sentinel:
            raise SetupError(f'Patch must carry a non-empty sentinel; got {sentinel!r}')

        if op in ('upsert-by-key', 'remove-by-key'):
            self._apply_key_op(doc, op, pointer, sentinel, patch)
            return

        if op == 'ensure-value':
            parent, leaf = _resolve_pointer(doc, pointer, create_missing=True)
            expected = patch.get('value')
            if leaf not in parent:
                parent[leaf] = expected
            elif type(parent[leaf]) is not type(expected) or parent[leaf] != expected:
                raise SetupError(
                    f'JSON pointer {pointer} must equal {expected!r}; '
                    f'found {parent[leaf]!r}.'
                )
            return

        parent, leaf = _resolve_pointer(doc, pointer, create_missing=True)
        array = parent.setdefault(leaf, [])
        if not isinstance(array, list):
            raise SetupError(f'JSON pointer {pointer} does not resolve to an array.')

        if op == 'upsert-by-sentinel':
            value = patch.get('value')
            if not isinstance(value, dict):
                raise SetupError(
                    f'upsert-by-sentinel requires a dict value; got {type(value).__name__}.'
                )
            if value.get(SENTINEL_KEY) != sentinel:
                raise SetupError(
                    f'Patch value sentinel mismatch: value carries '
                    f'{value.get(SENTINEL_KEY)!r}, patch declares {sentinel!r}.'
                )
            existing_idx = _find_by_sentinel(array, sentinel)
            if existing_idx is None:
                legacy_matches, canonical = _find_legacy_equivalent_entries(array, value)
                if canonical and legacy_matches:
                    array[legacy_matches[0]] = value
                    for idx in reversed(legacy_matches[1:]):
                        del array[idx]
                elif len(legacy_matches) == 1:
                    array[legacy_matches[0]] = value
                else:
                    array.append(value)
            else:
                existing_idx = _remove_duplicate_sentinel_entries(
                    array,
                    sentinel,
                    keep_idx=existing_idx,
                )
                array[existing_idx] = value
                _remove_legacy_equivalent_entries(array, value, keep_idx=existing_idx)
        elif op == 'remove-by-sentinel':
            existing_idx = _find_by_sentinel(array, sentinel)
            if existing_idx is not None:
                array.pop(existing_idx)

    def _apply_key_op(
        self,
        doc: dict[str, Any],
        op: str,
        pointer: str,
        sentinel: str,
        patch: dict[str, Any],
    ) -> None:
        """Object-key upsert/remove for paths like `/mcpServers/daecore`.

        The leaf is a dict KEY, not an array slot. Sentinel still travels
        inside the value's `_daecore_owned` field so `_collect_owned_payload`
        picks it up for drift hashing. On upsert, the leaf key is set
        directly. On remove, the leaf key is dropped only when its value
        carries the expected sentinel — never blind-deletes a peer entry.
        """
        parent, leaf = _resolve_pointer(doc, pointer, create_missing=True)
        existing_value = parent.get(leaf)
        if op == 'upsert-by-key':
            value = patch.get('value')
            if not isinstance(value, dict):
                raise SetupError(
                    f'upsert-by-key requires a dict value; got {type(value).__name__}.'
                )
            if value.get(SENTINEL_KEY) != sentinel:
                raise SetupError(
                    f'Patch value sentinel mismatch: value carries '
                    f'{value.get(SENTINEL_KEY)!r}, patch declares {sentinel!r}.'
                )
            if (
                isinstance(existing_value, dict)
                and SENTINEL_KEY in existing_value
                and existing_value.get(SENTINEL_KEY) != sentinel
            ):
                raise SetupError(
                    f'JSON pointer {pointer} already owned by '
                    f'{existing_value.get(SENTINEL_KEY)!r}; refusing to overwrite '
                    f'with sentinel {sentinel!r}.'
                )
            parent[leaf] = value
        elif op == 'remove-by-key':
            # Only drop the leaf when it carries the expected sentinel.
            # A leaf without the Daecore sentinel is a peer entry (user-authored
            # or third-party) that uninstall must NOT touch.
            if (
                isinstance(existing_value, dict)
                and existing_value.get(SENTINEL_KEY) == sentinel
            ):
                del parent[leaf]


def _resolve_pointer(
    doc: dict[str, Any],
    pointer: str,
    *,
    create_missing: bool,
) -> tuple[dict[str, Any], str]:
    """Walk a JSON pointer to its leaf key, returning `(parent_dict, leaf_key)`.

    With `create_missing=True`, intermediate keys are created as empty
    dicts so an empty settings.json can absorb deep paths in one shot.
    """
    parts = [_unescape_pointer(p) for p in pointer.split('/')[1:]]
    if not parts:
        raise SetupError(f'JSON pointer must reference a leaf key; got {pointer!r}.')
    current: Any = doc
    for part in parts[:-1]:
        if not isinstance(current, dict):
            raise SetupError(f'JSON pointer {pointer} traverses a non-object node.')
        if part not in current:
            if not create_missing:
                raise SetupError(f'JSON pointer {pointer} not present.')
            current[part] = {}
        current = current[part]
    if not isinstance(current, dict):
        raise SetupError(f'JSON pointer {pointer} parent is not an object.')
    return current, parts[-1]


def _unescape_pointer(token: str) -> str:
    """Decode RFC 6901 escapes: `~1` → `/`, `~0` → `~` (in that order)."""
    return token.replace('~1', '/').replace('~0', '~')


def _find_by_sentinel(array: list[Any], sentinel: str) -> int | None:
    for idx, item in enumerate(array):
        if isinstance(item, dict) and item.get(SENTINEL_KEY) == sentinel:
            return idx
    return None


def _converge_owned_array_order(
    doc: dict[str, Any],
    patches: list[dict[str, Any]],
) -> None:
    """Order managed array entries by patch order without moving peer slots."""
    desired_by_pointer: dict[str, list[str]] = {}
    for patch in patches:
        op = patch.get('op')
        if op not in ('upsert-by-sentinel', 'remove-by-sentinel'):
            continue
        pointer = patch['path']
        sentinel = patch['sentinel']
        desired = desired_by_pointer.setdefault(pointer, [])
        if op == 'remove-by-sentinel':
            if sentinel in desired:
                desired.remove(sentinel)
        elif sentinel not in desired:
            desired.append(sentinel)

    for pointer, desired in desired_by_pointer.items():
        if len(desired) < 2:
            continue
        parent, leaf = _resolve_pointer(doc, pointer, create_missing=False)
        array = parent.get(leaf)
        if not isinstance(array, list):
            continue

        desired_set = set(desired)
        owned_slots: list[int] = []
        owned_by_sentinel: dict[str, dict[str, Any]] = {}
        for idx, item in enumerate(array):
            if not isinstance(item, dict):
                continue
            sentinel = item.get(SENTINEL_KEY)
            if sentinel in desired_set:
                owned_slots.append(idx)
                owned_by_sentinel[sentinel] = item

        ordered = [owned_by_sentinel[sentinel] for sentinel in desired]
        for idx, item in zip(owned_slots, ordered, strict=True):
            array[idx] = item


def _find_legacy_equivalent_entries(
    array: list[Any],
    value: dict[str, Any],
) -> tuple[list[int], bool]:
    """Find pre-sentinel entries whose hook invocation matches `value`.

    Earlier setup generations wrote the same hook group under a different
    JSON encoding — a `command`+`args` split instead of one quoted
    `command` string, forward slashes instead of backslashes, a different
    drive-letter case, or an older `matcher`/`timeout`. `_hook_group_identity`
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
    comparable = _without_sentinel(value)
    value_identity = _hook_group_identity(comparable)
    matches: list[int] = []
    for idx, item in enumerate(array):
        if not isinstance(item, dict) or SENTINEL_KEY in item:
            continue
        if value_identity is not None:
            if _hook_group_identity(item) == value_identity:
                matches.append(idx)
        elif item == comparable:
            matches.append(idx)
    return matches, value_identity is not None


def _remove_duplicate_sentinel_entries(
    array: list[Any],
    sentinel: str,
    *,
    keep_idx: int,
) -> int:
    for idx in range(len(array) - 1, -1, -1):
        if idx == keep_idx:
            continue
        item = array[idx]
        if isinstance(item, dict) and item.get(SENTINEL_KEY) == sentinel:
            array.pop(idx)
            if idx < keep_idx:
                keep_idx -= 1
    return keep_idx


def _remove_legacy_equivalent_entries(
    array: list[Any],
    value: dict[str, Any],
    *,
    keep_idx: int,
) -> None:
    """Drop pre-sentinel entries that are legacy forms of `value`.

    Same identity predicate as `_find_legacy_equivalent_entries` (`matcher`
    intentionally excluded — see there): a sentinel-less peer at the same
    Daecore-owned script path is a stale registration and is swept alongside
    the entry `apply` just wrote at `keep_idx`.
    """
    comparable = _without_sentinel(value)
    value_identity = _hook_group_identity(comparable)
    for idx in range(len(array) - 1, -1, -1):
        if idx == keep_idx:
            continue
        item = array[idx]
        if not isinstance(item, dict) or SENTINEL_KEY in item:
            continue
        if value_identity is not None:
            if _hook_group_identity(item) == value_identity:
                array.pop(idx)
        elif item == comparable:
            array.pop(idx)


def _without_sentinel(value: dict[str, Any]) -> dict[str, Any]:
    clone = copy.deepcopy(value)
    clone.pop(SENTINEL_KEY, None)
    return clone


def _hook_group_identity(entry: dict[str, Any]) -> tuple[Any, ...] | None:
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
        identity = _canonical_hook_invocation(cmd)
        if identity is None:
            return None
        identities.append(identity)
    return tuple(identities)


def _canonical_hook_invocation(cmd: dict[str, Any]) -> tuple[str, str, tuple[str, ...]] | None:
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
        tokens = _tokenize_command_string(command)
        if len(tokens) < 2:
            return None
        executable, script, *extra = tokens
        executable = executable.casefold()
    return (executable, _canonical_script_path(script), tuple(extra))


def _canonical_script_path(path: str) -> str:
    """Normalise a hook script path for cross-encoding identity comparison.

    Unifies `/` and `\\` separators, collapses `.`/`..` segments via
    `os.path.normpath`, and case-folds the result — a forward-slash path
    from one setup generation then compares equal to a backslash path
    (any drive-letter case) from another. Folding is explicit rather than
    left to `os.path.normcase` so the comparison is deterministic
    regardless of the host OS (`normcase` only folds case on Windows).
    """
    unified = path.replace('\\', '/')
    normalized = os.path.normpath(unified).replace('\\', '/')
    return normalized.casefold()


def _tokenize_command_string(command: str) -> list[str]:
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


def _collect_owned_payload(doc: dict[str, Any]) -> dict[str, Any]:
    """Return the semantic tree containing every sentinel-owned object.

    Dictionary placement and owned-array order remain significant. Unowned
    branches are pruned, so user or plugin array peers never enter the hash.
    """
    contains_owned, projection = _project_owned_subtree(doc)
    if contains_owned and isinstance(projection, dict):
        return projection
    return {}


def _project_owned_subtree(node: Any) -> tuple[bool, Any]:
    if isinstance(node, dict):
        if SENTINEL_KEY in node:
            return True, node  # Don't double-count nested owned entries; outer wins.
        projected_dict: dict[str, Any] = {}
        for key, value in node.items():
            contains_owned, projected = _project_owned_subtree(value)
            if contains_owned:
                projected_dict[key] = projected
        return bool(projected_dict), projected_dict
    if isinstance(node, list):
        projected_list: list[Any] = []
        for value in node:
            contains_owned, projected = _project_owned_subtree(value)
            if contains_owned:
                projected_list.append(projected)
        return bool(projected_list), projected_list
    return False, None


def _canonical_json(data: Any, *, indent: int | None = None) -> str:
    """Stable JSON rendering — sorted keys, `\\n` line endings, UTF-8 safe.

    `indent=None` is used for hashing; `indent=2` for on-disk write.
    """
    return json.dumps(
        data,
        sort_keys=True,
        indent=indent,
        ensure_ascii=False,
        separators=(',', ': ') if indent else (',', ':'),
    )


def _unified_diff(before: str, after: str) -> str:
    diff = difflib.unified_diff(
        before.splitlines(keepends=False),
        after.splitlines(keepends=False),
        fromfile='before',
        tofile='after',
        n=3,
        lineterm='',
    )
    return '\n'.join(diff)
