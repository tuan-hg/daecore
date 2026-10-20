"""JSON-pointer + sentinel-key merge engine.

Target: the JSON-shaped user-scope host configs (`~/.claude.json`,
`~/.cursor/mcp.json`, `~/.cursor/hooks.json`, Copilot's `mcp-config.json`)
and any future JSON host file that adopts the sentinel-key convention.

Ownership model: each Daecore-owned object is written with a
`_daecore_owned` sentinel string, and the engine upserts by that sentinel
rather than by array index — adjacent user-authored entries are never
reordered or dropped. The sentinel is a breadcrumb, not the source of
truth: hosts that re-serialize their config through a typed schema
(Claude Code does this to `~/.claude.json`) strip unknown keys from array
entries, so every plan-time judgement — no-op detection, the owned
content hash, customization verdicts — is made on the sentinel-less
canonical form, locating entries by sentinel when it survived and by
structural identity against the template otherwise. A host rewrite that
only removed the markers therefore changes no verdict and triggers no
rewrite-war with the host.

Patch file shape:

    {
      "_daecore_setup_version": "<v>",
      "patches": [
        {
          "op": "upsert-by-sentinel" | "remove-by-sentinel" | "ensure-value",
          "path": "/mcpServers/daecore",
          "sentinel": "claude.mcp.daecore@1",
          "value": { "_daecore_owned": "claude.mcp.daecore@1", ... }
        }
      ]
    }
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any

from daecore.sentinel.hashing import compute_content_hash

from ._publish import publish_text, render_diff
from .types import (
    MergeAction,
    MergePlan,
    SetupError,
    require_setup_write_authority,
)

SENTINEL_KEY = '_daecore_owned'
SETUP_VERSION_KEY = '_daecore_setup_version'
SETUP_TEMPLATE_HASH_KEY = '_daecore_setup_template_hash'
SETUP_CONTENT_HASH_KEY = '_daecore_setup_content_hash'
SETUP_HASH_BASIS_KEY = '_daecore_setup_hash_basis'
SETUP_HASH_BASIS = 2
SETUP_STRINGS_KEY = '_daecore_setup_strings'

_MISSING = object()

VALID_OPS = frozenset({
    'upsert-by-sentinel',
    'remove-by-sentinel',
    'upsert-by-key',
    'remove-by-key',
    'ensure-value',
    'upsert-string',
})


class JsonPatchEngine:
    """Apply sentinel-aware patches to a JSON document.

    Each managed file has one artifact owner. Non-empty string ownership
    markers identify its entries even after their declarations retire;
    unmarked user and third-party peers survive reconciliation.
    """

    name = 'json-patch'

    def __init__(self, *, comments: bool = False):
        self.comments = comments

    def plan(
        self,
        existing: str | None,
        template: str,
        version: str,
        *,
        template_hash: str,
    ) -> MergePlan:
        patches = _parse_patch_template(template)

        if existing is None:
            base: dict[str, Any] = {}
        else:
            try:
                if self.comments:
                    from . import jsonc

                    base = jsonc.loads(existing)
                else:
                    base = json.loads(existing)
            except json.JSONDecodeError as exc:
                raise SetupError(f'Existing settings.json is not valid JSON: {exc.msg}') from exc
            if not isinstance(base, dict):
                raise SetupError('Existing settings.json must be a JSON object at root.')

        # Judge the CURRENT on-disk owned surface before re-applying the
        # patch. Customisation detection needs the pre-patch state —
        # otherwise reapplying the patch silently undoes the user edit.
        # The projection is template-driven and sentinel-less so a host
        # that stripped the in-band markers still reads as unmodified.
        current_owned_projection = _template_owned_projection(base, patches)
        expected_doc: dict[str, Any] = {}
        self._apply_patches(expected_doc, patches)
        expected_owned_projection = _template_owned_projection(expected_doc, patches)

        new_doc = copy.deepcopy(base)
        retired = prune_owned_entries(new_doc, patches)
        # Retired marked entries still participate in the original installed
        # hash. Dropping or moving a declaration must not hide an edit or make
        # an untouched predecessor look customized.
        retired_keys = [
            tuple(_unescape_pointer(part) for part in patch['path'].split('/')[1:])
            for patch in retired if patch['op'] == 'upsert-by-key'
        ]
        previous_patches = [
            patch for patch in patches
            if not any(
                tuple(_unescape_pointer(part) for part in patch['path'].split('/')[1:])
                [:len(parent)] == parent
                for parent in retired_keys
            )
        ]
        comparison_projection = _projection_with_repairable_nulls(
            _template_owned_projection(base, [*previous_patches, *retired]),
            base,
            previous_patches,
            expected_owned_projection,
        )
        current_owned_hash = (
            compute_content_hash(_canonical_json(comparison_projection))
            if comparison_projection else None
        )
        if retired:
            # A marked entry no patch declares may lie outside the installed
            # hash. A matching current-declaration hash proves the rest is
            # untouched; equality with the new template alone proves no such
            # thing when the edits are confined to a retired entry.
            declared_projection = _projection_with_repairable_nulls(
                current_owned_projection, base, patches, expected_owned_projection,
            )
            declared_hash = (
                compute_content_hash(_canonical_json(declared_projection))
                if declared_projection else None
            )
            if _ownership_hash_matches(base, declared_hash):
                current_owned_hash = declared_hash

        markerless_key_conflicts = tuple(
            pointer for pointer in _markerless_key_conflicts(
                base, patches, current_owned_hash=current_owned_hash,
            )
            if _peek_pointer_value(new_doc, pointer) is not _MISSING
        )
        if markerless_key_conflicts:
            joined = ', '.join(markerless_key_conflicts)
            return MergePlan(
                action=MergeAction.ORPHAN_FILE_NO_MARKER,
                target_path=Path('<unbound>'),
                rationale=(
                    f'Existing unowned JSON key(s) {joined} conflict with the '
                    'Daecore template; refusing to replace them. Force applies '
                    'only to Daecore-owned content.'
                ),
            )

        self._apply_patches(new_doc, patches)

        new_doc[SETUP_VERSION_KEY] = version
        new_doc[SETUP_TEMPLATE_HASH_KEY] = template_hash
        new_doc[SETUP_HASH_BASIS_KEY] = SETUP_HASH_BASIS
        installed_hash = recorded_content_hash(new_doc, patches)
        new_doc[SETUP_CONTENT_HASH_KEY] = installed_hash

        new_text = _canonical_json(new_doc, indent=2) + '\n'
        if self.comments and existing is not None:
            from . import jsonc

            new_text = jsonc.rewrite(existing, new_doc)
        existing_text = '' if existing is None else existing
        # Sentinel-less equality: `new_doc` always carries in-band markers
        # (the upsert re-adds them), but the host may have stripped them
        # from `base`. Comparing the marked forms would make every plan a
        # rewrite on such hosts — write, host strips, write again, forever.
        if not retired and existing is not None and _canonical_json(
            _strip_owned_sentinels(base)
        ) == _canonical_json(_strip_owned_sentinels(new_doc)):
            return MergePlan(
                action=MergeAction.NOOP,
                target_path=Path('<unbound>'),
                payload=None,
                rationale='settings.json already carries the current Daecore patches.',
            )

        stamped_content_hash = base.get(SETUP_CONTENT_HASH_KEY)
        recorded_template_hash = base.get(SETUP_TEMPLATE_HASH_KEY)
        recorded_hash_basis = base.get(SETUP_HASH_BASIS_KEY)

        if existing is None:
            action = MergeAction.CREATE
            rationale = 'No settings.json present; creating with Daecore patches.'
        elif base.get(SETUP_VERSION_KEY) is None:
            action = MergeAction.MERGE_KEYS
            rationale = 'Daecore patches absent; inserting alongside existing entries.'
        elif recorded_hash_basis != SETUP_HASH_BASIS:
            # A hash stamped under a missing or unknown basis proves nothing
            # about the content it covers, so it never authorizes a rewrite.
            if current_owned_projection == expected_owned_projection:
                action = MergeAction.STALE_REFRESH
                rationale = (
                    'Daecore ownership metadata names no supported hash basis, '
                    'but the owned entries match the current template; '
                    'refreshing metadata without treating the file as edited.'
                )
            else:
                action = MergeAction.CUSTOMIZED
                rationale = (
                    'Daecore ownership metadata names no supported hash basis '
                    'and the owned entries differ from the current template. '
                    'Review the diff before approving a refresh; setup cannot '
                    'safely infer whether the difference is an operator edit.'
                )
        elif (
            not isinstance(stamped_content_hash, str)
            or not isinstance(recorded_template_hash, str)
        ):
            if current_owned_projection == expected_owned_projection:
                action = MergeAction.STALE_REFRESH
                rationale = (
                    'Daecore ownership metadata is incomplete, but the owned '
                    'entries match the current template; repairing metadata.'
                )
            else:
                action = MergeAction.CUSTOMIZED
                rationale = (
                    'Daecore ownership metadata is incomplete and the owned '
                    'entries differ from the current template. Setup cannot '
                    'prove a safe replacement; review the diff first.'
                )
        elif (
            stamped_content_hash != current_owned_hash
        ):
            if retired or current_owned_projection != expected_owned_projection:
                action = MergeAction.CUSTOMIZED
                rationale = (
                    'Daecore-owned entries changed after their installed '
                    'content hash was recorded. Template-version churn does '
                    'not waive that edit; review the diff before replacing it.'
                )
            else:
                action = MergeAction.STALE_REFRESH
                rationale = (
                    'Daecore-owned entries match the current template; refreshing '
                    'ownership hash metadata.'
                )
        else:
            action = MergeAction.STALE_REFRESH
            rationale = 'Older Daecore template recorded; refreshing patches in place.'

        return MergePlan(
            action=action,
            target_path=Path('<unbound>'),
            payload=new_text,
            diff_preview=render_diff(existing_text, new_text),
            rationale=rationale,
            metadata={
                'installed_hash': installed_hash,
                'patch_count': len(patches),
            },
        )

    def apply(self, path: Path, plan: MergePlan, *, preimage: str | None) -> None:
        if not plan.is_writable or plan.payload is None:
            return
        require_setup_write_authority()
        publish_text(path, plan.payload, preimage=preimage)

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

        if op == 'upsert-string':
            value = patch.get('value')
            if not isinstance(value, str) or not value:
                raise SetupError('An owned instruction reference must be a non-empty string.')
            parent, leaf = _resolve_pointer(doc, pointer, create_missing=True)
            array = parent.setdefault(leaf, [])
            if not isinstance(array, list) or not all(isinstance(item, str) for item in array):
                raise SetupError(f'JSON pointer {pointer} must be an array of strings.')
            records = _string_records(doc)
            row = {'path': pointer, 'value': value}
            if value not in array:
                array.append(value)
            elif records.get(sentinel) != row:
                return  # The user already listed it; without a receipt, removal keeps it.
            records[sentinel] = row
            doc[SETUP_STRINGS_KEY] = records
            return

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

        if op == 'remove-by-sentinel':
            try:
                parent, leaf = _resolve_pointer(doc, pointer, create_missing=False)
            except SetupError:
                return  # An absent/unreachable owned array cannot be removed.
            if parent.get(leaf) is None:
                return
        else:
            parent, leaf = _resolve_pointer(doc, pointer, create_missing=True)
        array = parent.get(leaf, _MISSING)
        if array is _MISSING or array is None:
            array = []
            parent[leaf] = array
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
            else:
                value = patch.get('value')
                if isinstance(value, dict):
                    matches, canonical = _find_legacy_equivalent_entries(
                        array, value,
                    )
                    if canonical:
                        for idx in reversed(matches):
                            array.pop(idx)
                    elif len(matches) == 1:
                        array.pop(matches[0])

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
        inside the value's `_daecore_owned` field so `_template_owned_projection`
        picks it up for drift hashing. On upsert, the leaf key is set after
        ``plan`` has refused any unproven unmarked collision. On
        remove, the leaf key is dropped only when it carries the expected
        sentinel or exactly matches a structurally proven markerless value
        supplied by the caller — never by name alone.
        """
        if op == 'remove-by-key':
            try:
                parent, leaf = _resolve_pointer(doc, pointer, create_missing=False)
            except SetupError:
                return  # An absent/unreachable owned key cannot be removed.
        else:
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
            removal_value = patch.get('value')
            if (
                isinstance(existing_value, dict)
                and existing_value.get(SENTINEL_KEY) == sentinel
            ):
                del parent[leaf]
            elif (
                isinstance(existing_value, dict)
                and SENTINEL_KEY not in existing_value
                and isinstance(removal_value, dict)
                and existing_value == _without_sentinel(removal_value)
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


def prune_owned_entries(
    doc: dict[str, Any],
    patches: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Remove owned objects absent from the desired declarations, in place.

    An owned object has a non-empty string marker. Key ownership is bound
    to the exact decoded pointer; array ownership is bound to direct array
    membership, never an index. Declared entries are opaque. Malformed
    marker values are data, not ownership evidence or containers to scan.

    Return declarations for removed objects so planning can still judge the
    untouched preimage against its installed hash. Uninstall supplies an
    empty desired set and needs no historical entry list.
    """
    keys: set[tuple[tuple[str, ...], str]] = set()
    arrays: set[tuple[tuple[str, ...], str]] = set()
    for patch in patches:
        op = patch.get('op')
        if op not in ('upsert-by-key', 'upsert-by-sentinel'):
            continue
        pointer = tuple(_unescape_pointer(part) for part in patch['path'].split('/')[1:])
        declarations = keys if op == 'upsert-by-key' else arrays
        declarations.add((pointer, patch['sentinel']))

    retired: list[dict[str, Any]] = _prune_owned_strings(doc, patches)

    def visit(node: Any, position: tuple[str | int, ...]) -> bool:
        if isinstance(node, dict):
            marker = node.get(SENTINEL_KEY)
            if isinstance(marker, str) and marker:
                in_array = bool(position) and isinstance(position[-1], int)
                pointer = position[:-1] if in_array else position
                declarations = arrays if in_array else keys
                if (pointer, marker) in declarations:
                    return False
                retired.append({
                    'op': 'upsert-by-sentinel' if in_array else 'upsert-by-key',
                    'path': ''.join(
                        '/' + str(part).replace('~', '~0').replace('/', '~1')
                        for part in pointer
                    ),
                    'sentinel': marker,
                    'value': dict(node),
                })
                return True
            for key, value in list(node.items()):
                if key != SENTINEL_KEY and visit(value, (*position, key)):
                    del node[key]
        elif isinstance(node, list):
            node[:] = [
                value for index, value in enumerate(node)
                if not visit(value, (*position, index))
            ]
        return False

    if visit(doc, ()):
        doc.clear()
    return retired


def _string_records(doc):
    records = doc.get(SETUP_STRINGS_KEY, {})
    if not isinstance(records, dict):
        raise SetupError('Daecore instruction-reference ownership metadata is malformed.')
    for sentinel, row in records.items():
        if (not isinstance(sentinel, str) or not sentinel or not isinstance(row, dict)
                or set(row) != {'path', 'value'} or not isinstance(row['path'], str)
                or not row['path'].startswith('/') or not isinstance(row['value'], str)):
            raise SetupError('Daecore instruction-reference ownership metadata is malformed.')
    return records


def _prune_owned_strings(doc, patches):
    """A receipt owns one exact string, never its surrounding user list."""
    records = _string_records(doc)
    desired = {patch['sentinel']: {'path': patch['path'], 'value': patch['value']}
               for patch in patches if patch.get('op') == 'upsert-string'}
    retired = []
    for sentinel, row in list(records.items()):
        if desired.get(sentinel) == row:
            continue
        array = _peek_pointer_value(doc, row['path'])
        if isinstance(array, list) and row['value'] in array:
            index = len(array) - 1 - array[::-1].index(row['value'])
            array.pop(index)
        retired.append({'op': 'upsert-string', 'sentinel': sentinel, **row})
        del records[sentinel]
    if not records:
        doc.pop(SETUP_STRINGS_KEY, None)
    return retired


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
            if isinstance(sentinel, str) and sentinel in desired_set:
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

    Unifies `/` and `\\` separators and collapses `.`/`..` segments via
    `os.path.normpath`. Windows paths are case-insensitive, so they are folded;
    POSIX paths retain case because two spellings can name different files.
    """
    unified = path.replace('\\', '/')
    normalized = os.path.normpath(unified).replace('\\', '/')
    return normalized.casefold() if os.name == 'nt' else normalized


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


def _strip_owned_sentinels(node: Any) -> Any:
    """Deep copy with every in-band `_daecore_owned` marker removed.

    The normalisation basis for every plan-time comparison: hosts that
    re-serialize their config through a typed schema drop the marker keys,
    so two documents that differ only in markers must compare equal.
    """
    if isinstance(node, dict):
        return {
            key: _strip_owned_sentinels(value)
            for key, value in node.items()
            if key != SENTINEL_KEY
        }
    if isinstance(node, list):
        return [_strip_owned_sentinels(value) for value in node]
    return node


def _peek_pointer_value(doc: dict[str, Any], pointer: str) -> Any:
    """Resolve a JSON pointer without mutation; ``_MISSING`` when absent."""
    current: Any = doc
    for part in [_unescape_pointer(p) for p in pointer.split('/')[1:]]:
        if not isinstance(current, dict) or part not in current:
            return _MISSING
        current = current[part]
    return current


def _projection_with_repairable_nulls(
    current: dict[str, Any],
    doc: dict[str, Any],
    patches: list[dict[str, Any]],
    expected: dict[str, Any],
) -> dict[str, Any]:
    """Treat an explicit null owned array as repairable host serialization.

    Some typed-schema hosts serialize an empty hook array as ``null``. That
    state is distinct from an absent pointer: null is a malformed rendering
    of a declared container that setup can safely restore, while absence may
    mean the operator removed the owned entry. Only the null pointer is
    substituted for comparison, so an edit to any other owned pointer still
    produces a customization verdict.
    """
    comparable = copy.deepcopy(current)
    for patch in patches:
        if patch.get('op') != 'upsert-by-sentinel':
            continue
        pointer = patch.get('path')
        if (
            isinstance(pointer, str)
            and _peek_pointer_value(doc, pointer) is None
            and pointer in expected
        ):
            comparable[pointer] = copy.deepcopy(expected[pointer])
    return comparable


def _markerless_key_conflicts(
    doc: dict[str, Any],
    patches: list[dict[str, Any]],
    *,
    current_owned_hash: str | None,
) -> tuple[str, ...]:
    """Return same-name keys without a marker or a proving installed hash.

    Partial stamps cannot claim a differing markerless value. An exact
    sentinel-less template match remains adoptable without stamps.
    """
    ownership_proven = _ownership_hash_matches(doc, current_owned_hash)
    conflicts: list[str] = []
    for patch in patches:
        if patch.get('op') != 'upsert-by-key':
            continue
        pointer = patch.get('path')
        expected = patch.get('value')
        if not isinstance(pointer, str) or not isinstance(expected, dict):
            continue
        alternatives = patch.get('conflict_paths', [])
        if not isinstance(alternatives, list) or not all(
            isinstance(path, str) and path.startswith('/') for path in alternatives
        ):
            raise SetupError('Alternate host configuration paths must be JSON pointers.')
        conflicts.extend(path for path in alternatives if _peek_pointer_value(doc, path) is not _MISSING)
        current = _peek_pointer_value(doc, pointer)
        if current is _MISSING:
            continue
        if isinstance(current, dict) and SENTINEL_KEY in current:
            marker = current[SENTINEL_KEY]
            if isinstance(marker, str) and marker:
                continue  # Surviving desired ownership or a pruned predecessor.
            conflicts.append(pointer)
            continue  # A malformed marker never authorizes replacement.
        if isinstance(current, dict) and ownership_proven:
            continue
        if not isinstance(current, dict) or current != _without_sentinel(expected):
            conflicts.append(pointer)
    return tuple(conflicts)


def _template_owned_projection(
    doc: dict[str, Any],
    patches: list[dict[str, Any]],
) -> dict[str, Any]:
    """The owned surface of `doc` as declared by the template's patches.

    Keyed by JSON pointer. Array pointers map to the ordered list of every
    entry the template's upserts own there — matched by surviving sentinel,
    by hook structural identity, or by raw structural equality against the
    template value, mirroring the adoption rules in `_apply_patch`. Key
    pointers map to the leaf value when it is unowned or carries the
    declared sentinel. All collected values are sentinel-stripped, so the
    projection (and the content hash derived from it) is identical whether
    or not the host stripped the in-band markers. Distinct entry order and
    marked duplicates remain significant. Markerless duplicates at one
    canonical hook identity collapse because they are a repairable host
    serialization state that the next apply already converges to one entry.
    """
    array_upserts: dict[str, list[dict[str, Any]]] = {}
    key_upserts: list[dict[str, Any]] = []
    for patch in patches:
        if not isinstance(patch, dict):
            continue
        op = patch.get('op')
        pointer = patch.get('path')
        sentinel = patch.get('sentinel')
        # Malformed patches are skipped here, not rejected: `_apply_patches`
        # is the validator and raises the descriptive SetupError.
        if not isinstance(pointer, str) or not isinstance(sentinel, str):
            continue
        if op == 'upsert-by-sentinel' and isinstance(patch.get('value'), dict):
            array_upserts.setdefault(pointer, []).append(patch)
        elif op == 'upsert-by-key' and isinstance(patch.get('value'), dict):
            key_upserts.append(patch)

    projection: dict[str, Any] = {}
    for patch in patches:
        if patch.get('op') == 'upsert-string':
            array = _peek_pointer_value(doc, patch['path'])
            records = _string_records(doc)
            row = records.get(patch['sentinel'])
            projection['string:' + patch['sentinel']] = {
                'receipt': row,
                'present': isinstance(array, list) and patch['value'] in array,
            }
    for pointer, pointer_patches in array_upserts.items():
        array = _peek_pointer_value(doc, pointer)
        if not isinstance(array, list):
            continue
        sentinels = {patch['sentinel'] for patch in pointer_patches}
        identities: set[tuple[Any, ...]] = set()
        raw_values: list[dict[str, Any]] = []
        for patch in pointer_patches:
            comparable = _without_sentinel(patch['value'])
            identity = _hook_group_identity(comparable)
            if identity is not None:
                identities.add(identity)
            else:
                raw_values.append(comparable)
        owned_entries: list[Any] = []
        claimed_keys: set[tuple[Any, ...]] = set()
        for item in array:
            if not isinstance(item, dict):
                continue
            marker = item.get(SENTINEL_KEY)
            identity = _hook_group_identity(item)
            raw_index = next(
                (index for index, raw in enumerate(raw_values) if item == raw),
                None,
            )
            claim_key = (
                ('identity', *identity)
                if identity is not None and identity in identities
                else ('raw', raw_index) if raw_index is not None
                else None
            )
            if marker is not None:
                if isinstance(marker, str) and marker in sentinels:
                    owned_entries.append(_strip_owned_sentinels(item))
                    if claim_key is not None:
                        claimed_keys.add(claim_key)
                continue  # A foreign marker is never claimed.
            if claim_key is not None and claim_key not in claimed_keys:
                owned_entries.append(_strip_owned_sentinels(item))
                claimed_keys.add(claim_key)
        if owned_entries:
            projection[pointer] = owned_entries
    for patch in key_upserts:
        pointer = patch['path']
        value = _peek_pointer_value(doc, pointer)
        if value is _MISSING or not isinstance(value, dict):
            continue
        marker = value.get(SENTINEL_KEY)
        if marker is None or marker == patch.get('sentinel'):
            projection[pointer] = _strip_owned_sentinels(value)
    return projection


def recorded_content_hash(
    doc: dict[str, Any],
    patches: list[dict[str, Any]],
) -> str | None:
    """The `_daecore_setup_content_hash` value for `doc` under `patches`.

    THE single derivation of that stamp. `plan()` writes what this returns
    and the engine's markerless-adoption proof re-reads it; setup's drift
    scan and Doctor's host checks judge the owned section through `plan()`
    itself, so no second surface derives the stamp today. Any future
    edited-section check must call this function with the same host
    template's patches rather than re-derive: the projection is
    template-anchored, so a document alone does not determine the answer
    and an independent implementation cannot agree except by coincidence.

    `None` when the template owns nothing in this document, which callers
    read as "no comparable stamp" rather than as a hash of emptiness.
    """
    projection = _template_owned_projection(doc, patches)
    if not projection:
        return None
    return compute_content_hash(_canonical_json(projection))


def proven_markerless_key_values(
    doc: dict[str, Any],
    declarations: list[tuple[str, str]],
) -> dict[str, dict[str, Any]]:
    """Return markerless key values proven owned by this document's stamps.

    Some hosts re-serialize MCP entries and remove ``_daecore_owned``. The
    setup content hash is the remaining ownership proof. This reconstructs
    the exact declaration set, verifies the current projection against that
    stamp, and only then returns structural values suitable for
    ``remove-by-key``. Missing, partial, stale, or foreign state returns an
    empty mapping and therefore preserves the key.
    """
    patches: list[dict[str, Any]] = []
    markerless: dict[str, dict[str, Any]] = {}
    for pointer, sentinel in declarations:
        current = _peek_pointer_value(doc, pointer)
        if not isinstance(current, dict):
            continue
        if SENTINEL_KEY in current and current[SENTINEL_KEY] != sentinel:
            continue
        declared = copy.deepcopy(current)
        declared[SENTINEL_KEY] = sentinel
        patches.append({
            'op': 'upsert-by-key',
            'path': pointer,
            'sentinel': sentinel,
            'value': declared,
        })
        if SENTINEL_KEY not in current:
            markerless[pointer] = declared

    if not markerless:
        return {}
    patches.extend({'op': 'upsert-string', 'sentinel': sentinel, **row}
                   for sentinel, row in _string_records(doc).items())
    if not _ownership_hash_matches(doc, recorded_content_hash(doc, patches)):
        return {}
    return markerless


def _ownership_hash_matches(doc: dict[str, Any], content_hash: str | None) -> bool:
    """Require complete comparable stamps before claiming markerless content."""
    return (
        doc.get(SETUP_HASH_BASIS_KEY) == SETUP_HASH_BASIS
        and isinstance(doc.get(SETUP_VERSION_KEY), str)
        and isinstance(doc.get(SETUP_TEMPLATE_HASH_KEY), str)
        and isinstance(content_hash, str)
        and doc.get(SETUP_CONTENT_HASH_KEY) == content_hash
    )


def _parse_patch_template(template: str) -> list[dict[str, Any]]:
    """Parse and validate one JSON patch template through the shared path."""
    try:
        patch_doc = json.loads(template)
    except json.JSONDecodeError as exc:
        raise SetupError(f'Patch template is not valid JSON: {exc.msg}') from exc
    if not isinstance(patch_doc, dict):
        raise SetupError('Patch template must be a JSON object at root.')
    patches = patch_doc.get('patches')
    if not isinstance(patches, list):
        raise SetupError('Patch template is missing a top-level `patches` array.')
    return patches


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
