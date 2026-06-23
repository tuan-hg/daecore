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
          "op": "upsert-by-sentinel" | "remove-by-sentinel",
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
from pathlib import Path
from typing import Any

from daecore.sentinel.hashing import compute_content_hash

from .types import DetectionResult, MergeAction, MergePlan, SetupError

SENTINEL_KEY = '_daecore_owned'
SETUP_VERSION_KEY = '_daecore_setup_version'
SETUP_TEMPLATE_HASH_KEY = '_daecore_setup_template_hash'
SETUP_CONTENT_HASH_KEY = '_daecore_setup_content_hash'

VALID_OPS = frozenset({
    'upsert-by-sentinel',
    'remove-by-sentinel',
    'upsert-by-key',
    'remove-by-key',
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

        new_doc = copy.deepcopy(base)
        for patch in patches:
            self._apply_patch(new_doc, patch)

        new_doc[SETUP_VERSION_KEY] = version
        new_doc[SETUP_TEMPLATE_HASH_KEY] = template_hash
        owned_payload = _collect_owned_payload(new_doc)
        installed_hash = compute_content_hash(_canonical_json(owned_payload))
        new_doc[SETUP_CONTENT_HASH_KEY] = installed_hash

        new_text = _canonical_json(new_doc, indent=2) + '\n'
        existing_text = '' if existing is None else existing
        if existing_text and existing_text.rstrip() == new_text.rstrip():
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
            and current_owned_hash is not None
            and recorded_content_hash != current_owned_hash
            and recorded_template_hash == template_hash
        ):
            # Recorded content hash drifted from on-disk hash AND template
            # is unchanged — user edited Daecore-owned entries since install.
            action = MergeAction.CUSTOMIZED
            rationale = (
                'Daecore-owned settings.json entries have been edited since install. '
                'Run `daecore setup --refresh-templates` to resolve (prompts first).'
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
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + '.daecore-tmp')
        tmp.write_text(plan.payload, encoding='utf-8', newline='\n')
        tmp.replace(path)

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
                legacy_matches = _find_legacy_equivalent_entries(array, value)
                if len(legacy_matches) == 1:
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


def _find_legacy_equivalent_entries(array: list[Any], value: dict[str, Any]) -> list[int]:
    """Find pre-sentinel entries that are otherwise identical to `value`.

    Early setup builds wrote the same hook groups without `_daecore_owned`.
    A later sentinel-aware install should adopt exactly one such group
    instead of appending a duplicate. Multiple matching peers are left
    untouched because there is no safe way to infer which one is managed.
    """
    comparable = _without_sentinel(value)
    matches: list[int] = []
    for idx, item in enumerate(array):
        if (
            isinstance(item, dict)
            and SENTINEL_KEY not in item
            and _without_sentinel(item) == comparable
        ):
            matches.append(idx)
    return matches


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
    comparable = _without_sentinel(value)
    for idx in range(len(array) - 1, -1, -1):
        item = array[idx]
        if idx == keep_idx:
            continue
        if (
            isinstance(item, dict)
            and SENTINEL_KEY not in item
            and _without_sentinel(item) == comparable
        ):
            array.pop(idx)


def _without_sentinel(value: dict[str, Any]) -> dict[str, Any]:
    clone = copy.deepcopy(value)
    clone.pop(SENTINEL_KEY, None)
    return clone


def _collect_owned_payload(doc: dict[str, Any]) -> dict[str, Any]:
    """Walk the doc and collect every dict carrying a `_daecore_owned` key.

    The resulting nested view is hashed to detect customisation —
    structurally significant only for Daecore-owned entries, ignoring
    user-authored neighbours that shift around innocuously.
    """
    collected: dict[str, Any] = {}
    _walk_for_owned(doc, [], collected)
    return collected


def _walk_for_owned(node: Any, path: list[str], collected: dict[str, Any]) -> None:
    if isinstance(node, dict):
        if SENTINEL_KEY in node:
            collected['/'.join(path) or '/'] = node
            return  # Don't double-count nested owned entries; outer wins.
        for key, value in node.items():
            _walk_for_owned(value, path + [str(key)], collected)
    elif isinstance(node, list):
        for idx, value in enumerate(node):
            _walk_for_owned(value, path + [str(idx)], collected)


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
