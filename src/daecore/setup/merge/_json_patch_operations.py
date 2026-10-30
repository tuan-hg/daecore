"""Apply declared in-memory JSON changes while preserving unowned peers."""
from __future__ import annotations

from typing import Any

from ._json_patch_identity import (
    find_by_sentinel,
    find_legacy_equivalent_entries,
    hook_group_identity,
    is_unmarked_equivalent,
    without_sentinel,
)
from ._json_patch_ownership import string_records
from ._json_patch_values import MISSING, SENTINEL_KEY, SETUP_STRINGS_KEY, VALID_OPS, resolve_pointer
from .types import SetupError


def apply_document_patches(
    doc: dict[str, Any],
    patches: list[dict[str, Any]],
) -> None:
    for patch in patches:
        apply_patch(doc, patch)
    converge_owned_array_order(doc, patches)


def apply_patch(doc: dict[str, Any], patch: dict[str, Any]) -> None:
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
        upsert_string(doc, pointer, sentinel, patch.get('value'))
    elif op in ('upsert-by-key', 'remove-by-key'):
        apply_key_op(doc, op, pointer, sentinel, patch)
    elif op == 'ensure-value':
        ensure_value(doc, pointer, patch)
    else:
        apply_array_op(doc, op, pointer, sentinel, patch)


def upsert_string(doc, pointer, sentinel, value) -> None:
    if not isinstance(value, str) or not value:
        raise SetupError('An owned instruction reference must be a non-empty string.')
    parent, leaf = resolve_pointer(doc, pointer, create_missing=True)
    array = parent.setdefault(leaf, [])
    if not isinstance(array, list) or not all(isinstance(item, str) for item in array):
        raise SetupError(f'JSON pointer {pointer} must be an array of strings.')
    records = string_records(doc)
    row = {'path': pointer, 'value': value}
    if value not in array:
        array.append(value)
    elif records.get(sentinel) != row:
        return  # The user already listed it; without a receipt, removal keeps it.
    records[sentinel] = row
    doc[SETUP_STRINGS_KEY] = records


def ensure_value(doc, pointer, patch) -> None:
    parent, leaf = resolve_pointer(doc, pointer, create_missing=True)
    expected = patch.get('value')
    if leaf not in parent:
        parent[leaf] = expected
    elif type(parent[leaf]) is not type(expected) or parent[leaf] != expected:
        raise SetupError(
            f'JSON pointer {pointer} must equal {expected!r}; '
            f'found {parent[leaf]!r}.'
        )


def apply_array_op(doc, op, pointer, sentinel, patch) -> None:
    if op == 'remove-by-sentinel':
        try:
            parent, leaf = resolve_pointer(doc, pointer, create_missing=False)
        except SetupError:
            return  # An absent/unreachable owned array cannot be removed.
        if parent.get(leaf) is None:
            return
    else:
        parent, leaf = resolve_pointer(doc, pointer, create_missing=True)
    array = parent.get(leaf, MISSING)
    if array is MISSING or array is None:
        array = []
        parent[leaf] = array
    if not isinstance(array, list):
        raise SetupError(f'JSON pointer {pointer} does not resolve to an array.')
    if op == 'upsert-by-sentinel':
        value = owned_patch_value(patch, op, sentinel)
        upsert_array_entry(array, sentinel, value)
    else:
        remove_array_entry(array, sentinel, patch)


def owned_patch_value(patch, op, sentinel) -> dict[str, Any]:
    value = patch.get('value')
    if not isinstance(value, dict):
        raise SetupError(f'{op} requires a dict value; got {type(value).__name__}.')
    if value.get(SENTINEL_KEY) != sentinel:
        raise SetupError(
            f'Patch value sentinel mismatch: value carries '
            f'{value.get(SENTINEL_KEY)!r}, patch declares {sentinel!r}.'
        )
    return value


def upsert_array_entry(array, sentinel, value) -> None:
    existing_idx = find_by_sentinel(array, sentinel)
    if existing_idx is None:
        legacy_matches, canonical = find_legacy_equivalent_entries(array, value)
        if canonical and legacy_matches:
            array[legacy_matches[0]] = value
            for idx in reversed(legacy_matches[1:]):
                del array[idx]
        elif len(legacy_matches) == 1:
            array[legacy_matches[0]] = value
        else:
            array.append(value)
    else:
        existing_idx = remove_duplicate_sentinel_entries(
            array,
            sentinel,
            keep_idx=existing_idx,
        )
        array[existing_idx] = value
        remove_legacy_equivalent_entries(array, value, keep_idx=existing_idx)


def remove_array_entry(array, sentinel, patch) -> None:
    existing_idx = find_by_sentinel(array, sentinel)
    if existing_idx is not None:
        array.pop(existing_idx)
    else:
        value = patch.get('value')
        if isinstance(value, dict):
            matches, canonical = find_legacy_equivalent_entries(
                array, value,
            )
            if canonical:
                for idx in reversed(matches):
                    array.pop(idx)
            elif len(matches) == 1:
                array.pop(matches[0])


def apply_key_op(doc, op, pointer, sentinel, patch) -> None:
    """Object-key upsert/remove for paths like `/mcpServers/daecore`.

    The leaf is a dict KEY, not an array slot. Sentinel still travels
    inside the value's `_daecore_owned` field so `template_owned_projection`
    picks it up for drift hashing. On upsert, the leaf key is set after
    ``plan`` has refused any unproven unmarked collision. On
    remove, the leaf key is dropped only when it carries the expected
    sentinel or exactly matches a structurally proven markerless value
    supplied by the caller — never by name alone.
    """
    if op == 'remove-by-key':
        try:
            parent, leaf = resolve_pointer(doc, pointer, create_missing=False)
        except SetupError:
            return  # An absent/unreachable owned key cannot be removed.
    else:
        parent, leaf = resolve_pointer(doc, pointer, create_missing=True)
    existing_value = parent.get(leaf)
    if op == 'upsert-by-key':
        value = owned_patch_value(patch, op, sentinel)
        upsert_key(parent, leaf, pointer, sentinel, existing_value, value)
    else:
        remove_key(parent, leaf, sentinel, existing_value, patch.get('value'))


def upsert_key(parent, leaf, pointer, sentinel, existing_value, value) -> None:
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


def remove_key(parent, leaf, sentinel, existing_value, removal_value) -> None:
    if (
        isinstance(existing_value, dict)
        and existing_value.get(SENTINEL_KEY) == sentinel
    ):
        del parent[leaf]
    elif (
        isinstance(existing_value, dict)
        and SENTINEL_KEY not in existing_value
        and isinstance(removal_value, dict)
        and existing_value == without_sentinel(removal_value)
    ):
        del parent[leaf]


def converge_owned_array_order(doc, patches) -> None:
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
        parent, leaf = resolve_pointer(doc, pointer, create_missing=False)
        array = parent.get(leaf)
        if isinstance(array, list):
            order_owned_slots(array, desired)


def order_owned_slots(array, desired) -> None:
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


def remove_duplicate_sentinel_entries(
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


def remove_legacy_equivalent_entries(
    array: list[Any],
    value: dict[str, Any],
    *,
    keep_idx: int,
) -> None:
    """Drop pre-sentinel entries that are legacy forms of `value`.

    Same identity predicate as `find_legacy_equivalent_entries` (`matcher`
    intentionally excluded — see there): a sentinel-less peer at the same
    Daecore-owned script path is a stale registration and is swept alongside
    the entry `apply` just wrote at `keep_idx`.
    """
    comparable = without_sentinel(value)
    value_identity = hook_group_identity(comparable)
    for idx in range(len(array) - 1, -1, -1):
        if idx == keep_idx:
            continue
        item = array[idx]
        if is_unmarked_equivalent(item, comparable, value_identity):
            array.pop(idx)
