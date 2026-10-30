"""Retire owned entries and prove the exact template-owned document projection."""
from __future__ import annotations

import copy
from typing import Any

from daecore.sentinel.hashing import compute_content_hash

from ._json_patch_identity import hook_group_identity, strip_owned_sentinels, without_sentinel
from ._json_patch_values import (
    MISSING,
    SENTINEL_KEY,
    SETUP_CONTENT_HASH_KEY,
    SETUP_HASH_BASIS,
    SETUP_HASH_BASIS_KEY,
    SETUP_STRINGS_KEY,
    SETUP_TEMPLATE_HASH_KEY,
    SETUP_VERSION_KEY,
    canonical_json,
    peek_pointer_value,
    unescape_pointer,
)
from .types import SetupError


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
        pointer = tuple(unescape_pointer(part) for part in patch['path'].split('/')[1:])
        declarations = keys if op == 'upsert-by-key' else arrays
        declarations.add((pointer, patch['sentinel']))

    retired: list[dict[str, Any]] = prune_owned_strings(doc, patches)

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


def string_records(doc):
    records = doc.get(SETUP_STRINGS_KEY, {})
    if not isinstance(records, dict):
        raise SetupError('Daecore instruction-reference ownership metadata is malformed.')
    for sentinel, row in records.items():
        if (not isinstance(sentinel, str) or not sentinel or not isinstance(row, dict)
                or set(row) != {'path', 'value'} or not isinstance(row['path'], str)
                or not row['path'].startswith('/') or not isinstance(row['value'], str)):
            raise SetupError('Daecore instruction-reference ownership metadata is malformed.')
    return records


def prune_owned_strings(doc, patches):
    """A receipt owns one exact string, never its surrounding user list."""
    records = string_records(doc)
    desired = {patch['sentinel']: {'path': patch['path'], 'value': patch['value']}
               for patch in patches if patch.get('op') == 'upsert-string'}
    retired = []
    for sentinel, row in list(records.items()):
        if desired.get(sentinel) == row:
            continue
        array = peek_pointer_value(doc, row['path'])
        if isinstance(array, list) and row['value'] in array:
            index = len(array) - 1 - array[::-1].index(row['value'])
            array.pop(index)
        retired.append({'op': 'upsert-string', 'sentinel': sentinel, **row})
        del records[sentinel]
    if not records:
        doc.pop(SETUP_STRINGS_KEY, None)
    return retired


def projection_with_repairable_nulls(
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
            and peek_pointer_value(doc, pointer) is None
            and pointer in expected
        ):
            comparable[pointer] = copy.deepcopy(expected[pointer])
    return comparable


def find_markerless_conflicts(
    doc: dict[str, Any],
    patches: list[dict[str, Any]],
    *,
    current_owned_hash: str | None,
) -> tuple[str, ...]:
    """Return same-name keys without a marker or a proving installed hash.

    Partial stamps cannot claim a differing markerless value. An exact
    sentinel-less template match remains adoptable without stamps.
    """
    ownership_proven = ownership_hash_matches(doc, current_owned_hash)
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
        conflicts.extend(path for path in alternatives if peek_pointer_value(doc, path) is not MISSING)
        current = peek_pointer_value(doc, pointer)
        if current is MISSING:
            continue
        if isinstance(current, dict) and SENTINEL_KEY in current:
            marker = current[SENTINEL_KEY]
            if isinstance(marker, str) and marker:
                continue  # Surviving desired ownership or a pruned predecessor.
            conflicts.append(pointer)
            continue  # A malformed marker never authorizes replacement.
        if isinstance(current, dict) and ownership_proven:
            continue
        if not isinstance(current, dict) or current != without_sentinel(expected):
            conflicts.append(pointer)
    return tuple(conflicts)


def template_owned_projection(doc, patches) -> dict[str, Any]:
    """The owned surface of `doc` as declared by the template's patches.

    Keyed by JSON pointer. Array pointers map to the ordered list of every
    entry the template's upserts own there — matched by surviving sentinel,
    by hook structural identity, or by raw structural equality against the
    template value, mirroring the adoption rules in `apply_patch`. Key
    pointers map to the leaf value when it is unowned or carries the
    declared sentinel. All collected values are sentinel-stripped, so the
    projection (and the content hash derived from it) is identical whether
    or not the host stripped the in-band markers. Distinct entry order and
    marked duplicates remain significant. Markerless duplicates at one
    canonical hook identity collapse because they are a repairable host
    serialization state that the next apply already converges to one entry.
    """
    array_upserts, key_upserts = projection_declarations(patches)
    projection: dict[str, Any] = {}
    project_strings(doc, patches, projection)
    for pointer, pointer_patches in array_upserts.items():
        array = peek_pointer_value(doc, pointer)
        if not isinstance(array, list):
            continue
        entries = _ArrayProjection(pointer_patches).collect(array)
        if entries:
            projection[pointer] = entries
    for patch in key_upserts:
        pointer = patch['path']
        value = peek_pointer_value(doc, pointer)
        if value is MISSING or not isinstance(value, dict):
            continue
        marker = value.get(SENTINEL_KEY)
        if marker is None or marker == patch.get('sentinel'):
            projection[pointer] = strip_owned_sentinels(value)
    return projection


def projection_declarations(patches):
    array_upserts: dict[str, list[dict[str, Any]]] = {}
    key_upserts: list[dict[str, Any]] = []
    for patch in patches:
        if not isinstance(patch, dict):
            continue
        op = patch.get('op')
        pointer = patch.get('path')
        sentinel = patch.get('sentinel')
        # Malformed patches are skipped here, not rejected: `apply_document_patches`
        # is the validator and raises the descriptive SetupError.
        if not isinstance(pointer, str) or not isinstance(sentinel, str):
            continue
        if op == 'upsert-by-sentinel' and isinstance(patch.get('value'), dict):
            array_upserts.setdefault(pointer, []).append(patch)
        elif op == 'upsert-by-key' and isinstance(patch.get('value'), dict):
            key_upserts.append(patch)
    return array_upserts, key_upserts


def project_strings(doc, patches, projection) -> None:
    for patch in patches:
        if patch.get('op') == 'upsert-string':
            array = peek_pointer_value(doc, patch['path'])
            records = string_records(doc)
            row = records.get(patch['sentinel'])
            projection['string:' + patch['sentinel']] = {
                'receipt': row,
                'present': isinstance(array, list) and patch['value'] in array,
            }


class _ArrayProjection:
    """Keep marked order and duplicates; collapse equivalent unmarked hooks."""

    def __init__(self, patches):
        self.sentinels = {patch['sentinel'] for patch in patches}
        self.identities: set[tuple[Any, ...]] = set()
        self.raw_values: list[dict[str, Any]] = []
        for patch in patches:
            comparable = without_sentinel(patch['value'])
            identity = hook_group_identity(comparable)
            if identity is not None:
                self.identities.add(identity)
            else:
                self.raw_values.append(comparable)

    def collect(self, array) -> list[Any]:
        owned_entries: list[Any] = []
        claimed_keys: set[tuple[Any, ...]] = set()
        for item in array:
            if not isinstance(item, dict):
                continue
            marker = item.get(SENTINEL_KEY)
            claim_key = self._claim_key(item)
            if marker is not None:
                if isinstance(marker, str) and marker in self.sentinels:
                    owned_entries.append(strip_owned_sentinels(item))
                    if claim_key is not None:
                        claimed_keys.add(claim_key)
                continue  # A foreign marker is never claimed.
            if claim_key is not None and claim_key not in claimed_keys:
                owned_entries.append(strip_owned_sentinels(item))
                claimed_keys.add(claim_key)
        return owned_entries

    def _claim_key(self, item) -> tuple[Any, ...] | None:
        identity = hook_group_identity(item)
        raw_index = next(
            (index for index, raw in enumerate(self.raw_values) if item == raw),
            None,
        )
        if identity is not None and identity in self.identities:
            return ('identity', *identity)
        if raw_index is not None:
            return ('raw', raw_index)
        return None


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
    projection = template_owned_projection(doc, patches)
    if not projection:
        return None
    return compute_content_hash(canonical_json(projection))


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
        current = peek_pointer_value(doc, pointer)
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
                   for sentinel, row in string_records(doc).items())
    if not ownership_hash_matches(doc, recorded_content_hash(doc, patches)):
        return {}
    return markerless


def ownership_hash_matches(doc: dict[str, Any], content_hash: str | None) -> bool:
    """Require complete comparable stamps before claiming markerless content."""
    return (
        doc.get(SETUP_HASH_BASIS_KEY) == SETUP_HASH_BASIS
        and isinstance(doc.get(SETUP_VERSION_KEY), str)
        and isinstance(doc.get(SETUP_TEMPLATE_HASH_KEY), str)
        and isinstance(content_hash, str)
        and doc.get(SETUP_CONTENT_HASH_KEY) == content_hash
    )
