"""JSON patch vocabulary, pointers, template parsing and stable rendering."""
from __future__ import annotations

import json
from typing import Any

from .types import SetupError

SENTINEL_KEY = '_daecore_owned'
SETUP_VERSION_KEY = '_daecore_setup_version'
SETUP_TEMPLATE_HASH_KEY = '_daecore_setup_template_hash'
SETUP_CONTENT_HASH_KEY = '_daecore_setup_content_hash'
SETUP_HASH_BASIS_KEY = '_daecore_setup_hash_basis'
SETUP_HASH_BASIS = 2
SETUP_STRINGS_KEY = '_daecore_setup_strings'
MISSING = object()
VALID_OPS = frozenset({
    'upsert-by-sentinel',
    'remove-by-sentinel',
    'upsert-by-key',
    'remove-by-key',
    'ensure-value',
    'upsert-string',
})


def resolve_pointer(
    doc: dict[str, Any],
    pointer: str,
    *,
    create_missing: bool,
) -> tuple[dict[str, Any], str]:
    """Walk a JSON pointer to its leaf key, returning `(parent_dict, leaf_key)`.

    With `create_missing=True`, intermediate keys are created as empty
    dicts so an empty settings.json can absorb deep paths in one shot.
    """
    parts = [unescape_pointer(p) for p in pointer.split('/')[1:]]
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


def unescape_pointer(token: str) -> str:
    """Decode RFC 6901 escapes: `~1` → `/`, `~0` → `~` (in that order)."""
    return token.replace('~1', '/').replace('~0', '~')


def peek_pointer_value(doc: dict[str, Any], pointer: str) -> Any:
    """Resolve a JSON pointer without mutation; ``MISSING`` when absent."""
    current: Any = doc
    for part in [unescape_pointer(p) for p in pointer.split('/')[1:]]:
        if not isinstance(current, dict) or part not in current:
            return MISSING
        current = current[part]
    return current


def parse_patch_template(template: str) -> list[dict[str, Any]]:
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


def canonical_json(data: Any, *, indent: int | None = None) -> str:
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
