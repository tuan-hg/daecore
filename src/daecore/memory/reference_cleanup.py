"""One authority for finding and removing durable owned-memory references."""
from __future__ import annotations

import re
from typing import Any

OWNED_REFERENCE_TOKEN = re.compile(
    r'(?<![A-Za-z0-9_])mem_[0-9a-f]{64}(?![0-9a-f])'
)
DROP_REFERENCE_VALUE = object()
ERASED_REFERENCE_TEXT = '[erased-memory-reference]'


def owned_references(value: Any) -> set[str]:
    """Collect owned-memory references from structured payload data."""

    found: set[str] = set()
    if isinstance(value, str):
        found.update(OWNED_REFERENCE_TOKEN.findall(value))
    elif isinstance(value, dict):
        for child in value.values():
            found.update(owned_references(child))
    elif isinstance(value, list | tuple | set):
        for child in value:
            found.update(owned_references(child))
    return found


def scrub_owned_references(value: Any, erased: set[str]) -> tuple[Any, bool]:
    """Remove exact structured refs and redact refs embedded in reason text."""

    if isinstance(value, str):
        if value in erased:
            return DROP_REFERENCE_VALUE, True
        changed = False

        def _replace(match: re.Match[str]) -> str:
            nonlocal changed
            if match.group(0) in erased:
                changed = True
                return ERASED_REFERENCE_TEXT
            return match.group(0)

        return OWNED_REFERENCE_TOKEN.sub(_replace, value), changed
    if isinstance(value, list):
        out: list[Any] = []
        changed = False
        for child in value:
            rewritten, child_changed = scrub_owned_references(child, erased)
            changed = changed or child_changed
            if rewritten is not DROP_REFERENCE_VALUE:
                out.append(rewritten)
        return out, changed
    if isinstance(value, tuple):
        rewritten, changed = scrub_owned_references(list(value), erased)
        return tuple(rewritten), changed
    if isinstance(value, dict):
        out: dict[Any, Any] = {}
        changed = False
        for key, child in value.items():
            rewritten, child_changed = scrub_owned_references(child, erased)
            changed = changed or child_changed
            if rewritten is not DROP_REFERENCE_VALUE:
                out[key] = rewritten
        return out, changed
    return value, False


def owned_record_references(payload: dict[str, Any]) -> set[str]:
    """Collect durable references without treating the memory body as a link."""

    structural = dict(payload)
    for field in ('id', 'incarnation_id', 'content'):
        structural.pop(field, None)
    return owned_references(structural)


def scrub_record_references(
    payload: dict[str, Any],
    erased: set[str],
) -> tuple[dict[str, Any], bool]:
    """Scrub structural and annotation refs while preserving the memory body."""

    structural = dict(payload)
    preserved = {
        field: structural.pop(field)
        for field in ('id', 'incarnation_id', 'content')
        if field in structural
    }
    rewritten, changed = scrub_owned_references(structural, erased)
    if not isinstance(rewritten, dict):
        return dict(payload), False
    rewritten.update(preserved)
    return rewritten, changed


__all__ = [
    'DROP_REFERENCE_VALUE',
    'ERASED_REFERENCE_TEXT',
    'OWNED_REFERENCE_TOKEN',
    'owned_record_references',
    'owned_references',
    'scrub_record_references',
    'scrub_owned_references',
]
