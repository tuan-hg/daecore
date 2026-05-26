"""Auto-derivation of a hierarchical zone string from code anchors.

Used by the multi-axis memory schema when code anchors are available.
"""
from __future__ import annotations

import os.path
from collections.abc import Sequence

from daecore.memory.coordinates import CodeAnchor

_STRIPPED_SEGMENTS = {'src', 'app', 'apps', 'lib', 'pkg'}


def _path_to_zone_segments(path: str) -> list[str]:
    """Convert a file path to dotted-zone segments (extension + intermediate dirs stripped)."""
    norm = path.replace('\\', '/').removeprefix('./')
    parts = [p for p in norm.split('/') if p]
    if parts:
        parts[-1] = os.path.splitext(parts[-1])[0]
    return [p for p in parts if p not in _STRIPPED_SEGMENTS]


def derive_zone(code_anchors: Sequence[CodeAnchor]) -> str:
    """Return a single dotted zone string derived from a list of code anchors.

    - Empty list → `'unanchored'`.
    - All anchors share a common prefix → return the common prefix as dotted zone.
    - No shared root → fall back to the first anchor's full dotted zone.
    """
    if not code_anchors:
        return 'unanchored'
    segs_per = [_path_to_zone_segments(a.file_path_pattern) for a in code_anchors]
    common: list[str] = []
    for tup in zip(*segs_per, strict=False):
        if all(s == tup[0] for s in tup):
            common.append(tup[0])
        else:
            break
    if common:
        return '.'.join(common)
    return '.'.join(segs_per[0]) or 'unanchored'


__all__ = ['derive_zone']
