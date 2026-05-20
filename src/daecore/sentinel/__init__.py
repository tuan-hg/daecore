"""Sentinel ownership primitives — cross-cutting drift surface.

``_daecore_owned: <key>@<version>`` ownership lines and the paired
marker/content-hash mechanism live here as a top-level package rather
than nested under :mod:`daecore.setup` because doctor (read-only
checks), setup engines (write path), and future write-gate consumers
all need the same shape.

Today this package re-exports the parser/renderer/hashing helpers from
:mod:`daecore.setup.merge.version_marker` so callers can begin
migrating to :mod:`daecore.sentinel` paths without touching the setup
engines that still own the source-of-truth implementations. A
follow-up pass will invert the dependency — engines will import from
this package instead.
"""
from daecore.sentinel.hashing import (
    HASH_PREFIX_LEN,
    compute_content_hash,
    normalise_newlines,
)
from daecore.sentinel.marker import (
    VersionMarker,
    parse_marker,
    render_marker,
)

__all__ = [
    'HASH_PREFIX_LEN',
    'VersionMarker',
    'compute_content_hash',
    'normalise_newlines',
    'parse_marker',
    'render_marker',
]
