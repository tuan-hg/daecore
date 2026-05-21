"""Sentinel ownership primitives — cross-cutting drift surface.

``_daecore_owned: <key>@<version>`` ownership lines and the paired
marker/content-hash mechanism live here as a top-level package rather
than nested under :mod:`daecore.setup` because doctor (read-only
checks), setup engines (write path), and future write-gate consumers
all need the same shape.

Comment-line ownership parsing belongs here. Structured ownership,
such as Cursor MDC YAML frontmatter or JSON ``_daecore_owned`` fields,
stays with the format-specific merge engine because those surfaces are
not comment lines.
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
from daecore.sentinel.ownership import parse_ownership_line, render_ownership_line
from daecore.sentinel.registry import SentinelRegistry, known_keys
from daecore.sentinel.types import (
    BreachKind,
    BreachReport,
    OwnedBlock,
    SentinelError,
    SentinelKey,
)
from daecore.sentinel.verify import (
    parse_owned_block,
    render_owned_block,
    verify_owned_block,
    verify_owned_text,
)

__all__ = [
    'BreachKind',
    'BreachReport',
    'HASH_PREFIX_LEN',
    'OwnedBlock',
    'SentinelError',
    'SentinelKey',
    'SentinelRegistry',
    'VersionMarker',
    'compute_content_hash',
    'known_keys',
    'normalise_newlines',
    'parse_owned_block',
    'parse_ownership_line',
    'parse_marker',
    'render_owned_block',
    'render_ownership_line',
    'render_marker',
    'verify_owned_block',
    'verify_owned_text',
]
