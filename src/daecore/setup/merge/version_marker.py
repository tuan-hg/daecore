"""Compatibility shim — canonical implementation lives in :mod:`daecore.sentinel`.

The names below re-export from the new top-level sentinel package so
existing merge-engine imports continue to resolve while call sites
migrate. New code should import from ``daecore.sentinel`` directly.

Original module docstring preserved below for context.

Marker shape from the setup marker contract:

    v{VERSION} sha:{TEMPLATE_HASH} content_hash:{INSTALLED_HASH}

Three fields:

- `VERSION`        — Daecore package version that wrote the file.
- `TEMPLATE_HASH`  — SHA-256/8 of the template text as it shipped.
- `INSTALLED_HASH` — SHA-256/8 of the rendered between-markers text
                     at install time. Used by `--refresh-templates` to detect
                     user customisation: current-on-disk hash != this
                     means the user edited the section since install.

Wire format varies by host (HTML comment, JSON key, TOML comment);
the wrapping is each engine's concern. This module parses the raw
marker string.
"""
from __future__ import annotations

from daecore.sentinel.hashing import (
    HASH_PREFIX_LEN,
    compute_content_hash,
    hash_content,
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
    'hash_content',
    'normalise_newlines',
    'parse_marker',
    'render_marker',
]
