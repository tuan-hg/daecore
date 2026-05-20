"""Compatibility shim — canonical implementation lives in :mod:`daecore.sentinel`.

The names below re-export from the new top-level sentinel package so
existing merge-engine imports continue to resolve while call sites
migrate. New code should import from ``daecore.sentinel`` directly.

Original module docstring preserved below for context.

Marker shape (§8 of the design pin):

    v{VERSION} sha:{TEMPLATE_HASH} content_hash:{INSTALLED_HASH}

Three fields:

- `VERSION`        — Daecore package version that wrote the file.
- `TEMPLATE_HASH`  — SHA-256/8 of the template text as it shipped.
- `INSTALLED_HASH` — SHA-256/8 of the rendered between-markers text
                     at install time. Used by `--upgrade` to detect
                     user customisation: current-on-disk hash != this
                     means the user edited the section since install.

Wire format varies by host (HTML comment, JSON key, TOML comment);
the wrapping is each engine's concern. This module parses the raw
marker string.
"""
from __future__ import annotations

# Re-export the canonical surface so callers importing from this path
# transparently see the daecore.sentinel implementations. The local
# definitions below remain for now as belt-and-suspenders; the next
# pass deletes them once every engine is verified on the sentinel
# imports.
from daecore.sentinel.hashing import (  # noqa: F401
    HASH_PREFIX_LEN as _SENTINEL_HASH_PREFIX_LEN,
    compute_content_hash as _sentinel_compute_content_hash,
    normalise_newlines as _sentinel_normalise_newlines,
)
from daecore.sentinel.marker import (  # noqa: F401
    VersionMarker as _SentinelVersionMarker,
    parse_marker as _sentinel_parse_marker,
    render_marker as _sentinel_render_marker,
)

import hashlib
import re
from dataclasses import dataclass

HASH_PREFIX_LEN = 8
"""SHA-256 truncated to 8 hex chars — collision-resistant enough for marker compare."""

_MARKER_PATTERN = re.compile(
    r'v(?P<version>[^\s]+)\s+sha:(?P<template_hash>[0-9a-f]+)'
    r'(?:\s+content_hash:(?P<installed_hash>[0-9a-f]+))?'
)


@dataclass(frozen=True)
class VersionMarker:
    """Parsed marker components.

    `installed_hash` is optional because the JSON variant (extra key
    on a settings file) sometimes omits it when content-hashing
    structured data isn't meaningful.
    """

    version: str
    template_hash: str
    installed_hash: str | None = None

    def matches_template(self, template_hash: str) -> bool:
        """`True` when the marker records the same template revision."""
        return self.template_hash == template_hash


def parse_marker(text: str) -> VersionMarker | None:
    """Extract the first marker in `text`, or `None` if absent.

    Tolerates surrounding comment syntax (HTML, TOML, etc.) — the
    regex only anchors on `v<version> sha:...`, ignoring wrappers.
    """
    match = _MARKER_PATTERN.search(text)
    if not match:
        return None
    return VersionMarker(
        version=match.group('version'),
        template_hash=match.group('template_hash'),
        installed_hash=match.group('installed_hash'),
    )


def render_marker(
    version: str,
    template_hash: str,
    installed_hash: str | None = None,
) -> str:
    """Render the inner marker string. Engines wrap in their own comment syntax."""
    base = f'v{version} sha:{template_hash}'
    if installed_hash is None:
        return base
    return f'{base} content_hash:{installed_hash}'


def hash_content(content: str) -> str:
    """SHA-256 of `content`, truncated to `HASH_PREFIX_LEN` hex chars.

    Used for both template-shipped hashes and installed-content hashes.
    Content is encoded UTF-8 before hashing so cross-platform line-ending
    differences carry through — engines normalise newlines BEFORE
    hashing where stable hashes are required (markdown / MDC).
    """
    digest = hashlib.sha256(content.encode('utf-8')).hexdigest()
    return digest[:HASH_PREFIX_LEN]


def normalise_newlines(text: str) -> str:
    """Force `\\n` line endings so hashes match across OSes.

    Engines that hash between-markers content MUST normalise first;
    a CRLF checkout on Windows would otherwise compute a different
    `INSTALLED_HASH` than the same content on POSIX, triggering
    spurious "customised" detection on `--upgrade`.
    """
    return text.replace('\r\n', '\n').replace('\r', '\n')
