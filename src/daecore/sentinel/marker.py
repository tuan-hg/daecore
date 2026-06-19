"""Marker-line parser/renderer for sentinel-owned blocks.

Marker shape from the setup marker contract:

    v{VERSION} sha:{TEMPLATE_HASH} content_hash:{INSTALLED_HASH}

Three fields:

- ``VERSION`` — Daecore package version that wrote the file.
- ``TEMPLATE_HASH`` — SHA-256/8 of the template text as it shipped.
- ``INSTALLED_HASH`` — SHA-256/8 of the rendered between-markers text
  at install time. Used by ``--refresh-templates`` to detect user customisation:
  current-on-disk hash != this means the user edited the section
  since install.

Wire format varies by host (HTML comment, JSON key, TOML comment);
the wrapping is each engine's concern. This module parses the raw
marker string and emits the canonical inner form.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_MARKER_PATTERN = re.compile(
    r'v(?P<version>[^\s]+)\s+sha:(?P<template_hash>[0-9a-f]+)'
    r'(?:\s+content_hash:(?P<installed_hash>[0-9a-f]+))?'
)


@dataclass(frozen=True)
class VersionMarker:
    """Parsed marker components.

    ``installed_hash`` is optional because the JSON variant (extra key
    on a settings file) sometimes omits it when content-hashing
    structured data isn't meaningful.
    """

    version: str
    template_hash: str
    installed_hash: str | None = None

    def matches_template(self, template_hash: str) -> bool:
        """``True`` when the marker records the same template revision."""
        return self.template_hash == template_hash


def parse_marker(text: str) -> VersionMarker | None:
    """Extract the first marker in ``text``, or ``None`` if absent.

    Tolerates surrounding comment syntax (HTML, TOML, etc.) — the
    regex only anchors on ``v<version> sha:...``, ignoring wrappers.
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
