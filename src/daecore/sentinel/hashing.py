"""Canonical content hashing for sentinel-owned blocks.

Every consumer of the ``_daecore_owned`` sentinel surface (setup
engines, doctor checks, future write-gate primitives) hashes content
through this module. Centralising the truncation length here prevents
each consumer from picking its own and producing mismatched marker
strings on the same content.

``compute_content_hash`` is the canonical name. ``hash_content`` is
kept as a deprecation alias so the setup/merge engines that already
imported it stay working while their import paths migrate.
"""
from __future__ import annotations

import hashlib

HASH_PREFIX_LEN = 8
"""SHA-256 truncated to 8 hex chars — collision-resistant enough for marker compare."""


def compute_content_hash(content: str) -> str:
    """SHA-256 of ``content``, truncated to :data:`HASH_PREFIX_LEN` hex chars.

    Used for both template-shipped hashes and installed-content hashes.
    Content is encoded UTF-8 before hashing so cross-platform line-ending
    differences carry through — call :func:`normalise_newlines` first
    when a stable hash across OSes is required.
    """
    digest = hashlib.sha256(content.encode('utf-8')).hexdigest()
    return digest[:HASH_PREFIX_LEN]


def normalise_newlines(text: str) -> str:
    """Force ``\\n`` line endings so hashes match across OSes.

    Engines that hash between-markers content MUST normalise first;
    a CRLF checkout on Windows would otherwise compute a different
    installed-content hash than the same content on POSIX, triggering
    spurious "customised" detection on ``--refresh-templates``.
    """
    return text.replace('\r\n', '\n').replace('\r', '\n')


# Deprecation alias for callers still on the old name. The setup/merge
# engines reach for ``hash_content`` historically; this keeps them
# working through the migration window.
hash_content = compute_content_hash
