"""Typed sentinel ownership records and breach classifications."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Self

_KEY_RE = re.compile(r'^[A-Za-z0-9_./-]+$')


class SentinelError(ValueError):
    """Raised when sentinel data cannot be rendered safely."""


@dataclass(frozen=True)
class SentinelKey:
    """Canonical ownership key.

    New code may construct slash-form keys directly
    (``namespace/name``). Existing setup templates use dotted keys
    (``claude.hooks.session-start-banner``), so parsed keys retain their
    separator for byte-stable rendering while equality still compares
    the semantic ``namespace`` + ``name`` pair.
    """

    namespace: str
    name: str
    separator: str = field(default='/', compare=False)

    def __str__(self) -> str:
        return f'{self.namespace}{self.separator}{self.name}'

    @classmethod
    def parse(cls, raw: str) -> Self | None:
        """Parse a strict sentinel key, returning ``None`` on malformed input."""
        if not raw or '@' in raw or not _KEY_RE.fullmatch(raw):
            return None
        if '/' in raw:
            if raw.count('/') != 1:
                return None
            namespace, name = raw.split('/', 1)
            separator = '/'
        elif '.' in raw:
            namespace, name = raw.rsplit('.', 1)
            separator = '.'
        else:
            return None
        if not namespace or not name:
            return None
        return cls(namespace=namespace, name=name, separator=separator)


class BreachKind(Enum):
    """Exhaustive sentinel breach kinds used by verification consumers."""

    OWNERSHIP_WITHOUT_MARKER = 'ownership_without_marker'
    MARKER_WITHOUT_OWNERSHIP = 'marker_without_ownership'
    UNKNOWN_KEY = 'unknown_key'
    VERSION_DRIFT = 'version_drift'
    VERSION_FROM_FUTURE = 'version_from_future'
    CONTENT_HASH_MISMATCH = 'content_hash_mismatch'
    MARKER_PARSE_FAILED = 'marker_parse_failed'


@dataclass(frozen=True)
class OwnedBlock:
    """Parsed Daecore-owned content block."""

    key: SentinelKey
    version: str
    content: str
    content_hash: str | None = None
    raw_bytes_range: tuple[int, int] | None = None


@dataclass(frozen=True)
class BreachReport:
    """Typed explanation of a sentinel invariant breach."""

    key: SentinelKey | None
    breach_kind: BreachKind
    observed: str | None
    expected: str | None
    remediation_hint: str
