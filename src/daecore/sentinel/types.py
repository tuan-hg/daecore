"""Typed sentinel ownership keys."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Self

_KEY_RE = re.compile(r'^[A-Za-z0-9_./-]+$')


@dataclass(frozen=True)
class SentinelKey:
    """Canonical ownership key.

    New code may construct slash-form keys directly
    (``namespace/name``). Existing setup templates use dotted keys
    (``cursor.hooks.continuity``), so parsed keys retain their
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
