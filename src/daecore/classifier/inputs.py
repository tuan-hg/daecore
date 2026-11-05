"""What the facet classifier reads, defined once.

Every route that classifies content takes its text from here, so a memory or a
corpus section yields the same input however it is reached: a memory's stored
body exactly as saved, and a section's logical fragments joined in part order.
The memory, retrieval and classifier packages all build on these rules, so this
leaf imports no Daecore code.
"""
from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping


def input_digest(text: str) -> bytes:
    """The 32-byte SHA-256 of an input's exact UTF-8 bytes.

    Classification is a function of this text alone, so the digest identifies
    a result wherever the same text is read: a change to how inputs are built
    changes the text, and with it the digest.
    """
    return hashlib.sha256(text.encode('utf-8')).digest()


def memory_input(content: str | None) -> str:
    """The stored body exactly as saved.

    Memory identity normalizes newlines and a leading byte-order mark; the
    classifier reads the body itself, so this applies no normalization.
    """
    return content or ''


def section_input(fragments: Iterable[Mapping[str, object]]) -> str:
    """One logical section's text, from its fragments in the order given.

    `group_logical_sections` supplies the fragments in part order. Each
    distinct ``(section_path, content)`` pair contributes once, so an identical
    repeated record sharing the group is read a single time.
    """
    distinct = dict.fromkeys((fragment.get('section_path'), fragment.get('content') or '')
                             for fragment in fragments)
    return '\n\n'.join(str(content) for _section, content in distinct)


__all__ = ['input_digest', 'memory_input', 'section_input']
