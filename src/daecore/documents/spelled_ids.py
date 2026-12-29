"""The memory IDs a text spells, in every form a written link can decode to."""
from __future__ import annotations

import html
import re
from urllib.parse import unquote

from daecore.evidence_identity import CANONICAL_BODY_LENGTH, MINIMUM_LOOKUP_LENGTH, EvidenceKind

MEMORY_SPELLING = f'{EvidenceKind.MEMORY.value}_'

# A memory ID as text can spell it once decoded: the namespace, then the shortest lookup up to a full id.
_SPELLED_ID = re.compile(rf'{MEMORY_SPELLING}[0-9a-f]{{{MINIMUM_LOOKUP_LENGTH},{CANONICAL_BODY_LENGTH}}}')


def decoded_text(text: str) -> str:
    """Text with every decoding the link parser can apply to a written ID.

    Link destinations resolve HTML entities and backslash escapes, then percent
    escapes; mentions match the text as written. Any memory ID the parser reads
    therefore appears in this view, so text whose view lacks an ID's shortest
    spelling cannot name that ID and needs no parse.
    """
    if '&' in text:
        text = html.unescape(text)
    if '%' in text:
        text = unquote(text)
    return text.replace('\\', '')


def spelled_memory_ids(text: str) -> set[str]:
    """Each memory ID the decoded text spells, found in one linear pass.

    Every ID the link parser reads there starts one of these spellings, so a
    reader finds the text by an ID's first digits and parses only that text
    to decide what it names.
    """
    return {match.group() for match in _SPELLED_ID.finditer(decoded_text(text))}


def shortest_spelling(target_id: str) -> str:
    """The shortest text that can name ``target_id``, which every spelling of it starts with."""
    prefix, _, body = target_id.partition('_')
    return f'{prefix}_{body[:MINIMUM_LOOKUP_LENGTH]}'


__all__ = ['MEMORY_SPELLING', 'decoded_text', 'shortest_spelling', 'spelled_memory_ids']
