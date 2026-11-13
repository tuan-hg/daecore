"""Shared public names for graph relations and citation conditions.

Stored parsers and status caches retain their own representations. Readers
translate those once before exposing this vocabulary to tools and filters.
"""
from typing import Literal, get_args

LinkKind = Literal['cites', 'points_to', 'mentions', 'replaces', 'contains', 'next']
LinkSide = Literal['out', 'in']
LinkDirection = Literal[*get_args(LinkSide), 'both']
CitationStatus = Literal['current', 'changed', 'gone', 'moved', 'pending', 'unresolved']
# What a written link reaches for its reader: something Daecore holds, nothing visible here, several
# things at once, or something outside Daecore such as a web address.
LinkResolution = Literal['held', 'unresolved', 'ambiguous', 'outside']
LinkProblem = Literal['gone', 'changed', 'unresolved', 'moved']
# The text a link is written in: a memory's body, one of its notes, or a whole document's file. A
# replaces link is written nowhere and has no owner.
LinkOwner = Literal['body', 'note', 'document']

LINK_KINDS = get_args(LinkKind)
DEFAULT_LINK_KINDS = LINK_KINDS[:4]
# The kinds a written link has: one a text spells out, as against a citation or a replacement.
WRITTEN_KINDS: tuple[LinkKind, ...] = ('points_to', 'mentions')
LINK_DIRECTIONS = get_args(LinkDirection)
CITATION_STATUSES = get_args(CitationStatus)
LINK_RESOLUTIONS = get_args(LinkResolution)
LINK_OWNERS = get_args(LinkOwner)
SUPPORT_PRIORITY = get_args(LinkProblem)


def public_owner(owner: str | None) -> tuple[LinkOwner, str | None]:
    """The public owner of a link whose text a reader stored as ``owner``, and the note's id when a note
    writes it.

    Readers store a memory's body as ``body``, a note by its id, and a document's file as ``document``
    or leave it unnamed.
    """
    if owner is None or owner == 'document':
        return 'document', None
    if owner == 'body':
        return 'body', None
    return 'note', owner


def owner_fields(owner: str | None) -> dict[str, str]:
    """A reply's fields for the owner a reader stored as ``owner``: ``owner``, and ``note_id`` for a note."""
    word, note = public_owner(owner)
    return {'owner': word} if note is None else {'owner': word, 'note_id': note}
