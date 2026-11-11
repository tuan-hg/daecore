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

LINK_KINDS = get_args(LinkKind)
DEFAULT_LINK_KINDS = LINK_KINDS[:4]
LINK_DIRECTIONS = get_args(LinkDirection)
CITATION_STATUSES = get_args(CitationStatus)
LINK_RESOLUTIONS = get_args(LinkResolution)
SUPPORT_PRIORITY = get_args(LinkProblem)
