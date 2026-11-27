"""Heading occurrences and their extents in normalized document characters."""
from collections.abc import Sequence

from daecore.documents.model import Section
from daecore.documents.ranges import TextRange


def sections_from_headings(headings: Sequence[tuple[TextRange, str, int]], end: int) -> tuple[Section, ...]:
    """Close each heading at the next sibling or ancestor, preserving skipped levels."""
    parents = []
    subtree_ends = [end] * len(headings)
    ancestors = []
    for ordinal, (span, _title, level) in enumerate(headings):
        while ancestors and headings[ancestors[-1]][2] >= level:
            subtree_ends[ancestors.pop()] = span.start
        parents.append(ancestors[-1] if ancestors else None)
        ancestors.append(ordinal)
    return tuple(Section(span, title, level, parents[i],
                         headings[i + 1][0].start if i + 1 < len(headings) else end, subtree_ends[i])
                 for i, (span, title, level) in enumerate(headings))
