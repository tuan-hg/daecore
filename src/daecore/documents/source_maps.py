"""A stored passage's source map: where the runs of its text lie in its document's text.

The map holds one entry per run, in passage order: ``[passage start, passage end, document start, document end]``
in characters, then a mark. ``'value'`` marks a run whose text is a decoded value. ``'generated'`` marks a line the
file's decoder wrote in place, such as a page heading or the line listing a page's links: it lies in the document,
so it places the passage, but it is not the passage's own words, and a quote never binds to it. Other generated
text, such as the frame, a repeated table header or a copied cell, has no entry.

The build writes the map and every reader reads it here. This leaf imports no Daecore code.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence

VALUE = 'value'
GENERATED = 'generated'


def checked(source_map: Iterable[Sequence[object]], *, passage_length: int | None = None,
            document_length: int | None = None) -> list[Sequence[object]]:
    """A source map's runs once every one fits: four whole numbers and at most a ``'value'`` or ``'generated'``
    mark, runs in passage order inside the passage and inside the document, and a run other than a decoded value as
    long in the document as in the passage. The first run that does not raises ``ValueError``; a length not given
    is not checked."""
    runs = list(source_map)
    at = 0
    for run in runs:
        if (not isinstance(run, (list, tuple)) or len(run) not in (4, 5)
                or (len(run) == 5 and run[4] not in (VALUE, GENERATED)) or not all(type(n) is int for n in run[:4])):
            raise ValueError('a source map run is out of form')
        start, end, document_start, document_end = run[:4]
        if not at <= start <= end or (passage_length is not None and end > passage_length):
            raise ValueError('a source map run lies outside its passage or out of order')
        if not 0 <= document_start <= document_end or (document_length is not None and document_end > document_length):
            raise ValueError('a source map run lies outside its document')
        if list(run[4:]) != [VALUE] and end - start != document_end - document_start:
            raise ValueError("a literal run's text differs in length from the document's")
        at = end
    return runs


def places(source_map: Iterable[Sequence[object]], length: int) -> list[tuple[int, int, bool]]:
    """Each entry's range in a document text of ``length`` characters, with whether its run is the passage's own
    text. A stored map that fails the writer's check raises ``ValueError``: the writer never stores one, so the row
    is damaged."""
    return [(run[2], run[3], GENERATED not in run[4:]) for run in checked(source_map, document_length=length)]


__all__ = ['GENERATED', 'VALUE', 'checked', 'places']
