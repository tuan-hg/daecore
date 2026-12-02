"""What the facet classifier reads, defined once.

Every route that classifies content takes its text from here, so a memory or a
corpus section yields the same input however it is reached: a memory's stored
body exactly as saved, a section's text as its document holds it, or in a records
file each passage alone.
The memory, retrieval and classifier packages all build on these rules, so this
leaf imports no Daecore code but the source map's own leaf.
"""
from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence

from daecore.documents.source_maps import places as mapped_places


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


def section_input(document_text: str, source_maps: Iterable[Sequence[Sequence[object]]]) -> str:
    """One section instance's text as its document holds it: from where its passages' own words first begin to
    where they last end, given each passage's source map in characters of the document's text.

    A passage repeats its frame and a table's header row and can overlap its neighbour; none of that is the
    section's own text, and neither is a line its decoder wrote, such as a page heading, or the blank lines that set
    one apart. So the input runs from the section's first own text to its last, cutting the section another way
    leaves it the same, and between those ends it is read as the document holds it, a decoder line there included.
    A section whose passages hold no words of their own reads as empty. A damaged map raises ``ValueError``.
    """
    runs = [place for runs in source_maps for place in mapped_places(runs, len(document_text))]
    edges = {edge for start, end, own in runs if not own for edge in (start, end)}
    places = [(start, end) for start, end, own in runs
              if own and (document_text[start:end].strip() or not {start, end} & edges)]
    if not places:
        return ''
    return document_text[min(start for start, _end in places):max(end for _start, end in places)]


def label_inputs(passages: Iterable[Mapping[str, object]], *, records: bool, document_text: str | None,
                 skip_damaged: bool = False) -> list[tuple[list[Mapping[str, object]], str]]:
    """One file's passages, given in their file's order, grouped as the classifier reads them, each group with its
    input.

    A text file's section instance, its stored heading path and occurrence, is one input: the section's text in
    the document (``section_input``), and a file with no headings is one section. A records file has no sections,
    and separate records are never joined, so each of its passages is an input of its own: its text. A passage
    gives ``section_path``, ``section_occurrence``, ``content`` and its parsed ``source_map``.
    """
    if records:
        return [([passage], str(passage.get('content') or '')) for passage in passages]
    if document_text is None:
        raise ValueError("a text file's label input is read from its document's text")
    groups: dict[tuple[object, object], list[Mapping[str, object]]] = {}
    for passage in passages:
        groups.setdefault((passage.get('section_path'), passage.get('section_occurrence')), []).append(passage)
    inputs = []
    for members in groups.values():
        try:
            inputs.append((members, section_input(document_text, [member.get('source_map') or () for member in members])))
        except ValueError:
            # A damaged stored map: the labeler leaves this section for later and labels the rest; a build never
            # writes one, so there it is an error.
            if not skip_damaged:
                raise
    return inputs


__all__ = ['input_digest', 'label_inputs', 'memory_input', 'section_input']
