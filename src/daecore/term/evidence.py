"""Reflow quoted evidence, such as a search excerpt, into terminal rows without changing its words."""
from __future__ import annotations

import re

from daecore.term.wrapping import wrap_text

# A line that starts a list item, heading, quote or table row keeps its own row.
_BLOCK_START = re.compile(r'(?:[-*+] |#{1,6} |> |\||\d+[.)] )')

# A bullet with the spaces after it; the item's later rows start under its text.
_BULLET = re.compile(r'[-*+] +')

# A line that opens with a short label, like ``Reason:`` or ``**Why:**``, is a
# field: it starts a new row, and its own soft-wrapped lines still join it.
_FIELD = re.compile(r"(?:\*\*)?[A-Za-z][\w ./()'-]{0,30}:(?:\*\*)?(?: |$)")


def _reflow(text: str) -> list[tuple[str, bool]]:
    """Join soft-wrapped prose; keep blank lines, fields, structure and code
    as stored.

    Each row says whether it is verbatim (code or indented text), whose
    spacing is evidence too.
    """
    rows: list[tuple[str, bool]] = []
    fenced = prose = False
    for raw in text.split('\n'):
        line = raw.rstrip()
        stripped = line.lstrip()
        if stripped.startswith('```'):
            fenced, prose = not fenced, False
            rows.append((line, True))
        elif fenced or not stripped or stripped != line or _BLOCK_START.match(stripped):
            rows.append((line, fenced or stripped != line))
            prose = False
        elif prose and not _FIELD.match(stripped):
            rows[-1] = (rows[-1][0] + ' ' + stripped, False)
        else:
            rows.append((line, False))
            prose = True
    return rows


def wrap_evidence(text: str, width: int) -> list[str]:
    """Quoted evidence in rows of at most ``width`` cells: prose reflows, while
    lists, headings and code keep their own rows. The words are never changed."""
    rows: list[str] = []
    for row, verbatim in _reflow(text):
        lead = len(row) - len(row.lstrip(' '))
        bullet = _BULLET.match(row, lead)
        hang = bullet.end() if bullet else lead
        if hang >= width:
            # A pipe has no width, so it gets each row whole; so does a row
            # with no room left.
            rows.append(row)
            continue
        first, *rest = wrap_text(row[hang:], width - hang, preserve_whitespace=verbatim)
        rows.extend([row[:hang] + first, *(' ' * hang + piece for piece in rest)])
    return rows
