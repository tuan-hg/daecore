"""The closed form's vocabulary and bounds, which the builder keeps to and the check refuses anything outside of.

The document text holds every unit on lines of its own, kept apart by a blank line. A table is written one row per
line with `` | `` between its cells, and a cell that spans rows is written again, marked as inherited, in each later
row it covers. A generated label, such as a page or slide heading, is a plain line of its own. Links, anchors and
notes point into that text.
"""
from __future__ import annotations

import re

from daecore.documents.link_targets import link_target

TEXT_BYTES = 8 * 1024 * 1024
UNITS = 250_000
CELLS = 250_000
LINKS = 250_000
ANCHORS = 250_000
NOTES = 4096
LEVELS = 64
SPAN = 1000
NAME_CHARS = 512
TARGET_CHARS = 4096
# A part name as an Office package admits it: a relative path inside the package, here of printable characters.
PART_CHARS = 256

KINDS = frozenset({'heading', 'paragraph', 'list item', 'code', 'table', 'note'})
# What a generated unit is, and the kind of unit each is: a page, slide or part heading, a label line, or a line
# listing a page's links.
ROLES = {'page': 'heading', 'slide': 'heading', 'part': 'heading', 'label': 'paragraph', 'links': 'paragraph'}
MEASURES = frozenset({'characters', 'pages', 'slides', 'elements', 'parts', 'annotations', 'links'})
# The recovered note counting the characters a decoder replaced; the ledger shows it as a text file's count.
REPLACED_CHARACTERS = 'replaced_characters'

# A link target or anchor name holding a control character, C0 or C1, or half a character is no target or name.
_UNUSABLE = re.compile(r'[\x00-\x1f\x7f-\x9f\ud800-\udfff]')


def usable_name(name: str) -> bool:
    """Whether an anchor's name can be kept, its length aside."""
    return bool(name) and not _UNUSABLE.search(name)


def usable_target(target: str) -> bool:
    """Whether a link target can be kept: within the bound, and holding no control character either as written or
    in the path and fragment it names once its percent-escapes are decoded."""
    if not 0 < len(target) <= TARGET_CHARS or _UNUSABLE.search(target):
        return False
    _kind, written, fragment = link_target(target)
    return not _UNUSABLE.search(written + (fragment or ''))
