"""Names and small rules of WordprocessingML that the Word reader's files share."""
from __future__ import annotations

from collections.abc import Iterator

from daecore.document_extraction.readers.office_xml import ALTERNATE_CONTENT, forms

W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'

_DELETED = frozenset({W + 'del', W + 'moveFrom'})
_TRANSPARENT = frozenset({W + 'ins', W + 'moveTo', W + 'sdt', W + 'sdtContent', W + 'customXml'})


def final_children(element) -> Iterator:
    """An element's children as the final text has them: insertions and content controls opened, deletions gone, and
    content in several forms read in its plainest, which alone holds an emoji as text."""
    for child in element:
        if child.tag in _TRANSPARENT:
            yield from final_children(child)
        elif child.tag == ALTERNATE_CONTENT:
            yield from final_children(forms(child)[-1])
        elif child.tag not in _DELETED:
            yield child
