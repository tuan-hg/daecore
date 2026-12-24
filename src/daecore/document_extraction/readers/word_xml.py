"""Names and small rules of WordprocessingML that the Word reader's files share."""
from __future__ import annotations

from collections.abc import Iterator

W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'

_MC = '{http://schemas.openxmlformats.org/markup-compatibility/2006}'
_DELETED = frozenset({W + 'del', W + 'moveFrom'})
_TRANSPARENT = frozenset({W + 'ins', W + 'moveTo', W + 'sdt', W + 'sdtContent', W + 'customXml'})


def final_children(element) -> Iterator:
    """An element's children as the final text has them: insertions and content controls opened, deletions gone, and
    content Word wrote in several forms read once."""
    for child in element:
        if child.tag in _TRANSPARENT:
            yield from final_children(child)
        elif child.tag == _MC + 'AlternateContent':
            yield from final_children(_plainest_form(child))
        elif child.tag not in _DELETED:
            yield child


def _plainest_form(content):
    """The form Word keeps for programs without a newer feature, such as an emoji as plain text; else the first form
    that holds anything."""
    forms = [*content.iterchildren(_MC + 'Fallback'), *content.iterchildren(_MC + 'Choice')]
    return next((form for form in forms if len(form)), ())


def is_on(value: str | None) -> bool:
    return value is not None and value.lower() not in {'0', 'false', 'off'}


def positive(value: str | None) -> int:
    try:
        return max(1, int(value))
    except (TypeError, ValueError):
        return 1
