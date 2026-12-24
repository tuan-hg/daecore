"""Names and small rules of WordprocessingML that the Word reader's files share."""
from __future__ import annotations

from collections.abc import Iterator

W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'

_DELETED = frozenset({W + 'del', W + 'moveFrom'})
_TRANSPARENT = frozenset({W + 'ins', W + 'moveTo', W + 'sdt', W + 'sdtContent', W + 'customXml'})


def final_children(element) -> Iterator:
    """An element's children as the final text has them: insertions and content controls opened, deletions gone."""
    for child in element:
        if child.tag in _TRANSPARENT:
            yield from final_children(child)
        elif child.tag not in _DELETED:
            yield child


def is_on(value: str | None) -> bool:
    return value is not None and value.lower() not in {'0', 'false', 'off'}


def positive(value: str | None) -> int:
    try:
        return max(1, int(value))
    except (TypeError, ValueError):
        return 1
