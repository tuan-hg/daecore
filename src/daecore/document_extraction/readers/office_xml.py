"""Names and small rules of Office Open XML that Word and PowerPoint files share."""
from __future__ import annotations

R = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}'
_M = '{http://schemas.openxmlformats.org/officeDocument/2006/math}'
EQUATIONS = frozenset({_M + 'oMath', _M + 'oMathPara'})
ALTERNATE_CONTENT = '{http://schemas.openxmlformats.org/markup-compatibility/2006}AlternateContent'


def forms(content) -> list:
    """The forms Office wrote the same content in, newest first; the last is for programs without newer features. A
    form that holds nothing is left out, and with none left there is one with no children."""
    return [form for form in content if len(form)] or [()]


def is_on(value: str | None) -> bool:
    return value is not None and value.lower() not in {'0', 'false', 'off'}


def positive(value: str | None) -> int:
    try:
        return max(1, int(value))
    except (TypeError, ValueError):
        return 1
