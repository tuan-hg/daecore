"""Display untrusted text without interpreting terminal or bidi controls."""
import re

_CONTROLS = re.compile('[\x00-\x08\x0b-\x1f\x7f-\x9f\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]')


def safe_text(value: object) -> str:
    """Retain text, newlines and tabs; make other display controls visible."""
    return _CONTROLS.sub(lambda match: (f'\\x{ord(match[0]):02x}' if ord(match[0]) < 256
                                        else f'\\u{ord(match[0]):04x}'), str(value))


__all__ = ['safe_text']
