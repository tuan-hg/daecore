"""What an error over the settings file may tell a reader who should see neither its values nor where it lies."""
from __future__ import annotations

import re
from pathlib import Path

from daecore import exception_text
from daecore.config.authority import AuthorityConfigError

_POSITION = re.compile(r'\((?:at line \d+, column \d+|at end of document)\)$')


def setting_at_fault(exc: Exception, path: Path) -> str | None:
    """The file name, key and rule that an error over the settings file at ``path`` names, None for any other error.

    A value is always the message's trailing `` (got ...)``, so the rule before it is structure. A TOML syntax error
    keeps only its position, since the decoder may quote what was written.
    """
    prefix = ' '.join(str(path).split()) + ': '
    text = exception_text.reason(exc)
    if not isinstance(exc, AuthorityConfigError) or not text.startswith(prefix):
        return None
    rule = text[len(prefix):].split(' (got ', 1)[0]
    if rule.startswith('invalid TOML'):
        position = _POSITION.search(rule)
        rule = 'invalid TOML' + (f' {position.group(0)}' if position else '')
    shown = ''.join(char if char.isprintable() else '?' for char in rule)
    return f'{path.name}: {shown}'[:512]


__all__ = ['setting_at_fault']
