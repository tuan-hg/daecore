"""Daecore command-line entry point."""
from __future__ import annotations

import sys

# Windows cp1252 default streams cannot render the CLI's symbols.
try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')
except (AttributeError, OSError):
    pass

from daecore import term as _term  # noqa: E402

_term.enable_windows_vt()

from daecore.cli.parser.entry import main  # noqa: E402, F401

__all__ = ['main']
