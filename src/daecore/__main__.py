"""Module entry point — makes `python -m daecore <verb>` work.

The pipx-installed `daecore` console script is the normal invocation
path. When that shim is unreachable (the user PATH did not pick up
the pipx apps-bin — common on Windows when the user profile contains
a space), agents can still drive the CLI by invoking the package
directly through Python:

    python -m daecore doctor

or, with the pipx venv interpreter, by absolute path:

    Windows: $env:USERPROFILE\\pipx\\venvs\\daecore\\Scripts\\python.exe -m daecore doctor
    POSIX:   ~/.local/share/pipx/venvs/daecore/bin/python -m daecore doctor

This entry point exists so the chicken-and-egg case (cannot run
``daecore doctor`` to diagnose PATH because the shim is not on PATH)
has a documented escape hatch. See ``docs/setup.md`` § Troubleshooting.
"""
from __future__ import annotations

import sys

from .cli import main


if __name__ == '__main__':
    sys.exit(main() or 0)
