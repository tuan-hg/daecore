"""Module execution entrypoint for ``python -m daecore.cli``."""
from __future__ import annotations

import sys

from daecore.cli import main

if __name__ == '__main__':
    sys.exit(main() or 0)
