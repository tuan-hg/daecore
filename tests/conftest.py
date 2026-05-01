"""Pytest bootstrap for the working-tree package.

The suite must exercise `src/daecore`, not an already-installed wheel in
the developer venv. Individual tests often insert this path themselves,
but the first importer wins in a full-suite run.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = str(ROOT / 'src')
if SRC in sys.path:
    sys.path.remove(SRC)
sys.path.insert(0, SRC)
