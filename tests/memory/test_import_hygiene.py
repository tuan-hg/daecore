"""Import-graph hygiene for the memory core.

Pins the un-crossing of the memory <-> eval package cycle: ``daecore.memory``
must be importable without pulling ``daecore.eval`` into the process. A
regression that re-adds an eager eval import to ``memory/__init__.py`` (the
prior shape) re-creates a latent partially-initialized ImportError and charges
eval's import cost to every consumer of the core package.

Runs in a fresh subprocess — the current process has long since imported both
packages, so only a clean interpreter can observe first-import behaviour.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'


def _run_fresh(code: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, '-c', code],
        capture_output=True,
        text=True,
        env={'PYTHONPATH': str(SRC), 'SYSTEMROOT': __import__('os').environ.get('SYSTEMROOT', '')},
        timeout=120,
    )


def test_importing_memory_does_not_import_eval():
    # Kills a re-added `from daecore.eval...` eager import in memory/__init__.
    proc = _run_fresh(
        "import sys; import daecore.memory; "
        "sys.exit(0 if not any(m.startswith('daecore.eval') for m in sys.modules) else 3)"
    )
    assert proc.returncode == 0, (
        f"daecore.memory must not import daecore.eval at import time "
        f"(rc={proc.returncode}, stderr tail: {proc.stderr[-500:]})"
    )


def test_eval_memory_imports_first_in_fresh_process():
    # The reverse order that the old cycle made fragile: importing the eval
    # harness FIRST in a fresh interpreter must succeed (no partially
    # initialized daecore.memory ImportError).
    proc = _run_fresh("import daecore.eval.memory; print('ok')")
    assert proc.returncode == 0, (
        f"importing daecore.eval.memory first must not raise "
        f"(rc={proc.returncode}, stderr tail: {proc.stderr[-500:]})"
    )
    assert 'ok' in proc.stdout
