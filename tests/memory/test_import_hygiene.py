"""Import-graph hygiene for the memory core.

``daecore.memory`` imports independently of repository evaluation. Evaluation
may import the production memory owner; the product must not import eval/ or
charge evaluation dependencies to ordinary memory operations.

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
    proc = _run_fresh(
        "import sys; import daecore.memory; "
        "sys.exit(0 if not any(m == 'eval' or m.startswith(('eval.', 'daecore.eval')) "
        "for m in sys.modules) else 3)"
    )
    assert proc.returncode == 0, (
        f"daecore.memory must not import repository evaluation at import time "
        f"(rc={proc.returncode}, stderr tail: {proc.stderr[-500:]})"
    )


def test_eval_memory_imports_first_in_fresh_process():
    proc = _run_fresh("import eval.memory.evaluation; print('ok')")
    assert proc.returncode == 0, (
        f"importing eval.memory.evaluation first must not raise "
        f"(rc={proc.returncode}, stderr tail: {proc.stderr[-500:]})"
    )
    assert 'ok' in proc.stdout
