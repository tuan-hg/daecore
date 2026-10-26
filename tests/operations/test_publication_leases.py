"""Prepared content and destructive admission share a cross-process lease."""
from __future__ import annotations

import subprocess
import sys

from daecore.operations.lease import acquire_content_publication_lease


def _other_process(exclusive):
    code = (
        'from daecore.operations.lease import acquire_content_publication_lease\n'
        f'lease = acquire_content_publication_lease(exclusive={exclusive!r}, timeout_sec=0)\n'
        'if lease is None: raise SystemExit(7)\n'
        'lease.release()\n'
    )
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=20)
    assert result.returncode in {0, 7}, result.stderr
    return result.returncode


def test_handoffs_share_the_gate_and_prevent_exclusion_until_they_finish():
    first = acquire_content_publication_lease(exclusive=False, timeout_sec=0)
    assert first is not None
    with first:
        assert _other_process(False) == 0
        assert _other_process(True) == 7
    assert _other_process(True) == 0


def test_exclusion_admission_blocks_later_content_handoffs_until_released():
    barrier = acquire_content_publication_lease(exclusive=True, timeout_sec=0)
    assert barrier is not None
    with barrier:
        assert _other_process(False) == 7
        assert _other_process(True) == 7
    assert _other_process(False) == 0
