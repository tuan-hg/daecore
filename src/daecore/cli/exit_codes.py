"""Stable CLI exit codes — the machine contract's spine.

One shared vocabulary so agents and CI can branch on outcome class:
``0`` success · ``1`` operation failed · ``2`` usage error · ``3`` drift
detected but not fixed (distinguishes "broken" from "needs reconcile") ·
``4`` deliberate partial completion · ``130`` interrupted (Ctrl-C). Pinned by
contract tests; every verb and the
dispatch boundary import these names instead of writing literals.
"""
from __future__ import annotations

OK = 0
FAILED = 1
USAGE = 2
DRIFT = 3
PARTIAL = 4
INTERRUPTED = 130

__all__ = ['OK', 'FAILED', 'USAGE', 'DRIFT', 'PARTIAL', 'INTERRUPTED']
