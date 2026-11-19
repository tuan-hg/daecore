"""The approved end-state command surface, recorded as data.

This is NOT the as-built census — the live parser owns that, and
``test_cli_surface_contract`` asserts against it. This record exists so a
command cannot be added, kept, or renamed without someone deciding which class
it belongs to. The first three sets describe the current surface.
Spellings in :data:`APPROVED_RETIREMENTS` are the remaining approved removals;
once one is removed, its row is deleted here rather than accumulating.

The single enforced rule is coverage: every live invocable route must appear
in one of these four sets. This record does not make a planned removal happen;
the parser and its behavior tests remain the authority.
"""

from __future__ import annotations

APPROVED_NORMAL_HELP: frozenset[str] = frozenset({
    # Activate and connect
    'setup',
    'add',
    'remove',
    # Find and preserve continuity. `forget` is one leaf whose positional
    # action words carry `forget status [REQUEST]` and `forget undo REQUEST`;
    # the typed mem_ namespace keeps a memory reference from colliding with
    # those words.
    'search',
    'remember',
    'sync',
    'forget',
    # Check and operate Daecore
    'status',
    'doctor',
    'update',
    'enable',
    'disable',
    'restart',
    'uninstall',
    # Memory rights and controls
    'memory health',
    'memory correct',
    'memory revert',
    # Reports
    'sources',
    # Storage custody
    'memory backup',
    'memory export',
    'memory import',
})
"""Commands that name a user goal and render in default help."""

APPROVED_WITHOUT_NORMAL_HELP: frozenset[str] = frozenset({
    'refresh',
    'memory reclassify',
    # Repairs the index exact-word search reads; the Doctor finding prints it.
    'memory rebuild-word-index',
    'memory restore',
    'relocate',
})
"""Callable by exact name. A finding that needs one must print it in full."""

APPROVED_INTERNAL: frozenset[str] = frozenset({
    'serve',
    '_drift-plan',
})
"""Machinery with a proved production caller and no human-facing inventory."""

APPROVED_RETIREMENTS: frozenset[str] = frozenset()
"""Live spellings that become unparseable in the phase that replaces them."""

__all__ = [
    'APPROVED_INTERNAL',
    'APPROVED_NORMAL_HELP',
    'APPROVED_RETIREMENTS',
    'APPROVED_WITHOUT_NORMAL_HELP',
]
