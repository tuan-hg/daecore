"""The approved end-state command surface, recorded as data.

This is NOT the as-built census — the live parser owns that, and
``test_cli_surface_contract`` asserts against it. This record exists so a
command cannot be added, kept, or renamed without someone deciding which class
it belongs to. Spellings listed here may not exist yet (``forget``,
``reports memory``, ``reports sources``); spellings in
:data:`APPROVED_RETIREMENTS` still parse until the phase that removes them.

The single enforced rule is coverage: every live invocable route must appear
in one of these four sets. Nothing here makes an unbuilt command required or
a retired command unparseable ahead of its owning phase.
"""

from __future__ import annotations

APPROVED_NORMAL_HELP: frozenset[str] = frozenset({
    # Activate and connect
    'install',
    'setup',
    'absorb',
    # Find and preserve continuity
    'search',
    'remember',
    'sync',
    'forget',
    'forget status',
    'forget undo',
    # Check and operate Daecore
    'status',
    'doctor',
    'update',
    'enable',
    'disable',
    'uninstall',
    'version',
    # Memory rights and controls
    'memory revert-correction',
    # Reports
    'reports stats',
    'reports memory',
    'reports sources',
    'reports audit',
    # Storage custody
    'store backup',
    'store restore',
    'store export',
    'store import',
})
"""Commands that name a user goal and render in default help."""

APPROVED_WITHOUT_NORMAL_HELP: frozenset[str] = frozenset({
    'refresh',
    'restart',
    'models prepare',
    'memory tier',
    'memory reclassify',
    'reports monitoring',
    'reports telemetry',
    'store prune',
    'store relocate',
})
"""Callable by exact name. A finding that needs one must print it in full."""

APPROVED_INTERNAL: frozenset[str] = frozenset({
    'serve',
    '_drift-plan',
})
"""Machinery with a proved production caller and no human-facing inventory."""

APPROVED_RETIREMENTS: frozenset[str] = frozenset({
    # Active-workspace pointer mechanism
    'use',
    # The bare-group shortcut; `reports` will show its designed screen
    'reports',
    # Reports folded into `reports stats` / `reports memory` / `reports sources`
    'reports inspect',
    'reports explain',
    'reports ingestion',
    # Owned-memory surface shrinks to remember / forget / revert-correction
    'memory search',
    'memory map',
    'memory assess',
    'memory revive',
    'memory maintain',
    'memory erase-query',
    'memory sync-native',
    # Storage: forget moves to the top level, transfer replaces archives
    'store recover',
    'store forget',
    'store import archive',
    'store import list',
    'store import detach',
    # Runtime, model, and maintenance internals leave the product surface
    'runtime rollback',
    'runtime hosts',
    'runtime versions',
    'models status',
    'maintenance status',
    'maintenance recover',
    # Transparency-log governance stops being a user command family
    'verify events',
    'verify chain',
    'verify inclusion',
    'verify checkpoint',
    'verify anchor',
    # Host continuity replaces the receipt protocol
    '_context-bind',
    # One-time migration machinery; it disappears with the schema-v2 cutover
    '_config-migrate',
})
"""Live spellings that become unparseable in the phase that replaces them."""

__all__ = [
    'APPROVED_INTERNAL',
    'APPROVED_NORMAL_HELP',
    'APPROVED_RETIREMENTS',
    'APPROVED_WITHOUT_NORMAL_HELP',
]
