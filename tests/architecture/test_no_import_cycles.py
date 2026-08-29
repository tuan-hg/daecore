"""Module-level import-cycle ratchet over src/daecore.

Granularity: module-level runtime edges only (typing-only and function-level
lazy imports excluded — known lazy cycles exist by design, e.g. storage→setup
and setup→doctor→setup, and are invisible at this granularity on purpose).

Three module-level strongly connected components exist today and are
deliberate, order-dependent designs:
- the root/memory/observability ring (package assembly),
- the CLI package (``cli/__init__`` interleaves imports with registration on
  purpose; every command module imports back through ``daecore.cli``),
- the server ring (tools resolve patchable helpers through
  ``daecore.server`` at call time).

The ratchet: a current component must stay within one baseline component.
A NEW cycle, or an existing component absorbing new modules, fails — growing
a cycle is a conscious decision taken in the slice that causes it, with this
baseline updated in the same change.
"""
from __future__ import annotations

import ast

from tests.architecture import _census

BASELINE_COMPONENTS = (
    frozenset({
        'daecore',
        'daecore.memory.engine',
        'daecore.memory.store',
        'daecore.observability',
        'daecore.observability.query_log',
    }),
    frozenset({
        'daecore.cli',
        'daecore.cli.absorb_commands',
        'daecore.cli.approval',
        'daecore.cli.backup_commands',
        'daecore.cli.daemon_commands',
        # The daemon_commands package (R5.2 split): the facade plus the
        # submodules with module-level edges back into daecore.cli
        # (status/doctor import exit_codes+machine; lifecycle imports
        # exit_codes; serve imports data+exit_codes). `key_cache` and
        # `services` deliberately stay OUT of the ring — no daecore.cli
        # imports survive in them.
        'daecore.cli.daemon_commands.doctor',
        'daecore.cli.daemon_commands.lifecycle',
        'daecore.cli.daemon_commands.serve',
        'daecore.cli.daemon_commands.status',
        'daecore.cli.event_commands',
        'daecore.cli.forget_commands',
        'daecore.cli.inspect_commands',
        'daecore.cli.maintenance_commands',
        'daecore.cli.memory_commands',
        # The memory_commands package (R5.3 split): the facade plus every
        # domain module — all five keep module-level edges back into
        # daecore.cli (data/exit_codes/machine/common; golden also imports
        # retrieval_commands for _query_variant_pairs).
        'daecore.cli.memory_commands.common',
        'daecore.cli.memory_commands.inventory',
        'daecore.cli.memory_commands.reclassify',
        'daecore.cli.memory_commands.verbs',
        'daecore.cli.native_import_commands',
        # The parser package (R5.1 split): the facade plus the submodules with
        # module-level edges back into daecore.cli (suggest/dispatch import
        # exit_codes; groups imports dispatch; builder imports groups).
        # `parser.entry` and `parser.visibility` deliberately stay OUT of the
        # ring — their daecore.cli reads are call-time only.
        'daecore.cli.parser',
        'daecore.cli.parser.builder',
        'daecore.cli.parser.dispatch',
        'daecore.cli.parser.groups',
        'daecore.cli.parser.suggest',
        'daecore.cli.portable_commands',
        'daecore.cli.prune_commands',
        'daecore.cli.drift_commands',
        'daecore.cli.relocate_commands',
        # The relocate_commands package (structure split): the facade plus
        # `move`, which keeps module-level edges back into daecore.cli
        # (data/exit_codes/relocation_state). `recovery` deliberately stays
        # OUT of the ring — its daecore imports (cli.relocation_state,
        # storage.fs_safety) sit outside the CLI ring, so no cycle forms.
        'daecore.cli.relocate_commands.move',
        'daecore.cli.restart_commands',
        'daecore.cli.retrieval_commands',
        # The retrieval_commands package (structure split): the facade plus
        # all four domain modules — each keeps module-level edges back into
        # daecore.cli (exit_codes at minimum; search additionally imports
        # refresh for the shared residency guard).
        'daecore.cli.retrieval_commands.refresh',
        'daecore.cli.retrieval_commands.reports',
        'daecore.cli.retrieval_commands.search',
        'daecore.cli.setup_commands',
        'daecore.cli.update_commands',
        'daecore.cli.verify_commands',
    }),
    # The server package and its tool modules. Each tool module binds `mcp` at
    # import time for its `@mcp.tool()` decorator, and the package re-exports
    # the tool functions so `server.<tool>(...)` resolves for call-sites and
    # monkeypatching. `tools.recall` and `tools.inspect` joined when `recall`
    # and `inspect_memory` became re-exported attributes like their siblings.
    frozenset({
        'daecore.server',
        'daecore.server.lifecycle',
        'daecore.server.tools.admin',
        'daecore.server.tools.correction',
        'daecore.server.tools.inspect',
        'daecore.server.tools.memory',
        'daecore.server.tools.recall',
        'daecore.server.watcher',
    }),
)


def test_no_new_module_level_cycles():
    graph = _census.module_level_import_graph()
    components = _census.strongly_connected_components(graph)
    escaped = [
        sorted(component)
        for component in components
        if not any(component <= baseline for baseline in BASELINE_COMPONENTS)
    ]
    assert not escaped, (
        'new module-level import cycle (or an existing one grew) — decide it '
        f'consciously and update the baseline in the same slice:\n{escaped}'
    )


def test_memory_implementation_never_imports_the_cli_adapter_layer():
    violations: list[str] = []
    memory_root = _census.SRC / 'memory'
    for path in memory_root.rglob('*.py'):
        tree = ast.parse(path.read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                target = node.module or ''
                if target == 'daecore.cli' or target.startswith('daecore.cli.'):
                    violations.append(f'{path.relative_to(_census.REPO)}:{node.lineno}')
            elif isinstance(node, ast.Import):
                if any(
                    alias.name == 'daecore.cli'
                    or alias.name.startswith('daecore.cli.')
                    for alias in node.names
                ):
                    violations.append(f'{path.relative_to(_census.REPO)}:{node.lineno}')
    assert not violations, (
        'memory owns durable classifier orchestration; CLI modules may adapt '
        f'it, but memory must not import them: {violations}'
    )
