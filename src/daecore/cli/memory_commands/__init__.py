"""Generated-memory CLI commands.

Package facade: the implementation lives in the domain modules (``common``,
``reclassify``, ``inventory``, ``golden``, ``verbs``) and every consumed
module-level name from the pre-split module is re-exported here.

Patching through this namespace is honored for the routed collaborator
seams — the names the domain modules resolve back through the package at
call time: ``_load_config``, ``_memory_store``, ``_corpus_reclassify_scope``,
``_resolve_corpus_reclassify_configs``, ``_anchor_classifier_version``, and
``_cmd_reclassify_locked``. Any other name binds submodule-locally at
import time, so rebinding it here does not reach internal callers — patch
the owning submodule instead.
"""
from __future__ import annotations

# Module objects reached through this namespace by tests
# (``memory_commands.data`` / ``.term`` / ``.machine`` / ``.envconf``);
# patch.object on them mutates the shared module, same as pre-split.
from daecore import envconf, term  # noqa: F401
from daecore.cli import data, machine  # noqa: F401

# Collaborator binding owned by this namespace: tests patch it here and the
# domain modules call it back through the package at call time.
from daecore.cli.common import _load_config  # noqa: F401
from daecore.cli.memory_commands.common import (  # noqa: F401
    _load_context_bundle,
    _load_golden_cases,
    _memory_store,
    _record_json,
    _render_atomic_write_interrupt,
    _render_store_busy,
    _render_store_io_failure,
    _render_store_preview_io_failure,
    _render_write_refused,
    _write_explicit_output,
)
from daecore.cli.memory_commands.golden import (  # noqa: F401
    cmd_memory_baseline,
    cmd_memory_bootstrap_golden,
    cmd_memory_capture_context,
    cmd_memory_eval,
    cmd_memory_eval_context,
    cmd_memory_export_training,
)
from daecore.cli.memory_commands.inventory import (  # noqa: F401
    _append_inventory_row,
    _counted,
    _current_inventory_view,
    _human_bytes,
    _human_inventory_counts,
    _inventory_bar,
    _inventory_evidence_rows,
    _inventory_health_rows,
    _join_counts,
    _render_memory_inventory,
    _render_memory_listing,
    _wrap_inventory_value,
    _wrap_join,
    cmd_memory_map,
)
from daecore.cli.memory_commands.reclassify import (  # noqa: F401
    _anchor_classifier_version,
    _cmd_reclassify_locked,
    _corpus_reclassify_scope,
    _reclassify_retry_command,
    _render_reclassify_anchor_io_failure,
    _resolve_corpus_reclassify_configs,
    _restamp_corpus_chunks,
    cmd_reclassify,
)
from daecore.cli.memory_commands.verbs import (  # noqa: F401
    cmd_brief,
    cmd_correction_revert,
    cmd_maintain,
    cmd_memory,
    cmd_memory_activate,
    cmd_memory_budget,
    cmd_memory_clear_flag,
    cmd_memory_compact,
    cmd_memory_decay,
    cmd_memory_graph,
    cmd_memory_search,
    cmd_memory_sync_native,
    cmd_memory_synthesize,
    cmd_remember,
)
