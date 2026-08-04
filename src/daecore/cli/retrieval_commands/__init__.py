"""Retrieval, indexing, warmup, and explain CLI commands.

Package facade: the implementation lives in ``refresh``, ``search``,
``reports``, and ``warm``, and every consumed module-level name from the
pre-split module is re-exported here.

Patching through this namespace is honored for the routed collaborator
seams -- the names the domain modules resolve back through the package at
call time: ``_load_config``, ``_require_registered_workspace``,
``_run_offline_rebuild``, and ``_approved_install_config_matches``.
``cmd_refresh`` is honored too: it has no internal callers, so a patch
here reaches every call-time consumer (the one module-level importer
binds at import time, exactly as pre-split). Any other name
binds submodule-locally at import time, so rebinding it here does not
reach internal callers -- patch the owning submodule instead.
"""
from __future__ import annotations

# Module object reached through this namespace by tests
# (``retrieval.envconf``); patch.object on it mutates the shared module.
from daecore import envconf  # noqa: F401

# Collaborator binding owned by this namespace: tests patch it here and the
# domain modules call it back through the package at call time.
from daecore.cli.common import _load_config  # noqa: F401
from daecore.cli.retrieval_commands.refresh import (  # noqa: F401
    _approved_install_config_matches,
    _cmd_refresh,
    _cmd_refresh_offline,
    _complete_interrupted_publication,
    _print_no_workspace_registered,
    _refresh_workspace_root,
    _refuse_live_residency_escalation,
    _render_refresh_partial_warnings,
    _require_registered_workspace,
    _run_offline_rebuild,
    cmd_refresh,
)
from daecore.cli.retrieval_commands.reports import (  # noqa: F401
    _format_duration_ms,
    cmd_explain,
    cmd_ingestion_report,
    cmd_observability_reset,
    cmd_oci_report,
    cmd_routing_report,
    cmd_stats,
)
from daecore.cli.retrieval_commands.search import (  # noqa: F401
    _SNIPPET_BOUNDARY_LOOKBACK,
    _SNIPPET_WINDOW,
    _format_search_hit,
    _query_variant_pairs,
    _truncate_at_sentence_boundary,
    cmd_search,
)
from daecore.cli.retrieval_commands.warm import (  # noqa: F401
    cmd_warm,
)
