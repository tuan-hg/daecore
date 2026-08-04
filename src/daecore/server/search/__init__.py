"""Search helpers and MCP input validators for the Daecore server.

Package facade: the implementation lives in the domain modules (``clamps``,
``corpus``, ``timeline``, ``history``, ``brief``) and every consumed
module-level name from the pre-split module is re-exported here.

Patching through this namespace is honored for the routed collaborator
seams — the names the domain modules resolve back through the package at
call time: ``attach_evidence``, ``_resolve_scoping``,
``_workspace_rowids_for``, ``_query_variant_pairs``, ``_search_corpus``,
``_memory_timeline_items``, ``_recent_memory_items``, and
``_recent_corpus_items``. Any other name binds submodule-locally at import
time, so rebinding it here does not reach internal callers — patch the
owning submodule instead.

Functions here call `_get_config`, `_get_searcher`, `_get_model`, and
sibling singletons via a lazy `daecore.server` import so that test-side
assignments like `server._get_config = lambda: ...` patch the live binding
visible to these helpers at call time.

Constant sentinels (_MCP_MAX_RESULTS, _MCP_MAX_QUERY_CHARS,
_MCP_DEFAULT_THRESHOLD) are defined in ``clamps`` and re-exported here and
from daecore.server.__init__ for read access in test assertions; consuming
modules bind them at import time, so overriding one means patching the
consuming module's binding, not a re-export.
"""
from __future__ import annotations

# Collaborator bindings owned by this namespace: tests patch
# ``daecore.server.search.attach_evidence`` / ``_resolve_scoping`` /
# ``_workspace_rowids_for`` here, and the domain modules call them back
# through the package so those patches keep intercepting.
from daecore.agentic import attach_evidence  # noqa: F401
from daecore.server.attribution import (
    _PROCESS_SESSION_ID,  # noqa: F401 — re-exported via daecore.server
    _UNKNOWN_RUNTIME,  # noqa: F401 — re-exported via daecore.server
)
from daecore.server.scoping import (  # noqa: F401
    _resolve_scoping,
    _resolve_workspace_ids,  # noqa: F401 — re-exported via daecore.server
    _workspace_rowids_for,
)
from daecore.server.search.brief import (  # noqa: F401
    _BRIEF_CORPUS_PIPELINE,
    _search_brief_channels,
)
from daecore.server.search.clamps import (  # noqa: F401
    _MCP_DEFAULT_THRESHOLD,
    _MCP_MAX_QUERY_CHARS,
    _MCP_MAX_RESULTS,
    QueryTooLongError,
    _clamp_max_results,
    _clamp_query,
    _clamp_threshold,
    _extract_agent_attribution,
    _extract_request_cwd,
)
from daecore.server.search.corpus import (  # noqa: F401
    _CORPUS_RECALL_PIPELINE,
    MEMORY_STORE_UNAVAILABLE,
    _corpus_recall_policy,
    _CorpusRecallPolicy,
    _memory_hits_from_rows,
    _MemoryStoreUnavailable,
    _query_variant_pairs,
    _search_corpus,
    _search_corpus_by_facets,
    _search_recall_channels,
)
from daecore.server.search.history import (  # noqa: F401
    _HISTORY_MAX_RESULTS,
    _corpus_history_item,
    _memory_history_item,
    _orientation_items_for_refs,
    _recent_corpus_items,
    _recent_memory_items,
    _row_col,
    _search_history_merged,
    _to_utc_iso,
)
from daecore.server.search.timeline import (  # noqa: F401
    _memory_timeline_date,
    _memory_timeline_items,
    _order_timeline_hits,
    _search_corpus_timeline,
    _search_timeline_merged,
)
