"""Search helpers and MCP input validators for the Daecore server.

Package facade: the implementation lives in the domain modules (``clamps``,
``corpus``, ``timeline``, ``recent_context``, ``recall``) and every consumed
module-level name from the pre-split module is re-exported here.

Patching through this namespace is honored for the routed collaborator
seams — the names the domain modules resolve back through the package at
call time: ``attach_evidence``, ``_resolve_workspace_ids``,
``_workspace_selection_for``. Any other name binds submodule-locally at import
time, so rebinding it here does not reach internal callers — patch the
owning submodule instead.

Functions here call `_get_config`, `_get_searcher`, `_get_model`, and
sibling singletons via a lazy `daecore.server` import so that test-side
assignments like `server._get_config = lambda: ...` patch the live binding
visible to these helpers at call time.

The query-size limit (_MCP_MAX_QUERY_CHARS) are defined in ``clamps`` and re-exported here and
from daecore.server.__init__ for read access in test assertions; consuming
modules bind them at import time, so overriding one means patching the
consuming module's binding, not a re-export.
"""
from __future__ import annotations

# Collaborator bindings owned by this namespace: tests patch
# ``daecore.server.search.attach_evidence`` / ``_resolve_workspace_ids`` /
# ``_workspace_selection_for`` here, and the domain modules call them back
# through the package so those patches keep intercepting.
from daecore.retrieval.evidence import attach_evidence  # noqa: F401
from daecore.server.attribution import (
    _PROCESS_SESSION_ID,  # noqa: F401 — re-exported via daecore.server
    _UNKNOWN_RUNTIME,  # noqa: F401 — re-exported via daecore.server
)
from daecore.server.scoping import (  # noqa: F401
    _resolve_workspace_ids,  # noqa: F401 — re-exported via daecore.server
    _workspace_selection_for,
)
from daecore.server.search.clamps import (  # noqa: F401
    _MCP_MAX_QUERY_CHARS,
    QueryTooLongError,
    _clamp_query,
    _extract_agent_attribution,
    _extract_request_cwd,
)
from daecore.server.search.corpus import (  # noqa: F401
    MEMORY_STORE_UNAVAILABLE,
    _memory_hits_from_rows,
    _MemoryStoreUnavailable,
)
from daecore.server.search.recall import (  # noqa: F401
    _RECALL_CORPUS_PIPELINE,
    _search_recall_channels,
)
