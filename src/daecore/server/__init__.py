"""Daecore MCP server with a fixed, hand-built recall surface.

Loaded by the `daecore-mcp` console-script entry. Resolves the installation's
configuration authority (`~/.daecore/daecore.toml`) and registers the recall
tool surface over the shared global index. Generic tools (`refresh_archive`,
`health`) are always present.

Pipeline: BM25 + dense -> RRF/TM2C2 fusion, with optional cross-encoder rerank.
"""
# ruff: noqa: E402,F401
from __future__ import annotations

import sys
import threading
from pathlib import Path

from mcp.server.mcpserver import MCPServer

try:
    from mcp.server.caching import CacheHint
except ImportError:  # pragma: no cover - exercised only under lightweight test stubs
    from dataclasses import dataclass as _dataclass

    @_dataclass(frozen=True)
    class CacheHint:  # type: ignore[no-redef]
        ttl_ms: int = 0
        scope: str = 'private'

from daecore import storage
from daecore.config import Config
from daecore.memory.coordinates import Attention
from daecore.memory.store import MemoryStore
from daecore.observability import profile_io as _profile_io
from daecore.observability import query_log
from daecore.retrieval.indexer import (
    make_embedder,
    query_path_providers,
)
from daecore.retrieval.reconstitution import (
    reconstitute_errors_entries as _reconstitute_errors_entries,
)

# ---------------------------------------------------------------------------
# Lifecycle layer — singleton access, warmup, and background-rebuild helpers.
# State lives in _state to avoid circular imports between __init__ and lifecycle.
# ---------------------------------------------------------------------------
from daecore.server import _state
from daecore.server._utils import (
    _collect_terms,
    _count_lifecycle,
    _format_counts,
    _memory_health_block,
    _resolve_context_path,
    _resource_json,
)

# ---------------------------------------------------------------------------
# Extracted sub-modules — canonical definitions live there; re-exported below.
# ---------------------------------------------------------------------------
from daecore.server.banner import (
    _BANNER_STYLES,
    _banner_enabled,
    _count_text,
    _format_banner,
    _format_retrieval_metrics,
    _format_retrieval_summary,
    _render_daecore_token,
    _wrap_with_banner,
)
from daecore.server.formatting import (
    score_str as _score_str,
)
from daecore.server.formatting import (
    wrap_excerpt as _wrap_excerpt,
)
from daecore.server.lifecycle import (
    _background_rebuild_and_swap,
    _embed,
    _get_config,
    _get_memory_store,
    _get_model,
    _get_searcher,
    _notify_projection_drainer,
    _profile,
    _profile_recall,
    _profile_state,
    _recall_path_is_warm,
    _resolve_active_workspace,
    _resolve_rerank_eager,
    _start_recall_path_warm,
    _sync_record_index,
    _sync_record_index_safe,
    _warmup,
    index_build_in_progress,
)
from daecore.server.prompts import register_agentic_prompts
from daecore.server.search import (
    _HISTORY_MAX_RESULTS,
    _MCP_DEFAULT_THRESHOLD,
    _MCP_MAX_QUERY_CHARS,
    _MCP_MAX_RESULTS,
    _PROCESS_SESSION_ID,
    _UNKNOWN_RUNTIME,
    QueryTooLongError,
    _clamp_max_results,
    _clamp_query,
    _clamp_threshold,
    _extract_agent_attribution,
    _extract_request_cwd,
    _memory_timeline_date,
    _memory_timeline_items,
    _order_timeline_hits,
    _query_variant_pairs,
    _recent_corpus_items,
    _recent_memory_items,
    _resolve_scoping,
    _resolve_workspace_ids,
    _search_corpus,
    _search_corpus_timeline,
    _search_history_merged,
    _search_recall_channels,
    _search_timeline_merged,
    _workspace_rowids_for,
)
from daecore.server.tool_runtime import ReadinessWaitMiddleware

# Re-export stable-identity primitives only. Locks are never reassigned —
# import-time binding shares the same object identity with _state, so
# acquiring ``server._singleton_lock`` and ``_state._singleton_lock`` is
# semantically identical.
#
# The reassignable singletons (_config, _model, _searcher, _memory_store,
# _stale_check_done) are NOT re-exported. Python module-level rebinding
# does not propagate across modules: once ``_state._config = X`` runs,
# a snapshot ``_config = _state._config`` taken at import time still
# points at the original ``None``. Read and mutate them via _state.<name>
# directly.
_singleton_lock = _state._singleton_lock
_rebuild_lock = _state._rebuild_lock


# ---------------------------------------------------------------------------
# Live reindexing — watchdog-driven incremental updates.
#
# Canonical definitions live in server/watcher.py. Re-exported here so
# existing call-sites within this module and in tests continue to resolve.
# ---------------------------------------------------------------------------
from daecore.server.watcher import (
    _append_reindex_event,
    _apply_delta_event,
    _apply_native_queued_event,
    _change_queue_snapshot,
    _close_change_queues,
    _config_for_event_path,
    _drain_pending_events,
    _enqueue_event,
    _is_excluded_by_globs,
    _make_native_watcher_handler,
    _make_watcher_handler,
    _resolve_native_watch_specs,
    _resolve_watch_specs,
    _start_file_watcher,
    _start_native_memory_sync,
    _start_periodic_native_memory_sync,
    _watcher_supervisor,
    _workspace_config_map,
)

# Identity-stable watcher state re-exports. Lock objects are never
# reassigned — the same object lives in _state for the process lifetime.
_watcher_started_lock = _state._watcher_started_lock

# Reassigned / per-key-mutated state (_watcher_observer, _watcher_started)
# is NOT re-exported here. Access it via _state.<name> directly; a
# module-level snapshot would diverge from live state after the first
# reassignment / rebinding in watcher.py.



# ---------------------------------------------------------------------------
# Generic MCP tools
# ---------------------------------------------------------------------------

def _configured_source_entries(
    config: Config | None = None,
    *,
    workspace_selection=None,
):
    """Applied source inventory, optionally narrowed to a recall scope."""
    from daecore.retrieval.workspace_resolution import configured_source_entries

    entries = configured_source_entries(config or _get_config())
    if workspace_selection is None:
        return entries
    state = getattr(workspace_selection, 'state', None)
    if state == 'merged':
        return entries
    if state == 'unresolved':
        return ()
    workspace_ids = getattr(workspace_selection, 'workspace_ids', None)
    if workspace_ids is None:
        workspace_ids = tuple(workspace_selection)
    allowed = set(workspace_ids)
    return tuple(entry for entry in entries if entry.workspace_id in allowed)

def _build_instructions() -> str:
    """Render the MCP instruction contract from source-owned authorities.

    The Constitution body stays in the host's user-scoped instruction surface.
    MCP instructions carry its identity, the stable cross-capability policy,
    and a bounded summary compiled from feature-owned capability declarations.
    """
    from daecore.agent_use.capabilities import (
        AdoptionCatalogError,
        build_adoption_snapshot,
        render_compact_capability_summary,
    )
    from daecore.agent_use.constitution import constitution_identity
    from daecore.agent_use.policy import render_agent_use_policy

    try:
        adoption_summary = render_compact_capability_summary(
            build_adoption_snapshot()
        )
    except AdoptionCatalogError:
        # A damaged capability catalog must never make recall itself
        # unavailable. Package/architecture gates still fail the build; an
        # installed mismatch degrades explicitly to the exact live tool
        # descriptions instead of publishing a partial or invented map.
        adoption_summary = (
            "DAECORE CAPABILITY MAP UNAVAILABLE\n"
            "Use the registered tool descriptions as the exact current "
            "contracts, and run `daecore doctor` to repair capability discovery.\n"
        )
    return (
        "Daecore is the agent's durable, self-governed continuity substrate over "
        "the configured canonical corpus, generated memory, timeline/history, "
        "corrections, and lifecycle state. The connected host and model are the "
        "current execution vessel.\n"
        f"{constitution_identity()}.\n\n"
        + adoption_summary
        + "\n"
        + render_agent_use_policy()
    )


# Build instructions before MCPServer construction: `instructions` is a
# read-only property post-init. The policy is package-owned and does not read
# installation configuration, so importing the candidate server remains a
# pure readiness probe; actual daemon boot resolves configuration fail-closed.
_INSTRUCTIONS = _build_instructions()

# Freshness hints for the static list surfaces (2026-07-28 CacheableResult).
# The tool/prompt/resource surfaces change only on a daemon swap; the relay
# nudges legacy hosts with list_changed, and 5 minutes bounds modern clients
# that poll. Private scope: a localhost daemon has no shared intermediary.
_CACHE_HINTS = {
    'tools/list': CacheHint(ttl_ms=300_000, scope='private'),
    'prompts/list': CacheHint(ttl_ms=300_000, scope='private'),
    'resources/list': CacheHint(ttl_ms=300_000, scope='private'),
}

def _delivery_receipt_extensions():
    """The delivery-receipt acknowledgement method, when it can be built.

    Registered as an extension method rather than a tool so it never enters
    `tools/list`: the host is precisely the party a receipt token is kept
    from. A build failure degrades to no acknowledgement path — recall still
    serves, deliveries simply earn no lifecycle credit — because a receipt
    mechanism must never be able to prevent the server from starting.
    """
    try:
        from daecore.server.delivery import receipt_extension

        return [receipt_extension()]
    except Exception as exc:  # noqa: BLE001 — never block server construction
        print(
            f'daecore: delivery-receipt acknowledgement unavailable ({exc}); '
            'recall serves normally and deliveries earn no lifecycle credit',
            file=sys.stderr,
        )
        return []


mcp = MCPServer(
    'daecore',
    instructions=_INSTRUCTIONS,
    cache_hints=_CACHE_HINTS,
    extensions=_delivery_receipt_extensions(),
    middleware=[ReadinessWaitMiddleware()],
)


def _suppress_undelivered_capabilities(server) -> str:
    """Stop advertising change-delivery the daemon never emits.

    MCPServer auto-registers ``subscriptions/listen``; the SDK's modern
    capability branch then derives ``subscribe``/``listChanged`` = True from
    that registration alone. Daecore emits no server-initiated notifications,
    and a long-lived listen stream would pin the in-flight counter — idle
    shutdown and drain would never complete. Removing the handler makes
    ``server/discover`` honest AND turns listen POSTs into method-not-found.
    Falls back to leaving advertisement wrong (with a stderr note) if the SDK
    seam moves; the capability-truth test then fails loudly in CI.
    """
    low = getattr(server, '_lowlevel_server', None) or getattr(server, '_mcp_server', None)
    if low is None:
        # No lowlevel server at all (test stubs / exotic embeddings): nothing
        # is advertised, so there is nothing to suppress. Stay quiet.
        return 'unavailable'
    handlers = getattr(low, '_request_handlers', None)
    if isinstance(handlers, dict) and handlers.pop('subscriptions/listen', None) is not None:
        return 'listen-removed'
    print(
        'daecore: could not suppress subscriptions/listen advertisement '
        '(SDK seam moved); server/discover overstates capabilities',
        file=sys.stderr,
    )
    return 'unavailable'


_CAPABILITY_TRUTH_MECHANISM = _suppress_undelivered_capabilities(mcp)
register_agentic_prompts(mcp)

@mcp.resource("daecore://capabilities")
def resource_capabilities() -> str:
    """Content-free capability map with current delivery and intent posture."""
    from daecore.agent_use.capabilities import (
        MAX_CAPABILITY_RESOURCE_BYTES,
        AdoptionCatalogError,
        build_adoption_snapshot,
    )
    from daecore.agent_use.constitution import constitution_identity
    from daecore.agent_use.policy import policy_identity
    from daecore.security.lock_state import snapshot as lock_snapshot
    from daecore.server.tool_inventory import registered_mcp_tool_names

    snapshot = build_adoption_snapshot(
        resolve_install_intent=True,
        registered_mcp_tools=registered_mcp_tool_names(mcp),
    )
    payload = snapshot.as_dict()
    payload["constitution_identity"] = constitution_identity()
    payload["policy_identity"] = policy_identity()
    locked = lock_snapshot().locked
    payload["runtime_admission"] = {
        "store_locked": locked,
        "scope": "health-only" if locked else "normal-runtime-guards",
        "repair": (
            "check the OS keychain, then run `daecore doctor`"
            if locked
            else None
        ),
    }
    rendered = _resource_json(payload, compact=True)
    if len(rendered.encode("utf-8")) > MAX_CAPABILITY_RESOURCE_BYTES:
        raise AdoptionCatalogError(
            "compiled capability resource exceeds its byte budget"
        )
    return rendered


@mcp.resource("daecore://sources")
def resource_sources() -> str:
    """Read-only inventory of configured Daecore sources."""
    from daecore.security.lock_state import assert_unlocked

    assert_unlocked()
    config = _get_config()
    entries = _configured_source_entries(config)
    payload = {
        'schema_version': 1,
        'repo_root': str(config.repo_root),
        'config_path': str(config.config_path) if config.config_path else None,
        'source_count': len(entries),
        'sources': [
            {
                'workspace_id': entry.workspace_id,
                'workspace_name': entry.workspace_name,
                'workspace_root': str(entry.root_path),
                'name': getattr(source, 'name', ''),
                'path': str(getattr(source, 'path', '')),
                'parser': getattr(source, 'parser', ''),
                'glob': getattr(source, 'glob', None),
                'path_glob': getattr(source, 'path_glob', None),
                'recursive': bool(getattr(source, 'recursive', False)),
                'exclude_globs': list(getattr(source, 'exclude_globs', None) or []),
                'reconstitute': bool(getattr(source, 'reconstitute', False)),
            }
            for entry in entries
            for source in (entry.source,)
        ],
    }
    return _resource_json(payload)


@mcp.resource("daecore://index/stats")
def resource_index_stats() -> str:
    """Read-only SQLite index statistics for agent inventory checks."""
    from daecore.retrieval.strategy import assess_index_scale
    from daecore.security.lock_state import assert_unlocked

    assert_unlocked()
    config = _get_config()
    try:
        profile = storage.read_index_profile(config.index_path)
    except Exception as exc:  # noqa: BLE001 — resources stay readable diagnostics.
        payload = {
            'schema_version': 1,
            'index_path': str(config.index_path),
            'resolved_index_path': str(config.index_path),
            'generation': None,
            'exists': config.index_path.exists(),
            'chunk_count': 0,
            'embedder_model': None,
            'embedder_dim': None,
            'index_config_hash': None,
            'reranker_model': config.reranker_model,
            'fusion': {
                'mode': config.fusion.mode,
                'alpha': config.fusion.alpha,
                'rrf_k': config.fusion.rrf_k,
            },
            'schema': None,
            'indexed_at': None,
            'last_index_duration_ms': None,
            'source_counts': {},
            'scale_status': None,
            'scale_notice': None,
            'error': f'{type(exc).__name__}: {exc}',
        }
        return _resource_json(payload)
    resolved_index_path = profile.resolved_index_path
    scale = assess_index_scale(profile.chunk_count)
    payload = {
        'schema_version': 1,
        'index_path': str(config.index_path),
        'resolved_index_path': str(resolved_index_path),
        'generation': profile.generation,
        'exists': profile.exists,
        'chunk_count': profile.chunk_count,
        'embedder_model': profile.embedder_model,
        'embedder_dim': profile.embedder_dim,
        'index_config_hash': profile.index_config_hash,
        'reranker_model': config.reranker_model,
        'fusion': {
            'mode': config.fusion.mode,
            'alpha': config.fusion.alpha,
            'rrf_k': config.fusion.rrf_k,
        },
        'schema': profile.schema_version,
        'indexed_at': profile.indexed_at,
        'last_index_duration_ms': profile.last_index_duration_ms,
        'source_counts': profile.source_counts,
        'scale_status': scale.status,
        'scale_notice': scale.notice,
        'error': None,
    }
    return _resource_json(payload)


@mcp.resource("daecore://memory/stats")
def resource_memory_stats() -> str:
    """Read-only generated-memory store statistics."""
    from daecore.security.lock_state import assert_unlocked

    assert_unlocked()
    payload = {
        # Version 2: `working_records` became `active_records`, and the
        # attention/tier tallies are derived per record rather than read
        # from a stored field.
        'schema_version': 2,
        'path': None,
        'records': 0,
        'current_records': 0,
        'active_records': 0,
        'events': 0,
        'edges': 0,
        'attention': {},
        'tiers': {},
        'error': None,
    }
    try:
        from daecore.time_utils import utc_now

        at = utc_now()
        store = _get_memory_store()
        records = store.list_records(include_inactive=True)
        attention = _count_lifecycle(
            records, lambda record: record.attention_state(at)
        )
        tiers = _count_lifecycle(
            records, lambda record: record.effective_tier(at)
        )
        payload.update({
            'path': str(store.memory_dir),
            'records': len(records),
            'current_records': sum(record.is_current for record in records),
            'active_records': sum(
                record.is_current
                and record.attention_state(at) is Attention.ACTIVE
                for record in records
            ),
            'events': len(store.list_events()),
            'edges': len(store.list_edges()),
            'attention': attention,
            'tiers': tiers,
        })
    except Exception as exc:  # noqa: BLE001 — resources should report failures, not fail discovery.
        payload['error'] = f'{type(exc).__name__}: {exc}'
    return _resource_json(payload)


@mcp.resource("daecore://eval/candidates")
def resource_eval_candidates() -> str:
    """Read-only summary of auto-mined weak-recall eval candidates."""
    from daecore.security.lock_state import assert_unlocked

    assert_unlocked()
    candidates, total = query_log.read_eval_candidates(limit=50)
    by_state: dict[str, int] = {}
    by_reason: dict[str, int] = {}
    by_tool: dict[str, int] = {}
    recent: list[dict[str, object]] = []
    for candidate in candidates:
        state = str(candidate.get('state') or 'unknown')
        by_state[state] = by_state.get(state, 0) + 1
        tool = str(candidate.get('tool') or 'unknown')
        by_tool[tool] = by_tool.get(tool, 0) + 1
        reasons: list[str] = []
        for signal in candidate.get('signals') or []:
            if isinstance(signal, dict) and signal.get('reason'):
                reason = str(signal['reason'])
                reasons.append(reason)
                by_reason[reason] = by_reason.get(reason, 0) + 1
        query = str(candidate.get('query') or '')
        recent.append({
            'id': candidate.get('id'),
            'state': state,
            'tool': tool,
            'ts': candidate.get('ts'),
            'last_seen': candidate.get('last_seen'),
            'occurrence_count': candidate.get('occurrence_count', 1),
            'confidence': candidate.get('confidence'),
            'query_preview': query[:160],
            'signals': reasons,
        })
    payload = {
        'schema_version': 1,
        'path': str(query_log.eval_candidate_path()),
        'total_entries': total,
        'sampled_entries': len(candidates),
        'by_state': by_state,
        'by_reason': by_reason,
        'by_tool': by_tool,
        'recent': recent,
        'promotion_policy': 'read-only resource; candidates require review/corroboration before golden-set promotion',
    }
    return _resource_json(payload)


# ---------------------------------------------------------------------------
# Eager registration on import — the fixed, hand-built tool surface.
#
# On first import: `from daecore.server import tools` triggers tools/__init__.py,
# which imports recall/memory/admin in turn — their @mcp.tool() decorators fire
# against the `mcp` instance just created above.
#
# On importlib.reload (test isolation): the tools sub-modules are already cached
# in sys.modules, so `from daecore.server import tools` is a no-op. Force-
# reload them explicitly so their decorators fire against the new `mcp` instance.
# Order mirrors tools/__init__.py import order.
# ---------------------------------------------------------------------------

import importlib as _importlib
import sys as _sys

for _tools_mod in (
    'daecore.server.tools.recall',
    'daecore.server.tools.memory',
    'daecore.server.tools.admin',
    'daecore.server.tools.correction',
    'daecore.server.tools.inspect',
    'daecore.server.tools',
):
    if _tools_mod in _sys.modules:
        _importlib.reload(_sys.modules[_tools_mod])

# Import by qualified name rather than package attribute. Test isolation and
# embedded hosts may remove the submodule while Python still retains a stale
# ``server.tools`` attribute; attribute import would then silently reuse the
# old decorators and leave the new MCPServer empty.
tools = _importlib.import_module('daecore.server.tools')
del _importlib, _tools_mod  # type: ignore[name-defined]  -- loop var always set

from daecore.server.tool_inventory import (
    require_public_mcp_tool_inventory as _require_public_mcp_tool_inventory,
)
from daecore.server.tool_runtime import harden_registered_tool_arguments as _harden_tool_arguments

_harden_tool_arguments(mcp)
_registered_mcp_tools = _require_public_mcp_tool_inventory(mcp)
del (
    _harden_tool_arguments,
    _registered_mcp_tools,
    _require_public_mcp_tool_inventory,
)

# Re-export tool functions as module attributes so existing call-sites
# (`server.remember(...)`, `server.health()`, etc.) continue to resolve.
from daecore.server.tools.admin import (  # noqa: F401
    health,
    refresh_archive,
    set_active_workspace,
)
from daecore.server.tools.correction import (  # noqa: F401
    annotate_memory,
    merge_memories,
    revert_correction,
    supersede_memory,
)
from daecore.server.tools.inspect import (  # noqa: F401
    inspect_memory,
)
from daecore.server.tools.memory import (  # noqa: F401
    remember,
    revive_memory,
    set_memory_tier,
)
from daecore.server.tools.recall import (  # noqa: F401
    recall,
)

# ---------------------------------------------------------------------------
# Daemon process state — owned here so monkeypatching in tests works.
# Functions in daecore.server.transport read and write these via sys.modules at
# call time, so patches on `server.<name>` are visible without extra indirection.
# ---------------------------------------------------------------------------

# Process start anchors — populated lazily so import-time side effects stay
# minimal. Wall-clock + monotonic captured together so /health can report a
# wall-clock start beside a monotonic uptime.
_daemon_started_mono: float | None = None
_daemon_started_wall: float | None = None

# Registration flag — prevents double-wrapping mcp.streamable_http_app.
_admin_routes_registered = False

# ---------------------------------------------------------------------------
# Daemon entry points and HTTP bridge — canonical definitions in daemon.py.
# Re-exported here so existing imports (cli, tests, console-scripts) resolve.
# ---------------------------------------------------------------------------
from daecore.server.transport import (  # noqa: E402
    _background_boot,
    _build_health_snapshot,
    _common_boot,
    _daecore_version_inline,
    _ensure_daemon_start_times,
    _register_admin_routes_once,
    run_http,
    run_stdio,
)

if __name__ == '__main__':
    run_stdio()
