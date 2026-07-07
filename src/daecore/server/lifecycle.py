"""Singleton access, warmup, and background-rebuild for the MCP server process.

This module is the deepest layer in the server decomposition. Watcher helpers,
tool handlers, and search-path code all call the getters here. State lives in
``daecore.server._state`` — a shared namespace that both this module and
``daecore.server.__init__`` import from, avoiding any circular dependency.

Locking order (always acquire in this sequence to avoid deadlock):
    ``_state._rebuild_lock`` → ``_state._singleton_lock``
"""
from __future__ import annotations

import os
import shutil
import sqlite3
import sys
import threading
import time
from pathlib import Path

from daecore import envconf, storage
from daecore.config import Config
from daecore.memory.store import migrate_per_repo_memory_if_needed
from daecore.observability import profile_io as _profile_io
from daecore.retrieval.indexer import (
    _index_is_stale,
    make_embedder,
    query_path_providers,
)
from daecore.retrieval.searcher import SemanticSearcher
from daecore.server import _state  # noqa: PLC0415 — submodule, no circular risk

_INDEX_DRIFT_ERROR_NAMES = {'SchemaMismatchError', 'EmbedderMismatchError'}

# ---------------------------------------------------------------------------
# Cold-start profiling helpers
#
# DAECORE_PROFILE_WARMUP=1  enables per-stage stderr emission.
# DAECORE_DISABLE_PROFILE_FILE=1  suppresses the durable file sink.
# Silent by default; zero hot-path cost when off (single env lookup per call
# site, dominated by anything else in warmup).
# ---------------------------------------------------------------------------


def _profile(stage: str, dt_ms: float) -> None:
    """Emit one cold-start profile line.

    Format: ``daecore profile: <stage> <dt:.1f>ms``. Greppable for
    post-trace analysis. Stderr emission is gated on
    ``DAECORE_PROFILE_WARMUP=1``; the line is also appended to
    ``~/.daecore/profile.log`` unconditionally (``DAECORE_DISABLE_PROFILE_FILE=1``
    to opt out) so traces survive ``/mcp`` reconnect, where env vars set
    after Claude Code launch do not propagate to the respawned subprocess.
    """
    line = f"daecore profile: {stage} {dt_ms:.1f}ms"
    _profile_io.profile_write(line)
    if not envconf.get('DAECORE_PROFILE_WARMUP'):
        return
    print(line, file=sys.stderr)


def _profile_state(**state: object) -> None:
    """Emit a one-line state dump for trace context (first_build, stale, skip).

    Same dual-sink shape as ``_profile``. State affects which warmup branch ran;
    without it the per-stage numbers are ambiguous.
    """
    pairs = ' '.join(f'{k}={v}' for k, v in state.items())
    line = f"daecore profile: state {pairs}"
    _profile_io.profile_write(line)
    if not envconf.get('DAECORE_PROFILE_WARMUP'):
        return
    print(line, file=sys.stderr)


def _resolve_rerank_eager() -> tuple[str, bool]:
    """Resolve ``DAECORE_RERANK_MODE`` and decide whether warmup eagerly loads
    the reranker.

    Returns ``(mode, eager)`` where ``mode`` is the lowercased env value
    (empty string when unset) and ``eager`` is True only for the modes the
    recall path actually consumes (``'replace'`` / ``'merge'`` per
    ``searcher.py``). Default-off: paired bootstrap on n=309 shows rerank ==
    hybrid at K>=10, and eager reranker load costs ~7 minutes cold on
    Windows + DirectML while a concurrent recall's ``_embed`` blocks on
    shared compute. Skipping the eager load lets the first reranked recall
    lazy-load via ``searcher._init_reranker`` at point of use.
    """
    mode = envconf.get('DAECORE_RERANK_MODE').lower()
    return mode, mode == 'replace'


def _profile_recall(stage: str, dt_ms: float | None = None) -> None:
    """Per-call recall profile.

    Distinct prefix (``daecore recall profile:``) so warmup and recall traces
    grep apart cleanly. ``dt_ms=None`` is for marker stages without a duration
    (e.g. cache hit/miss). Stderr emission is gated on
    ``DAECORE_PROFILE_RECALL=1``; the line is also appended to
    ``~/.daecore/profile.log`` unconditionally (``DAECORE_DISABLE_PROFILE_FILE=1``
    to opt out) — the file sink captures recall-path hangs in the wild since
    env vars set after Claude Code launch do not propagate through ``/mcp``
    reconnect.
    """
    if dt_ms is None:
        line = f"daecore recall profile: {stage}"
    else:
        line = f"daecore recall profile: {stage} {dt_ms:.1f}ms"
    _profile_io.profile_write(line)
    if not envconf.get('DAECORE_PROFILE_RECALL'):
        return
    print(line, file=sys.stderr)


# ---------------------------------------------------------------------------
# Singleton getters
# ---------------------------------------------------------------------------


def _is_readonly_refresh_error(exc: BaseException) -> bool:
    """Return true for stale-index refresh failures caused by read-only storage."""
    if isinstance(exc, OSError):
        return True
    if isinstance(exc, sqlite3.OperationalError):
        msg = str(exc).lower()
        return (
            "readonly" in msg
            or "read-only" in msg
            or "attempt to write" in msg
            or "permission denied" in msg
            or "access is denied" in msg
        )
    return False


def _sqlite_chunk_count(path: Path) -> int | None:
    """Best-effort chunk count for index salvage checks.

    Returns None when the file is not a readable Daecore SQLite index. The
    caller must treat None as "unknown, do not mutate" rather than as zero.
    """
    if not path.exists():
        return None
    conn = None
    try:
        conn = sqlite3.connect(str(path))
        row = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()
        if row is None:
            return None
        return int(row[0])
    except (OSError, sqlite3.Error, TypeError, ValueError):
        return None
    finally:
        if conn is not None:
            conn.close()


def _remove_sqlite_sidecars(path: Path) -> None:
    """Remove WAL/SHM sidecars before replacing a SQLite database file."""
    for suffix in ("-wal", "-shm"):
        try:
            Path(str(path) + suffix).unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:
            print(
                f"daecore: WARNING — could not remove SQLite sidecar "
                f"{path}{suffix}: {exc}",
                file=sys.stderr,
            )


def _restore_populated_backup_if_active_empty(config: Config) -> bool:
    """Restore ``index.db.bak`` when the active DB is empty but backup is usable.

    This is the recovery path for a process kill during a legacy in-place
    rebuild: the active database can be left as a valid 0-chunk file while the
    previous populated snapshot remains in ``index.db.bak``. Restoring the
    backup is safe because a 0-chunk active DB cannot serve useful recall, and
    the backup must prove it has rows before we copy it back.
    """
    active_path = Path(config.index_path)
    backup_path = active_path.with_suffix(active_path.suffix + ".bak")
    active_count = _sqlite_chunk_count(active_path)
    if active_count != 0:
        return False
    backup_count = _sqlite_chunk_count(backup_path)
    if backup_count is None or backup_count <= 0:
        return False

    with _state._singleton_lock:
        if _state._searcher is not None:
            _state._searcher.close()
            _state._searcher = None

    _remove_sqlite_sidecars(active_path)
    shutil.copy2(backup_path, active_path)
    print(
        f"daecore: restored populated index backup "
        f"({backup_count} chunks) over empty active index.",
        file=sys.stderr,
    )
    return True


def _get_config() -> Config:
    with _state._singleton_lock:
        if _state._config is None:
            # Resolve the SERVER's config: in global multi-workspace mode this is
            # daecore's own global config + index + index-matched embedder, not
            # the workspace that launched the daemon. Because this runs at server
            # import time (it backs `_INSTRUCTIONS` + `_register_facet_recall_tools`),
            # the registered recall tools and the intent instructions reflect the
            # GLOBAL config — not just the lazily-built searcher. Single-repo mode
            # (no registry) is identical to `load_config()`.
            from daecore.config import _load_daemon_config
            _state._config = _load_daemon_config()
        return _state._config


def _get_write_queue():
    """Lazy singleton WriteQueue for the remember handler.

    Shares the MemoryStore that the ``remember`` handler would otherwise
    construct per-call.  The drainer runs in the background and flushes
    WAL entries to the durable JSONL store after ``write()`` returns.
    """
    with _state._singleton_lock:
        if _state._write_queue is None:
            from daecore.memory import MemoryStore
            from daecore.store.write_queue import WriteQueue
            cfg = _get_config()
            ms = MemoryStore(cfg)
            # Write-time near-duplicate gate. DEFAULT-ON: arm the engine's
            # probe unless the operator disabled `[memory] near_dup_dedup`.
            # When disabled the engine never consults the probe (zero behavior
            # change); when enabled, the probe shares the daemon's hot searcher +
            # embedder so the suppress/reinforce decision is in-process.
            mem_cfg = getattr(cfg, 'memory', None)
            if mem_cfg is not None and getattr(mem_cfg, 'near_dup_dedup', False):
                ms._engine._near_dup_enabled = True
                ms._engine._near_dup_threshold = float(mem_cfg.near_dup_threshold)
                ms._engine._near_dup_probe = _make_near_dup_probe()
            wal_path = Path(ms.memory_dir).parent / 'write_queue.wal.jsonl'
            _state._write_queue = WriteQueue(
                wal_path=wal_path, memory_store=ms,
                on_record_flushed=_project_record_into_index,
            )
        return _state._write_queue


def _make_near_dup_probe():
    """Build the near-duplicate probe closure for the engine.

    Returns ``Callable[[str], tuple[str, float] | None]``: embed the incoming
    content, dense-retrieve the nearest PROJECTED memory row (written/imported
    only -- never corpus), and return that row's ``(memory_id, cosine)`` or
    None. The cosine is the RAW dense similarity (``1 - cosine_distance`` in
    [-1,1]) the engine's threshold compares against -- NOT the RRF-fused recall
    score (which tops out near 0.016 and would make a 0.93 bar never fire).

    Fail-soft by construction: a cold daemon (model/searcher not yet built), a
    transient null searcher mid index-swap, any error, an empty index, no memory
    rows, or no dense hit all return None -> the engine inserts as new. The probe
    reads the ALREADY-BUILT singletons (it never force-builds the model/searcher)
    and queries the searcher's own read connection -- a SEPARATE index from the
    store's locked JSONL/SQLCipher records file -- so it neither blocks on a cold
    ONNX load nor contends the store lock the engine holds while it consults this. The probe sees the index as of the last outbox
    projection, so it catches PRE-EXISTING near-dups (intended); a twin written
    just before the next projection won't dedup against it (acceptable -- the
    exact-id path + a maintenance pass cover that).
    """
    def _probe(content: str):
        try:
            # WARMTH GATE: read the ALREADY-BUILT singletons directly; never
            # call _get_searcher()/_get_model(), which auto-build on first
            # access. This probe runs on the drainer thread INSIDE the engine's
            # store lock -- forcing a cold ONNX load here (minutes on
            # Windows+DirectML) would freeze recall, which contends the same
            # store lock. Cold daemon, model not yet loaded, or the searcher
            # transiently None during a background index swap -> skip (return
            # None -> INSERT as new), the same fail-soft posture as every other
            # near-duplicate gate. The read side gates identically via _recall_path_is_warm.
            with _state._singleton_lock:
                searcher = _state._searcher
                model = _state._model
            if searcher is None or model is None or searcher.chunk_count == 0:
                return None
            rowids = searcher._rowids_for_facets(
                None, memory_classes=['written', 'imported'],
            )
            if not rowids:
                return None
            embedding = list(model.embed([storage.EMBED_QUERY_PREFIX + content]))[0]
            dense = searcher._dense_retrieve(embedding, top_n=max(len(rowids), 1))
            best_rowid = None
            best_cosine = None
            for rowid, cosine in dense:
                if rowid in rowids:
                    best_rowid = rowid
                    best_cosine = float(cosine)
                    break  # _dense_retrieve is sorted desc -> first in-set is best
            if best_rowid is None:
                return None
            rows = searcher._fetch_rows([best_rowid])
            if not rows:
                return None
            memory_id = searcher._row_get(rows[0], 'memory_id')
            if not memory_id:
                return None
            return (memory_id, best_cosine)
        except Exception:  # noqa: BLE001 -- probe must never block or break a write
            return None
    return _probe


def _project_record_into_index(record) -> None:
    """Outbox consumer: upsert one flushed memory record's index row.

    Runs on the drainer thread, never the agent's call path. Opens a short
    per-record write connection (the searcher's read connection stays
    untouched) and invalidates the searcher's rowid caches so the new row is
    immediately recallable. Raising is fine — the drainer contains it; the
    record itself is already durable and the next full reindex reconciles.
    """
    from daecore.memory import index_projection

    cfg = _get_config()
    db_path = str(cfg.index_path)
    if not Path(db_path).exists():
        return  # no index yet — the first full build projects all records
    # parallel=None → embed in-process on the drainer thread, reusing the
    # daemon's already-loaded model. parallel=1 spawned a fastembed worker
    # PER record (subprocess + ONNX reload each time) and — fatally for custom
    # encoders like gte — the worker can't see the runtime add_custom_model
    # registration, so every remember() under gte would raise "not supported".
    embedding = _get_model().embed([record.content], batch_size=1, parallel=None)
    vec = next(iter(embedding))
    vec = vec.tolist() if hasattr(vec, 'tolist') else list(vec)
    conn = storage.open_db(db_path)
    try:
        index_projection.project_record(conn, record, vec)
        conn.commit()
    finally:
        try:
            conn.close()
        except Exception:
            pass
    # Snapshot under the singleton lock so a concurrent background swap can't
    # hand us a half-replaced reference; invalidate outside the lock.
    with _state._singleton_lock:
        searcher = _state._searcher
    if searcher is not None:
        searcher.invalidate_caches()


def _remove_record_from_index(memory_id: str) -> None:
    """Drop a record's index row — the active reaper for SAC supersession (and the
    cycle-back winner on revert). Mirror of ``_project_record_into_index``: a short
    write connection + searcher cache invalidation, no embedder (removal is
    content-free). Raising is fine — the store is the source of truth and the next
    full reindex reconciles."""
    from daecore.memory import index_projection

    cfg = _get_config()
    db_path = str(cfg.index_path)
    if not Path(db_path).exists():
        return
    conn = storage.open_db(db_path)
    try:
        index_projection.remove_record(conn, memory_id)
        conn.commit()
    finally:
        try:
            conn.close()
        except Exception:
            pass
    # Same locked snapshot as _project_record_into_index — see note there.
    with _state._singleton_lock:
        searcher = _state._searcher
    if searcher is not None:
        searcher.invalidate_caches()


def _sync_record_index(record) -> None:
    """Maintain the SAC invariant: a record's index embedding exists IFF the record
    is in a retrieval (non-terminal) state. Project (re-embed) a non-terminal
    record; reap a terminal one. Supersession drives the loser terminal (reaped)
    and activates a replacement (projected); revert restores the loser (re-embedded)
    and cycles the winner back (reaped)."""
    from daecore.memory.policy import TERMINAL_STATES

    if record.state in TERMINAL_STATES:
        _remove_record_from_index(record.id)
    else:
        _project_record_into_index(record)


def _sync_record_index_safe(record) -> None:
    """Fail-soft ``_sync_record_index``: tolerate a None record (vanished) and
    contain any index error — a correction must never fail because index freshness
    lagged (the store is authoritative; the next reindex reconciles)."""
    if record is None:
        return
    try:
        _sync_record_index(record)
    except Exception as e:  # noqa: BLE001 — index freshness only; store is truth
        print(f"daecore: index sync after correction failed: {e}", file=sys.stderr)


def _get_model():
    cfg = _get_config()
    # Stage the model (first-run ~150MB download/copy for non-native ONNX
    # encoders) OUTSIDE the singleton lock. Staging is idempotent and slow;
    # holding the lock across it would stall every other lock holder — the
    # daemon's bind/readiness path included — until the download finished.
    # make_embedder re-checks and finds it staged, so the locked construct
    # below stays fast. No-op for native/cached models.
    try:
        from daecore.inference.model_registry import register_embed_model
        register_embed_model(cfg.embedder_model)
    except Exception:  # noqa: BLE001 — staging errors resurface in construction
        pass
    with _state._singleton_lock:
        if _state._model is None:
            # The query-time embedder must use the same resolved
            # (config-or-env) model as the indexer; otherwise queries
            # vectorize with bge-base while the index was built with a
            # LoRA (or vice-versa) and recall collapses.
            _state._model = make_embedder(
                providers=query_path_providers(),
                model_id=cfg.embedder_model,
            )
        return _state._model


def _get_searcher() -> SemanticSearcher:
    """Singleton searcher; auto-build on first access if missing.

    Stale check runs once per process (on first access). Subsequent calls
    skip the check — use ``refresh_archive`` to force a refresh mid-session.

    Lock ordering: ``_rebuild_lock`` then ``_singleton_lock``. The rebuild
    lock guards index replacement/restore so warmup first-build cannot race
    a tool-triggered restore or background swap. Re-check after acquiring
    (double-checked locking) so the wait-then-skip path is cheap when
    another thread already finished the build.
    """
    config = _get_config()
    db_path = str(config.index_path)

    with _state._singleton_lock:
        if _state._searcher is not None:
            return _state._searcher

    if Path(db_path).exists():
        with _state._rebuild_lock:
            if _restore_populated_backup_if_active_empty(config):
                # The restored backup may still be stale, but it is a usable
                # snapshot. Let the normal stale branch schedule an atomic
                # rebuild while this call serves the restored index.
                with _state._singleton_lock:
                    _state._stale_check_done = False

    # Build path: serialise concurrent index replacement via ``_rebuild_lock``.
    # Existing-index reads never run an in-place rebuild. A stale snapshot is
    # served immediately; rebuilds happen through live reindex, explicit
    # refresh_archive, CLI refresh, or the explicit AUTO_REFRESH opt-in.
    # Acquire the rebuild lock OUTSIDE the singleton lock to match the ordering
    # used by ``_background_rebuild_and_swap`` and ``refresh_archive``.
    needs_build = (
        not Path(db_path).exists()
        or (not _state._stale_check_done and _index_is_stale(config))
    )
    if needs_build:
        with _state._rebuild_lock:
            if not Path(db_path).exists():
                # First build: async + non-blocking. Create an empty placeholder
                # and kick off the background build; this query falls through to
                # open the placeholder and returns empty results + a 'building'
                # health status instead of blocking on the cold embed. Idempotent
                # — warmup or a sibling query may have started it already (the
                # existence check inside guards re-entry). Flags publish under
                # this same lock so a concurrent caller can't observe
                # placeholder-exists with the stale flag still unset.
                _kick_off_first_build_locked(config)
            # Re-check inside the lock — the warmup thread may have
            # finished the build while waiting.
            elif not _state._stale_check_done and _index_is_stale(config):
                if envconf.get('DAECORE_AUTO_REFRESH_ON_STALE'):
                    print(
                        "daecore: index stale; scheduling background rebuild "
                        "because DAECORE_AUTO_REFRESH_ON_STALE=1 "
                        "(serving existing snapshot until swap)...",
                        file=sys.stderr,
                    )
                    _start_background_rebuild("stale_index_opt_in")
                elif envconf.get('DAECORE_WARMUP_SKIP_REBUILD'):
                    print(
                        "daecore: WARNING — index is stale; serving as-is per "
                        "DAECORE_WARMUP_SKIP_REBUILD=1. Call `refresh_archive` "
                        "(MCP) or `daecore refresh` (CLI) when ready — but if "
                        "the drift is a dense sequence-budget/clamp change "
                        "(embedder model id unchanged), use `daecore refresh "
                        "--reembed-only` instead: a plain refresh warm-reuses "
                        "the old-geometry vectors for every unchanged chunk "
                        "(see `daecore doctor`'s embed-geometry check).",
                        file=sys.stderr,
                    )
                else:
                    print(
                        "daecore: WARNING — index is stale; serving the "
                        "existing snapshot. Live reindex handles edits while "
                        "the daemon is running; otherwise run `refresh_archive` "
                        "(MCP) or `daecore refresh` (CLI) — but if the drift is "
                        "a dense sequence-budget/clamp change (embedder model id "
                        "unchanged), use `daecore refresh --reembed-only` "
                        "instead: a plain refresh warm-reuses the old-geometry "
                        "vectors for every unchanged chunk (see `daecore "
                        "doctor`'s embed-geometry check).",
                        file=sys.stderr,
                    )
            with _state._singleton_lock:
                _state._stale_check_done = True

    # First open attempt — under singleton lock so the singleton is published
    # atomically. Schema/embedder drift can be recovered by rebuilding under
    # the active config; everything else propagates unchanged.
    index_drift_error: storage.SchemaMismatchError | storage.EmbedderMismatchError | None = None
    with _state._singleton_lock:
        if _state._searcher is not None:
            return _state._searcher
        try:
            _state._searcher = SemanticSearcher(
                db_path,
                embedder_model=config.embedder_model,
                reranker_model=config.reranker_model,
            )
            return _state._searcher
        except Exception as e:
            if not _is_index_drift_error(e):
                raise
            # Readers do not mutate the index; schema drift surfaces as this
            # exception. Embedder drift is equally unsafe: same-dimension
            # models can live in different latent spaces. Hoist the rebuild
            # OUT of the singleton lock so ``_rebuild_lock`` can be acquired
            # in the canonical order.
            index_drift_error = e
            _state._searcher = None

    # Schema/embedder drift means the existing DB cannot be safely searched
    # under this runtime. Do not repair it from a read tool; preserve the
    # original exception so callers get a bounded, truthful failure and the
    # operator can run explicit refresh.
    print(
        f"daecore: {index_drift_error} — run `refresh_archive` or "
        "`daecore refresh` to rebuild.",
        file=sys.stderr,
    )
    raise index_drift_error


def _is_index_drift_error(exc: Exception) -> bool:
    """True for storage drift errors, including after test-time module reloads."""

    if isinstance(exc, storage.SchemaMismatchError | storage.EmbedderMismatchError):
        return True
    cls = exc.__class__
    return cls.__module__ == 'daecore.storage' and cls.__name__ in _INDEX_DRIFT_ERROR_NAMES


def _embed(text: str):
    return list(_get_model().embed([storage.EMBED_QUERY_PREFIX + text]))[0]


# ---------------------------------------------------------------------------
# Salience firing engine - daemon-side singleton + warmth gate
# ---------------------------------------------------------------------------


def _recall_path_is_warm() -> bool:
    """True when the recall hot path can serve without a cold model/index load.

    Salience fires on every host event; an un-warmed daemon's first recall can
    block for many seconds. Latency characterization measured warm
    recall p99 < 250ms but a cold-start tail to minutes (cold ONNX load on
    Windows + DirectML). The ``/salience/evaluate`` route reads this to skip
    with ``daemon_cold`` rather than block a prompt. Both singletons are read
    under the lock and neither is built here (a None check, never a load), so
    the predicate itself can never trigger the cold path it guards against.

    Residual: a searcher published before its internal dense embedder finished
    loading could still cost one slowish (sub-second-to-low-seconds) recall —
    bounded, and far from the multi-minute cold-disk model load this gates.
    """
    with _state._singleton_lock:
        return _state._model is not None and _state._searcher is not None


def _get_salience_engine():
    """Lazily build the daemon's singleton ``SalienceEngine``.

    Wires the live in-process retrieval (corpus + generated memory) through one
    shared ``MemoryStore``, the project scope for fail-closed isolation, the
    gate config mapped from ``[salience]`` (including the generic adoption-nudge
    cooldown), and the OCI coefficients. ``on_fire`` is left None here; the
    daemon route wires the fire/nudge/skip audit sink so the firing modules stay
    I/O-free. Inference is the sole firing model — no explicit-rule registry.
    """
    with _state._singleton_lock:
        if _state._salience_engine is None:
            from daecore.memory import MemoryStore
            from daecore.salience.engine import SalienceEngine
            from daecore.salience.gate import GateConfig
            from daecore.salience.infer import DaemonRetrievalBackend

            config = _get_config()
            scope = _detect_scope(config.repo_root)
            sal = config.salience
            store = MemoryStore(config)
            backend = DaemonRetrievalBackend(config, scope=scope, store=store)

            _state._salience_engine = SalienceEngine(
                backend,
                scope=scope,
                gate_config=GateConfig(
                    relevance_threshold=sal.relevance_threshold,
                    observation_relevance_threshold=sal.observation_relevance_threshold,
                    advisory_token_budget=sal.advisory_token_budget,
                    budget_drip_floor_tokens=sal.budget_drip_floor_tokens,
                    budget_drip_rate_tokens_per_eval=sal.budget_drip_rate_tokens_per_eval,
                    fire_unverified=sal.fire_unverified,
                    max_fire_items=sal.max_fire_items,
                    fire_min_gap_evals=sal.fire_min_gap_evals,
                    nudge_cooldown_seconds=sal.nudge_cooldown_seconds,
                ),
                coeffs=config.spatial_bias,
            )
        return _state._salience_engine


def _start_salience_warm() -> None:
    """Best-effort background warmup of the recall path on a cold skip.

    Salience replaces the host reflex and fires every prompt; without a
    proactive warm an eager-load-off daemon would skip ``daemon_cold`` until
    some unrelated recall warmed the singletons. Spawns at most one daemon
    thread per process; errors are swallowed (warmth is best-effort, never
    fatal to a host event)."""
    with _state._singleton_lock:
        if _state._salience_warm_start_started:
            return
        _state._salience_warm_start_started = True

    def _warm():
        try:
            _get_searcher()
            _get_model()
        except Exception as exc:  # noqa: BLE001 — warmth is best-effort
            # Reset the single-start guard so a later cold skip can retry — a
            # transient warm failure must not strand salience in legacy-only
            # mode for the rest of the process lifetime.
            with _state._singleton_lock:
                _state._salience_warm_start_started = False
            print(f"daecore: salience warmup skipped ({exc})", file=sys.stderr)

    threading.Thread(target=_warm, name='daecore-salience-warm', daemon=True).start()


# ---------------------------------------------------------------------------
# Warmup and background rebuild
# ---------------------------------------------------------------------------


def _maybe_migrate_per_repo_memory(config) -> None:
    """Trigger the idempotent per-repo to user-home memory migration.

    Runs once per process start during warmup. Idempotent — the migration
    helper renames the source directory after a successful merge, so a
    second invocation finds nothing to migrate. Skipped silently when
    ``config.memory_root`` is None (means tests or scripts that opted out
    of the user-home portable store), or when ``DAECORE_DISABLE_MIGRATION=1``
    is set (belt-and-suspenders escape hatch for tests that re-import
    ``daecore.server`` and do not want migration to fire across runs).
    """
    if envconf.get('DAECORE_DISABLE_MIGRATION'):
        return
    home = getattr(config, 'memory_root', None)
    if home is None:
        return
    repo_root = getattr(config, 'repo_root', None)
    if repo_root is None:
        return
    repo_path = Path(repo_root).resolve()
    home_path = Path(home).expanduser()
    per_repo_memory = (repo_path / '.daecore' / 'memory').resolve()
    if not per_repo_memory.is_dir():
        return
    if home_path.resolve() == per_repo_memory:
        # Pathological: home dir IS the per-repo dir; do not self-migrate.
        return
    source_scope = _detect_scope(repo_path)
    counters = migrate_per_repo_memory_if_needed(
        repo_path, home_path, source_scope=source_scope,
    )
    if counters and counters['records_added'] + counters['records_collided'] > 0:
        print(
            f"daecore: migrated per-repo memory → {home_path} "
            f"({counters['records_added']} added, "
            f"{counters['records_collided']} collisions)",
            file=sys.stderr,
        )


def _detect_scope(cwd: Path | None = None) -> str:
    """Resolve the per-record ``scope`` for memory writes initiated by an MCP tool.

    Preference order: ``.git/config`` origin URL of the server's working
    directory, falling back to the absolute working-directory path when the
    repo has no remote. The returned string is what ``MemoryRecord.scope``
    carries on records this server creates; agents can override at the tool
    entry point.
    """
    base = (cwd or Path.cwd()).resolve()
    git_dir = base / '.git'
    if git_dir.is_file():
        try:
            text = git_dir.read_text(encoding='utf-8', errors='ignore')
            prefix = 'gitdir:'
            if text.lower().startswith(prefix):
                git_dir = (base / text[len(prefix):].strip()).resolve()
        except OSError:
            git_dir = base / '.git'
    config_path = git_dir / 'config'
    try:
        import configparser
        parser = configparser.ConfigParser()
        parser.read(config_path, encoding='utf-8')
        if parser.has_section('remote "origin"'):
            url = parser.get('remote "origin"', 'url', fallback='').strip()
            if url:
                return url
    except (OSError, configparser.Error):
        pass
    return str(base.resolve())


def _resolve_active_workspace(cwd: str | None = None) -> str | None:
    """The active workspace id for ``scope='active'`` corpus recall, or None.

    PER-REQUEST cwd precedence. The daemon is a shared
    singleton serving concurrent sessions from different repos; the persisted
    ``~/.daecore/last_active.json`` pointer is a SINGLE global slot that two
    concurrent two-repo sessions clobber. When the native-free relay stamps its
    launch cwd onto a request (``params._meta.cwd``), the active workspace is
    resolved REQUEST-SCOPED from that cwd instead of the shared pointer:

      * ``cwd`` given -> the registered workspace that CONTAINS it
        (``Registry.workspace_for_path``, longest-root-wins — the same matcher
        the live watcher uses to map a changed file back to its workspace, so a
        recall issued from a SUBDIRECTORY of the repo still resolves). A cwd
        that matches NO registered workspace resolves to None and does NOT fall
        back to the pointer — falling back would reintroduce the very clobber
        this fix removes (a request from an unabsorbed repo must not silently
        inherit another session's active pointer).
      * ``cwd`` absent (cold CLI path, an old relay that does not stamp, or a
        direct call) -> the persisted pointer, exactly today's behavior.

    The pointer is read FRESH on every call (never cached into the Config
    singleton — a long-lived daemon must observe a ``daecore use`` from another
    process immediately) and validated against the live registry. An unset or
    stale pointer (workspace forgotten / renamed away / registry absent)
    resolves to None, which the recall resolver treats as the all-merged
    default rather than an error.

    Delegates the pointer path to the shared `registry.resolve_active_workspace`
    so the daemon recall path and the `remember` write-stamp path resolve the
    active workspace through one validated implementation. The cwd path is
    confined here: the registry-level `resolve_active_workspace()` stays
    pointer-only so the write-stamp axis is untouched.
    """
    from daecore.workspace.registry import load_registry, resolve_active_workspace

    if cwd:
        # Request-scoped: the cwd is authoritative for THIS request. A match
        # yields its id; no match yields None (NOT the pointer — see docstring).
        try:
            registry = load_registry()
        except ValueError:
            registry = None
        if registry is None:
            return None
        entry = registry.workspace_for_path(cwd)
        return entry.workspace_id if entry is not None else None

    return resolve_active_workspace()


def _warmup() -> None:
    """Pre-load DB + embedder + reranker so first tool call is hot.

    Strategy:
      - First-build path (no existing index): create an empty placeholder
        and build the real index in the background.
      - Existing-index path: open the searcher against the existing (possibly
        stale) index immediately, warm embedder + reranker ONNX in parallel
        (independent loads). If stale, start a background rebuild that
        writes to a temp file and atomic-swaps when complete; tool calls during
        the rebuild are served from the existing snapshot, not blocked.

      Stale index default: serve as-is until live reindex or explicit refresh.
      ``DAECORE_AUTO_REFRESH_ON_STALE=1`` opts into background stale rebuild.
      ``DAECORE_WARMUP_SKIP_REBUILD=1`` keeps the old debug opt-out explicit.

    ``_get_searcher`` always auto-rebuilds on ``SchemaMismatchError``
    regardless of this setting — that is a correctness gate, not a
    freshness preference.
    """
    t_total = time.perf_counter()

    t = time.perf_counter()
    config = _get_config()
    _profile('config_load', (time.perf_counter() - t) * 1000)
    # Per-repo memory migration runs once per process start. Idempotent;
    # detects ``<repo_root>/.daecore/memory/`` and merges into the user-home
    # memory store (config.memory_root). Unset DAECORE_MEMORY_HOME or a
    # missing per-repo dir is a no-op. Failures here must not block
    # warmup — log and proceed.
    try:
        t = time.perf_counter()
        _maybe_migrate_per_repo_memory(config)
        _profile('migration', (time.perf_counter() - t) * 1000)
    except Exception as e:  # pragma: no cover — defensive
        print(f"daecore: per-repo memory migration skipped: {e}",
              file=sys.stderr)
    skip = bool(envconf.get('DAECORE_WARMUP_SKIP_REBUILD'))
    t = time.perf_counter()
    is_first_build = not Path(config.index_path).exists()
    _profile('index_path_check', (time.perf_counter() - t) * 1000)

    if is_first_build:
        # No prior snapshot to serve from, so instead of blocking every query
        # on the full cold embed (slow for a many-doc first index), pre-create
        # an EMPTY index (instant) and build the real one in the background,
        # atomic-swapping it in when done. Queries meanwhile open the empty
        # index and return empty results + a 'building' health status rather
        # than hanging on ``_rebuild_lock``.
        print(
            "daecore: first-build (no existing index); serving empty index "
            "while building in the background...",
            file=sys.stderr,
        )
        t = time.perf_counter()
        _start_background_first_build(config)
        _profile('first_build_dispatch', (time.perf_counter() - t) * 1000)
        is_stale = False
    else:
        t = time.perf_counter()
        is_stale = _index_is_stale(config)
        _profile('stale_check', (time.perf_counter() - t) * 1000)

    _profile_state(first_build=is_first_build, stale=is_stale, skip=skip)

    # Suppress the lazy stale-check inside ``_get_searcher`` — staleness is
    # owned by this function from here on out.
    with _state._singleton_lock:
        _state._stale_check_done = True

    t = time.perf_counter()
    searcher = _get_searcher()
    _profile('searcher_open', (time.perf_counter() - t) * 1000)

    rerank_mode, rerank_eager = _resolve_rerank_eager()
    _profile_state(
        rerank_eager=rerank_eager, rerank_mode=rerank_mode or 'off',
    )

    # Parallel ONNX init: embedder warmup || reranker init (when eager).
    # Independent loads, no shared state. Cuts warmup from sum-of-loads
    # to max-of-loads when both run.
    embed_err: list[BaseException] = []
    rerank_err: list[BaseException] = []
    embed_dt: list[float] = [0.0]
    rerank_dt: list[float] = [0.0]

    def _track_embed() -> None:
        t0 = time.perf_counter()
        try:
            _embed("warmup")
        except BaseException as e:  # noqa: BLE001 — surface, don't crash
            embed_err.append(e)
        embed_dt[0] = (time.perf_counter() - t0) * 1000

    def _track_rerank() -> None:
        t0 = time.perf_counter()
        if not rerank_eager:
            # Stage still emitted (with 0.0ms) so the trace shape stays
            # stable for grep / dashboards; pair with the state line above
            # to disambiguate skipped from instant.
            rerank_dt[0] = (time.perf_counter() - t0) * 1000
            return
        try:
            if searcher is not None:
                searcher._init_reranker()
        except BaseException as e:  # noqa: BLE001
            rerank_err.append(e)
        rerank_dt[0] = (time.perf_counter() - t0) * 1000

    t_parallel = time.perf_counter()
    t_embed = threading.Thread(target=_track_embed, name='daecore-embedder-warmup')
    t_rerank = threading.Thread(target=_track_rerank, name='daecore-reranker-warmup')
    t_embed.start()
    t_rerank.start()
    t_embed.join()
    t_rerank.join()
    _profile('embedder_warmup', embed_dt[0])
    _profile('reranker_warmup', rerank_dt[0])
    _profile('parallel_block', (time.perf_counter() - t_parallel) * 1000)

    if embed_err:
        # Embedder is on the critical path; lazy retry on first tool call.
        print(f"daecore: embedder warmup failed ({embed_err[0]})", file=sys.stderr)
    if rerank_err:
        # Reranker is best-effort; the early-exit path skips it anyway.
        print(f"daecore: reranker warmup failed ({rerank_err[0]})", file=sys.stderr)

    # Existing stale snapshots serve as-is by default. Operators who explicitly
    # opt into AUTO_REFRESH get a temp-file rebuild + atomic swap; ordinary
    # recall/read access does not start rebuild work.
    if is_stale and not is_first_build:
        if envconf.get('DAECORE_AUTO_REFRESH_ON_STALE') and not skip:
            print(
                "daecore: index stale; rebuilding in background because "
                "DAECORE_AUTO_REFRESH_ON_STALE=1 (serving existing snapshot "
                "until swap)...",
                file=sys.stderr,
            )
            t = time.perf_counter()
            _start_background_rebuild("warmup_stale_index_opt_in")
            _profile('background_rebuild_dispatch', (time.perf_counter() - t) * 1000)
        else:
            print(
                "daecore: WARNING — index is stale; serving as-is per "
                f"{'DAECORE_WARMUP_SKIP_REBUILD=1' if skip else 'default no-auto-refresh'}. "
                "Call `refresh_archive` "
                "(MCP) or `daecore refresh` (CLI) when ready.",
                file=sys.stderr,
            )

    _profile('total', (time.perf_counter() - t_total) * 1000)


def _start_background_rebuild(reason: str) -> bool:
    """Start one existing-index rebuild thread, if one is not already running."""
    with _state._singleton_lock:
        if _state._background_rebuild_in_progress:
            return False
        _state._background_rebuild_in_progress = True
    threading.Thread(
        target=_background_rebuild_worker,
        name='daecore-rebuild',
        daemon=True,
    ).start()
    _profile_state(background_rebuild_started=reason)
    return True


def _background_rebuild_worker() -> None:
    """Run an atomic rebuild and clear the duplicate-dispatch guard."""
    swapped = False
    try:
        swapped = bool(_background_rebuild_and_swap())
    finally:
        with _state._singleton_lock:
            _state._background_rebuild_in_progress = False
            if not swapped:
                _state._stale_check_done = False


def index_build_in_progress() -> bool:
    """True while the initial cold index build runs in the background."""
    with _state._singleton_lock:
        return _state._first_build_in_progress


def _kick_off_first_build_locked(config) -> None:
    """Create the empty placeholder + spawn the background build.

    **Caller MUST hold ``_rebuild_lock``.** The placeholder creation AND the
    flag publish both happen under that lock so a concurrent ``_get_searcher``
    (which re-checks ``_stale_check_done`` under the same lock) can never
    observe placeholder-exists with the stale flag still unset and fire a
    second synchronous build. Idempotent: the existence check guards re-entry
    when warmup and a query race to start the first build.

    The empty placeholder lets ``_get_searcher`` open a valid 0-chunk searcher
    immediately, so queries during the cold first build return empty (with a
    'building' health status) instead of blocking for the full embed. The
    populated index atomic-swaps in via ``_background_rebuild_and_swap``.
    """
    if not Path(config.index_path).exists():
        conn = storage.open_db(config.index_path)
        try:
            storage.init_schema(
                conn, embed_dim=storage.infer_embed_dim(config.embedder_model),
            )
        finally:
            conn.close()
    with _state._singleton_lock:
        if _state._first_build_in_progress:
            return  # a sibling caller already started it
        _state._first_build_in_progress = True
        # The empty placeholder is intentional — suppress the lazy stale-check
        # so ``_get_searcher`` opens it rather than racing a synchronous rebuild.
        _state._stale_check_done = True
    threading.Thread(
        target=_background_first_build,
        name='daecore-first-build',
        daemon=True,
    ).start()


def _start_background_first_build(config) -> None:
    """Warmup (eager) entry: acquire ``_rebuild_lock`` then kick off the build.

    The lazy/default path runs the same kick-off from inside ``_get_searcher``
    (already holding ``_rebuild_lock``), so the async first build engages
    regardless of ``DAECORE_EAGER_LOAD``.
    """
    with _state._rebuild_lock:
        _kick_off_first_build_locked(config)


def _background_first_build() -> None:
    """Populate a temp index + atomic-swap it over the empty placeholder.

    Reuses ``_background_rebuild_and_swap`` (build into temp, swap into place);
    its empty-swap guard refuses 0-over-populated only, so swapping a populated
    index over our empty placeholder is allowed. Always clears the in-progress
    flag (even on failure); on a failed/aborted swap it also reopens the lazy
    stale-check so the next query retries instead of serving the empty
    placeholder forever (indistinguishable from a genuinely empty corpus).
    """
    swapped = False
    try:
        swapped = bool(_background_rebuild_and_swap())
    finally:
        with _state._singleton_lock:
            _state._first_build_in_progress = False
            if not swapped:
                _state._stale_check_done = False
        print(
            "daecore: first-build complete (index ready)" if swapped
            else "daecore: first-build did NOT populate the index; serving "
                 "empty, will retry on the next query",
            file=sys.stderr,
        )


def _background_rebuild_and_swap() -> bool:
    """Rebuild into a temp file, then atomic-swap into place. Returns True only
    when the populated index was swapped in (False on any abort/failure).

    Holds ``_state._singleton_lock`` only for the brief swap window; the
    rebuild itself runs without blocking tool calls. The existing
    ``_state._searcher`` serves queries from the on-disk snapshot until the
    swap completes, at which point ``_state._searcher`` is closed + cleared
    so the next ``_get_searcher`` reopens against the swapped-in index.
    """
    from daecore.retrieval.indexer import build_index_into  # local import: avoid module-load cost

    config = _get_config()
    src_path = Path(config.index_path)
    temp_path = src_path.with_suffix(src_path.suffix + '.rebuild')

    # Stage the embedder (first-run ~150MB download for non-native ONNX
    # encoders) BEFORE acquiring _rebuild_lock. The build below also constructs
    # the embedder, but _get_searcher takes _rebuild_lock on the request path —
    # holding it across a cold model download would stall foreground recalls.
    # Idempotent + serialized by its own lock; no-op for native/cached models.
    try:
        from daecore.inference.model_registry import register_embed_model
        register_embed_model(config.embedder_model)
    except Exception:  # noqa: BLE001 — staging errors resurface in the build
        pass

    # Hold the rebuild lock for build + swap so a concurrent refresh_archive
    # cannot race the file replace (lock ordering: _rebuild_lock then
    # _singleton_lock, identical in refresh_archive).
    with _state._rebuild_lock:
        if temp_path.exists():
            # Orphan from a prior crashed rebuild; safe to remove.
            try:
                temp_path.unlink()
            except OSError as e:
                print(
                    f"daecore: background rebuild aborted "
                    f"(cannot clear orphan {temp_path}: {e})",
                    file=sys.stderr,
                )
                return False

        t0 = time.perf_counter()
        try:
            # Rebuild EVERY registered workspace into the temp file through the
            # SOLE build core (via build_index_into). A single-repo user is the
            # N=1 workspace, so there is no separate single-repo build path. The
            # surrounding swap + empty-guard own atomicity; build_index_into
            # warm-caches embeddings from the live index so a rebuild doesn't
            # cold re-embed every workspace.
            result = build_index_into(config, str(temp_path))
        except Exception as e:  # noqa: BLE001
            print(
                f"daecore: background rebuild failed ({e}); "
                "existing index unchanged",
                file=sys.stderr,
            )
            if temp_path.exists():
                try:
                    temp_path.unlink()
                except OSError:
                    pass
            return False

        # Empty-swap guard. ``build_index_into`` skips ``build_index``'s
        # EmptyRebuildError gate (caller manages atomicity), so re-apply
        # that contract here: refuse to swap a 0-chunk index over a
        # populated one. A typo'd source path or a missing-on-boot synced
        # corpus dir during startup would otherwise wipe a working index
        # silently. Override with ``DAECORE_ALLOW_EMPTY_REBUILD=1``.
        from daecore.retrieval.indexer import _existing_index_is_populated  # noqa: PLC0415
        if (
            result.get('chunk_count', 0) == 0
            and _existing_index_is_populated(str(src_path))
            and not envconf.get('DAECORE_ALLOW_EMPTY_REBUILD')
        ):
            print(
                "daecore: background rebuild produced 0 chunks against a "
                "populated index — refusing to swap. Likely cause: a typo "
                "in ``[[sources]]``, a too-restrictive glob, or a moved "
                "corpus directory. Run `daecore stats` to inspect the "
                "current index. Set DAECORE_ALLOW_EMPTY_REBUILD=1 to force.",
                file=sys.stderr,
            )
            try:
                temp_path.unlink()
            except OSError:
                pass
            return False

        # Swap window: close searcher (releases SQLite handle), atomic-
        # replace, null the singleton. ``_get_searcher`` lazy-reopens.
        with _state._singleton_lock:
            if _state._searcher is not None:
                _state._searcher.close()
                _state._searcher = None
            try:
                os.replace(str(temp_path), str(src_path))
            except OSError as e:
                print(
                    f"daecore: index swap failed ({e}); "
                    "restart daecore-mcp to recover",
                    file=sys.stderr,
                )
                if temp_path.exists():
                    try:
                        temp_path.unlink()
                    except OSError:
                        pass
                return False

        dt = time.perf_counter() - t0
        print(
            f"daecore: background rebuild + swap complete in {dt:.1f}s",
            file=sys.stderr,
        )
        return True
