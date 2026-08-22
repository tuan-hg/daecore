"""Singleton access, warmup, and background-rebuild for the MCP server process.

This module is the deepest layer in the server decomposition. Watcher helpers,
tool handlers, and search-path code all call the getters here. State lives in
``daecore.server._state`` — a shared namespace that both this module and
``daecore.server.__init__`` import from, avoiding any circular dependency.

Locking order (always acquire in this sequence to avoid deadlock):
    ``_state._rebuild_lock`` → ``_state._model_build_lock`` →
    ``_state._singleton_lock``
"""
from __future__ import annotations

import sys
import threading
import time

from daecore import envconf, storage
from daecore.config import Config
from daecore.observability import profile_io as _profile_io
from daecore.retrieval.indexer import (
    _index_is_stale,
    make_embedder,
    query_path_providers,
)
from daecore.retrieval.searcher import SemanticSearcher
from daecore.server import _state  # noqa: PLC0415 — submodule, no circular risk
from daecore.server.scoping import (
    _resolve_active_workspace,  # noqa: F401 — re-exported via daecore.server
)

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
    (empty string when unset) and ``eager`` is True only when the recall path
    consumes the cross-encoder (``'replace'``). ``DAECORE_EAGER_LOAD`` decides
    whether startup invokes warmup at all. An explicit eager-load opt-out or a
    best-effort warmup failure leaves the first reranked recall to initialize
    the model through ``searcher._init_reranker`` at point of use.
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



def _get_config() -> Config:
    with _state._singleton_lock:
        if _state._config is None:
            # Resolve the SERVER's config: in global multi-workspace mode this is
            # daecore's own global config + index + index-matched embedder, not
            # the workspace that launched the daemon. Resolution is lazy so a
            # side-by-side candidate can be imported before an old updater runs
            # the authority migration; actual boot and every config consumer still
            # fail closed. Single-repo mode (no registry) is identical to
            # `load_config()`.
            from daecore.config import _load_daemon_config
            _state._config = _load_daemon_config()
        return _state._config


def _get_memory_store():
    """Lazy canonical store and encrypted projection-outbox drainer."""
    from daecore.security.lock_state import assert_unlocked

    assert_unlocked()
    with _state._singleton_lock:
        if _state._memory_store is None:
            from daecore.memory.store import MemoryStore
            cfg = _get_config()
            ms = MemoryStore(cfg)
            # Write-time near-duplicate gate. DEFAULT-ON: arm the engine's
            # probe unless the operator disabled `[memory] near_dup_dedup`.
            # When disabled the engine never consults the probe (zero behavior
            # change); when enabled, the probe shares the daemon's hot searcher +
            # embedder so the suppress/reinforce decision is in-process.
            mem_cfg = getattr(cfg, 'memory', None)
            if mem_cfg is not None and getattr(mem_cfg, 'near_dup_dedup', False):
                configure_probe = getattr(ms, 'configure_near_duplicate_probe', None)
                if callable(configure_probe):
                    configure_probe(
                        threshold=float(mem_cfg.near_dup_threshold),
                        probe=_make_near_dup_probe(),
                    )
            _state._memory_store = ms
            # The projector owns a separate SQLCipher connection so the live
            # write transaction is never shared with the polling worker.
            from daecore.store.outbox import OutboxDrainer
            _state._outbox_drainer = OutboxDrainer(
                ms.backend.projection_worker_backend(),
                project=_sync_record_index,
                remove=_remove_record_from_index,
            )
        return _state._memory_store


def _notify_projection_drainer() -> None:
    with _state._singleton_lock:
        drainer = _state._outbox_drainer
    if drainer is not None:
        drainer.notify()


def _make_near_dup_probe():
    """Build the near-duplicate probe closure for the engine.

    Returns ``Callable[[str], tuple[str, float] | None]``: embed the incoming
    content, rank the current projected memory rows (never corpus) against it,
    and return the nearest row's ``(memory_id, cosine)`` or
    None. The ranking is SCOPED to the memory rows rather than cut out of a
    global one, so a corpus-dominated index cannot hide the true nearest memory
    row behind rows the gate does not consider.
    The cosine is the RAW dense similarity (``1 - cosine_distance`` in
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
            # Dormancy removes a record from the active working set, not from
            # identity, and the membership gate is structural only — every
            # current projected row is here, so relearning the same insight
            # cannot create a twin beside the sleeping original.
            rowids = searcher._rowids_for_memory()
            if not rowids:
                return None
            embedding = list(model.embed([storage.EMBED_QUERY_PREFIX + content]))[0]
            # Rank WITHIN the memory rows. A global ranking cut to the memory
            # count answers a different question: on a corpus-dominated index
            # the nearest memory row can sit past that depth and the probe
            # would report no match while a near-duplicate existed.
            dense = searcher._dense_retrieve_within(embedding, rowids, top_n=1)
            if not dense:
                return None
            best_rowid, best_cosine = int(dense[0][0]), float(dense[0][1])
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
    from daecore.storage import index_generations as gens

    cfg = _get_config()
    db_path = str(cfg.index_path)
    from daecore.store.outbox import ProjectionDeferred

    # Check under the same publication lease used by full builds. If no index
    # exists yet, leave the obligation pending: a first build may already have
    # passed its memory snapshot, so acknowledging here could lose the record
    # when that build publishes.
    with gens.generation_lease(cfg.index_path):
        if not gens.index_exists(cfg.index_path):
            raise ProjectionDeferred('no serving index exists yet')
    # index_exists resolves the pointer: the generational layout retires the
    # bare index.db, so a raw Path(db_path).exists() gate would always be False
    # once a build has gone generational.
    # parallel=None → embed in-process on the drainer thread, reusing the
    # daemon's already-loaded model. parallel=1 spawned a fastembed worker
    # PER record (subprocess + ONNX reload each time) and — fatally for custom
    # encoders like gte — the worker can't see the runtime add_custom_model
    # registration, so every remember() under gte would raise "not supported".
    embedding = _get_model().embed([record.content], batch_size=1, parallel=None)
    vec = next(iter(embedding))
    vec = vec.tolist() if hasattr(vec, 'tolist') else list(vec)
    with gens.generation_lease(cfg.index_path):
        if not gens.index_exists(cfg.index_path):
            raise ProjectionDeferred('serving index disappeared before projection')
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
    # hand over a half-replaced reference; invalidate outside the lock.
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
    from daecore.storage import index_generations as gens

    cfg = _get_config()
    db_path = str(cfg.index_path)
    from daecore.store.outbox import ProjectionDeferred

    with gens.generation_lease(cfg.index_path):
        if not gens.index_exists(cfg.index_path):
            raise ProjectionDeferred('no serving index exists yet')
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
    """Keep current memory projected for query-time filtering."""

    if not record.is_current:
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
    # Warm path must be genuinely local. Model staging may consult the Hugging
    # Face cache/network, so doing it before this singleton check turns every
    # query into a potential I/O operation even when the model is already live.
    with _state._singleton_lock:
        if _state._model is not None:
            return _state._model

    cfg = _get_config()
    # Stage the model (first-run ~150MB download/copy for non-native ONNX
    # encoders) OUTSIDE every lock this process reads on the request path.
    # `wait=False`: when another thread is already downloading, report that
    # rather than park here — a caller under the MCP tool deadline would
    # otherwise sit out a multi-minute first-run download and time out.
    # No-op for native/cached models.
    from daecore.inference.model.registry import (
        ModelStagingInProgress,
        register_embed_model,
    )
    try:
        register_embed_model(cfg.embedder_model, wait=False)
    except ModelStagingInProgress:
        raise
    except TimeoutError:
        # The bundle may be ready, but serving it without a published owner
        # lets the collector remove it. Refuse this attempt quickly instead of
        # re-entering the waiting construction path under the tool deadline.
        raise
    except Exception:  # noqa: BLE001 — staging errors resurface in construction
        pass
    # Construction takes the dedicated build lock, NEVER the singleton lock:
    # `make_embedder` re-enters staging (and waits there), so holding
    # `_singleton_lock` across it would stall every reader of that lock —
    # the warm-admission gate and the daemon's readiness path included —
    # for the length of a cold download. Double-checked publish, so a
    # thread that waited out a sibling's construction reuses its result.
    with _state._model_build_lock:
        with _state._singleton_lock:
            if _state._model is not None:
                return _state._model
        # The query-time embedder must use the same authority-resolved model
        # as the indexer; otherwise queries vectorize with bge-base
        # while the index was built with a LoRA (or vice-versa) and recall
        # collapses.
        model = make_embedder(
            providers=query_path_providers(),
            model_id=cfg.embedder_model,
        )
        with _state._singleton_lock:
            if _state._model is None:
                _state._model = model
            return _state._model


def _resident_delta_embedder():
    """Daemon-resident corpus-embedding session for watched-file deltas.

    One reusable session serves every incremental file change instead of a
    multi-second cold load per changed file. Keyed by the active profile's
    corpus placement, so a placement change rebuilds it; gated by the shared
    circuit breaker, so a suspect corpus-embedding role refuses the session
    (the watcher defers the work) instead of re-running a failing device.
    Raises when construction fails or the breaker is open; the caller treats
    that as a deferred delta, never a crash.
    """
    from daecore.inference.profile import ModelRole, circuit, placement
    from daecore.inference.providers import _embedder_providers

    corpus = placement(ModelRole.CORPUS_EMBEDDING)
    key = (corpus.realization, tuple(corpus.provider_chain))
    if not circuit.should_attempt(ModelRole.CORPUS_EMBEDDING):
        snapshot = circuit.snapshot(ModelRole.CORPUS_EMBEDDING)
        with _state._singleton_lock:
            _state._delta_embedder = None
            _state._delta_embedder_key = None
        raise circuit.ResidencyRefused(
            f'corpus embedding is {snapshot.state} '
            f'({snapshot.last_failure_reason}); deferring live updates'
        )
    with _state._singleton_lock:
        if _state._delta_embedder is not None and _state._delta_embedder_key == key:
            return _state._delta_embedder
    cfg = _get_config()
    with _state._model_build_lock:
        with _state._singleton_lock:
            if (
                _state._delta_embedder is not None
                and _state._delta_embedder_key == key
            ):
                return _state._delta_embedder
        try:
            model = make_embedder(
                providers=_embedder_providers(),
                model_id=cfg.embedder_model,
            )
        except Exception as exc:
            circuit.note_failure(
                ModelRole.CORPUS_EMBEDDING,
                f'resident session construction failed: '
                f'{type(exc).__name__}: {exc}',
            )
            # ResidencyRefused = "already fed the breaker": the embed path
            # re-raises it without a second note_failure.
            raise circuit.ResidencyRefused(
                f'resident session construction failed: '
                f'{type(exc).__name__}: {exc}'
            ) from exc
        with _state._singleton_lock:
            _state._delta_embedder = model
            _state._delta_embedder_key = key
            return _state._delta_embedder


class ResidentDeltaEmbedderHandle:
    """Lazy handle to the daemon's resident corpus-embedding session.

    The watcher hands this to every delta so the session — a multi-second
    cold model load — is resolved only when a delta actually has chunks to
    embed. A deletion, rename, or unchanged-content event never constructs
    a session and never touches the circuit breaker. Resolution happens per
    embed call, so a placement change or a breaker-retired session between
    batches picks up the current residency decision.
    """

    def embed(self, texts, **kwargs):
        return _resident_delta_embedder().embed(texts, **kwargs)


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
    from daecore.security.lock_state import assert_unlocked
    from daecore.storage import index_generations as gens

    assert_unlocked()

    config = _get_config()

    with _state._singleton_lock:
        if _state._searcher is not None:
            # Out-of-process generation flip check: a CLI refresh installs a
            # new generation by pointer flip while this process serves the old
            # file. The pointer stat is the cheap change token; on change,
            # drop the searcher and fall through to reopen the new
            # generation. Without a pointer (direct isolated database) the token is
            # constant, and a None recorded token (searcher injected without
            # going through the publish path) disables the check — either way
            # this stays the plain fast path.
            recorded = _state._searcher_generation_token
            if recorded is None or recorded == gens.generation_token(config.index_path):
                return _state._searcher
            _state._searcher.close()
            _state._searcher = None
            _state._searcher_generation_token = None
            _state._stale_check_done = True  # freshly installed, not stale

    # Build path: serialise concurrent index replacement via ``_rebuild_lock``.
    # Existing-index reads never run an in-place rebuild. A stale snapshot is
    # served immediately; rebuilds happen through live reindex, explicit
    # refresh_archive, CLI refresh, or the explicit AUTO_REFRESH opt-in.
    # Acquire the rebuild lock OUTSIDE the singleton lock to match the ordering
    # used by ``_background_rebuild_and_swap`` and ``refresh_archive``.
    needs_build = (
        not gens.index_exists(config.index_path)
        or (not _state._stale_check_done and _index_is_stale(config))
    )
    if needs_build:
        with _state._rebuild_lock:
            if not gens.index_exists(config.index_path):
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
    # atomically. Schema/embedder drift is identified here and refused below;
    # everything else propagates unchanged.
    index_drift_error: storage.SchemaMismatchError | storage.EmbedderMismatchError | None = None
    with _state._singleton_lock:
        if _state._searcher is not None:
            return _state._searcher
        for _attempt in range(3):
            # Bind the cache token to the exact generation being opened.  A
            # CLI refresh can flip the pointer while SemanticSearcher is
            # constructing; recording a post-construction token would then
            # permanently label the old connection as the new generation.
            try:
                snapshot = gens.capture_generation_snapshot(
                    config.index_path,
                    max_attempts=1,
                )
            except gens.GenerationSnapshotChangedError:
                continue
            opening_token = snapshot.token
            db_path = str(snapshot.path)
            try:
                searcher = SemanticSearcher(
                    db_path,
                    embedder_model=config.embedder_model,
                    reranker_model=config.reranker_model,
                )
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
                break
            if opening_token != gens.generation_token(config.index_path):
                searcher.close()
                continue
            _state._searcher = searcher
            _state._searcher_generation_token = opening_token
            return _state._searcher
        else:
            raise RuntimeError(
                'index generation changed repeatedly while opening; retry the request'
            )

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


def _content_serving_cold() -> str | None:
    """Name the cold component blocking sub-deadline recall serving, or None.

    The admission counterpart of :func:`_recall_path_is_warm`, read by the MCP
    tool guard (``tool_runtime._assert_content_path_warm``): while a component
    is cold, a recall admitted onto the request path pays that component's
    cold ONNX load inside the tool deadline. Under CPU contention the load can
    exceed the deadline, and the post-timeout watchdog then hard-exits the
    daemon MID-LOAD — discarding the partial warm-up, so the next call finds
    a cold daemon again and the cycle repeats. Refusing fast instead keeps
    the daemon alive while warm-up proceeds off the request path.

    Components:
      - ``'recall-path'``: the embedder/searcher singletons are not published.
      - ``'reranker'``: rerank is enabled and the session is neither primed
        nor in the failed/backoff state. This covers BOTH the
        construct-inline hazard (no init attempt yet) and the first-inference
        hazard: a constructed-but-unprimed session is invoked by ``_rerank``,
        and on accelerator providers the first inference pays the deferred
        graph/kernel work — the same multi-second cost as construction.
        A FAILED reranker (``_reranker_failed_at`` set) admits recall: the
        search path serves fusion-only (its designed fallback) and
        ``_init_reranker``'s own backoff governs the retry.

    Never loads anything itself (None checks + attribute reads only), and any
    introspection surprise reads as warm — this feeds an availability gate,
    not a security gate.
    """
    with _state._singleton_lock:
        model = _state._model
        searcher = _state._searcher
    if model is None or searcher is None:
        return 'recall-path'
    try:
        if (searcher._rerank_requested()
                and not searcher._reranker_warmed
                and searcher._reranker_failed_at is None):
            return 'reranker'
    except Exception:  # noqa: BLE001 — availability gate; unknown state reads warm
        return None
    return None


def _get_salience_engine():
    """Lazily build the daemon's singleton ``SalienceEngine``.

    Wires the live in-process retrieval (corpus + generated memory) through one
    shared installation-global ``MemoryStore``, the corpus-only workspace
    posture for fail-closed isolation, the
    gate config mapped from ``[salience]`` (including the generic adoption-nudge
    cooldown), and the coordinate-bias coefficients. ``on_fire`` is left None here; the
    daemon route wires the fire/nudge/skip audit sink so the firing modules stay
    I/O-free. Inference is the sole firing model — no explicit-rule registry.
    """
    from daecore.security.lock_state import assert_unlocked

    assert_unlocked()
    with _state._singleton_lock:
        if _state._salience_engine is None:
            from daecore.salience.engine import SalienceEngine
            from daecore.salience.gate import GateConfig
            from daecore.salience.infer import DaemonRetrievalBackend

            config = _get_config()
            sal = config.salience
            store = _get_memory_store()
            # The shared searcher + embedding singletons give the salience
            # memory channel the SAME rank-preserving hybrid contract as
            # reactive recall; without them the backend degrades to the
            # labeled lexical fallback instead of silently changing score
            # meaning.
            backend = DaemonRetrievalBackend(
                config, store=store,
                searcher_provider=_get_searcher,
                embed_provider=_embed,
            )

            _state._salience_engine = SalienceEngine(
                backend,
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
            searcher = _get_searcher()
            _get_model()
            # Prime the reranker off the request path too: the warm-admission
            # gate refuses recalls while the session is neither primed nor
            # failed, so this thread owns construction AND the prime. A
            # failed prime tears down into the failed/backoff state, which
            # the gate reads as serve-fusion-only.
            if searcher is not None and searcher._rerank_requested():
                searcher._warm_reranker()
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

    ``_get_searcher`` refuses schema or embedder drift and directs the
    operator to an explicit refresh; a read request never repairs the index.
    """
    t_total = time.perf_counter()

    t = time.perf_counter()
    config = _get_config()
    _profile('config_load', (time.perf_counter() - t) * 1000)
    skip = bool(envconf.get('DAECORE_WARMUP_SKIP_REBUILD'))
    t = time.perf_counter()
    from daecore.storage import index_generations as gens
    # Resolve the pointer: the generational layout retires the bare index.db, so
    # a raw exists-check would report is_first_build=True on every daemon start
    # and dispatch a needless full-corpus rebuild each boot.
    is_first_build = not gens.index_exists(config.index_path)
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

    # Parallel ONNX init: embedder warmup || reranker session construction
    # (when eager). The reranker inference probe runs only after both threads
    # settle so two accelerator executions do not compete during startup.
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
    parallel_dt = (time.perf_counter() - t_parallel) * 1000

    rerank_prime_dt = 0.0
    if rerank_eager and searcher is not None and not rerank_err:
        t0 = time.perf_counter()
        try:
            # Constructing an ONNX session is not sufficient on providers
            # that defer graph/kernel work to first inference. Execute a
            # synthetic representative batch after embedder warmup so eager
            # load removes the first-real-recall penalty without competing
            # accelerator work.
            searcher._warm_reranker()
        except BaseException as e:  # noqa: BLE001
            rerank_err.append(e)
        rerank_prime_dt = (time.perf_counter() - t0) * 1000

    _profile('embedder_warmup', embed_dt[0])
    _profile('reranker_init', rerank_dt[0])
    _profile('parallel_block', parallel_dt)
    _profile('reranker_prime', rerank_prime_dt)
    _profile('reranker_warmup', rerank_dt[0] + rerank_prime_dt)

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
        swapped = _run_automatic_index_build()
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
    from daecore.storage import index_generations as gens

    if not gens.index_exists(config.index_path):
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

    The lazy/opt-out path runs the same kick-off from inside ``_get_searcher``
    (already holding ``_rebuild_lock``), so the async first build engages
    regardless of ``DAECORE_EAGER_LOAD``.
    """
    with _state._rebuild_lock:
        _kick_off_first_build_locked(config)


def _background_first_build() -> None:
    """Populate a temp index + atomic-swap it over the empty placeholder.

    Reuses ``_background_rebuild_and_swap`` (build into temp, swap into place);
    its empty-swap guard refuses 0-over-populated only, so swapping a populated
    index over the empty placeholder is allowed. Always clears the in-progress
    flag (even on failure); on a failed/aborted swap it also reopens the lazy
    stale-check so the next query retries instead of serving the empty
    placeholder forever (indistinguishable from a genuinely empty corpus).
    """
    swapped = False
    try:
        swapped = _run_automatic_index_build()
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


def _run_automatic_index_build() -> bool:
    """Run one daemon-owned build only while background mutation is admitted."""
    from daecore.daemon.maintenance.quiescence import background_mutation_unit

    with background_mutation_unit("automatic-index-build") as admitted:
        if not admitted:
            return False
        return bool(_background_rebuild_and_swap())


def _background_rebuild_and_swap(config_override=None) -> bool:
    """Gate every automatic build on the cross-process generation lease.

    A daemon never self-fences. Before taking the lease, resolve the build
    residency: a rebuild the residency decision rules `offline-required` is
    DEFERRED to an operator `daecore refresh` (which enters the exclusive
    maintenance fence) rather than forced from inside the live daemon. The
    deferral is recorded durably and cleared on the next successful automatic
    build. The residency decision never raises; the kernel-raised escalation is
    a mid-build backstop caught below.
    """
    from daecore.inference.residency import (
        ResidencyEscalationRequired,
        ResidencyMode,
    )
    from daecore.operations.resource_posture import (
        clear_daemon_residency_skip,
        decide_daemon_build_residency,
        record_daemon_residency_skip,
    )
    from daecore.retrieval.build.vectors import BuildCancelled
    from daecore.storage import index_generations as gens

    config = config_override if config_override is not None else _get_config()
    decision = decide_daemon_build_residency(config)
    if decision.mode is ResidencyMode.OFFLINE_REQUIRED:
        # A daemon never self-fences: record the deferral and wait for an
        # operator refresh. This is not a build failure — no error reindex
        # event is appended for it.
        skip_recorded = record_daemon_residency_skip(config, decision)
        if not skip_recorded:
            print(
                'daecore: residency skip marker could not be recorded; '
                'status and doctor may not show this deferred rebuild',
                file=sys.stderr,
            )
        print(
            f'daecore: automatic index build deferred ({decision.reason})',
            file=sys.stderr,
        )
        return False
    try:
        with gens.generation_lease(config.index_path):
            swapped = (
                _background_rebuild_and_swap_leased()
                if config_override is None
                else _background_rebuild_and_swap_leased(config)
            )
    except gens.GenerationLeaseHeldError as exc:
        print(f'daecore: background rebuild skipped ({exc})', file=sys.stderr)
        return False
    except BuildCancelled:
        # The build yielded to a manual refresh's priority fence at a durable
        # batch boundary. Not a failure (no error reindex event), and caught
        # HERE because BuildCancelled subclasses KeyboardInterrupt — the
        # leased helper's `except Exception` classification deliberately
        # lets it through, and uncaught it would kill the rebuild thread
        # with a traceback. No retry storm follows: while the fence is up,
        # new automatic builds are refused at quiescence admission, so the
        # next attempt runs after the manual refresh completes.
        print(
            'daecore: automatic index build yielded to a manual refresh',
            file=sys.stderr,
        )
        return False
    except ResidencyEscalationRequired as exc:
        # Backstop: the build kernel resolved `offline-required` mid-build (a
        # residency change since the pre-lease check). A daemon never
        # self-fences, so record the deferral and leave the index unchanged.
        skip_recorded = record_daemon_residency_skip(config, exc.decision)
        if not skip_recorded:
            print(
                'daecore: residency skip marker could not be recorded; '
                'status and doctor may not show this deferred rebuild',
                file=sys.stderr,
            )
        print(
            f'daecore: automatic index build deferred ({exc.decision.reason})',
            file=sys.stderr,
        )
        return False
    if swapped:
        clear_daemon_residency_skip(config)
    return swapped


def _background_rebuild_and_swap_leased(config_override=None) -> bool:
    """Run the same resumable generation kernel used by operator refreshes."""
    from daecore.retrieval.indexer import _build_global_index_leased
    from daecore.workspace.registry import load_registry

    config = config_override if config_override is not None else _get_config()
    try:
        from daecore.inference.model.registry import register_embed_model

        register_embed_model(config.embedder_model)
    except Exception:  # noqa: BLE001 - build initialization reports the failure
        pass

    t0 = time.perf_counter()
    with _state._rebuild_lock:
        try:
            result = _build_global_index_leased(
                config,
                load_registry(),
                # This is the one build the manual-priority fence exists to
                # displace: automatic, daemon-owned, holding the generation
                # lease an operator refresh is waiting for.
                yield_to_manual_priority=True,
            )
        except Exception as exc:  # noqa: BLE001 - classified below for durable evidence
            from daecore.inference.residency import ResidencyEscalationRequired
            from daecore.retrieval.build.identity import BuildIdentityError
            from daecore.retrieval.build.state import BuildStateIntegrityError
            from daecore.storage.index_key import IndexKeyUnavailable

            if isinstance(exc, ResidencyEscalationRequired):
                # Not a build failure: the caller records a residency skip and a
                # daemon never self-fences. Re-raise so it is NOT logged as an
                # error reindex event.
                raise
            if isinstance(exc, IndexKeyUnavailable):
                category = "index key unavailable"
            elif isinstance(exc, BuildIdentityError | BuildStateIntegrityError):
                category = "build identity invalid"
            else:
                category = "build failed"
            try:
                from daecore.server.watcher import _append_reindex_event

                _append_reindex_event({
                    "kind": "error",
                    "source_path": "<automatic-index-build>",
                    "error": f"{category}: {type(exc).__name__}",
                    "inserted": 0,
                    "deleted": 0,
                    "unchanged": 0,
                    "chunk_count": 0,
                })
            except Exception:
                pass
            print(
                f"daecore: background {category} ({exc}); existing index unchanged",
                file=sys.stderr,
            )
            return False
        if result.get("memory_projection_degraded"):
            error_type = str(
                result.get("memory_projection_error_type") or "unknown error"
            )
            try:
                from daecore.server.watcher import _append_reindex_event

                _append_reindex_event({
                    "kind": "error",
                    "source_path": "<automatic-index-build>",
                    "error": f"memory projection degraded: {error_type}",
                    "inserted": 0,
                    "deleted": 0,
                    "unchanged": 0,
                    "chunk_count": int(result.get("chunk_count", 0)),
                })
            except Exception:
                pass
            print(
                f"daecore: background rebuild published with memory projection "
                f"degraded ({error_type})",
                file=sys.stderr,
            )
        publication_incomplete = result.get("publication_incomplete")
        if publication_incomplete:
            # NOT a build failure: the generation is served. Post-flip
            # reconciliation did not finish, so the served index is knowably
            # behind disk until a later build settles it — durable evidence,
            # because a daemon-driven build has no exit code an operator reads.
            # Checked independently of the projection above: one result can
            # carry both.
            try:
                from daecore.server.watcher import _append_reindex_event

                _append_reindex_event({
                    "kind": "error",
                    "source_path": "<automatic-index-build>",
                    "error": f"publication incomplete: {publication_incomplete}",
                    "inserted": 0,
                    "deleted": 0,
                    "unchanged": 0,
                    "chunk_count": int(result.get("chunk_count", 0)),
                })
            except Exception:
                pass
            print(
                f"daecore: background rebuild published with its publication "
                f"incomplete ({publication_incomplete})",
                file=sys.stderr,
            )
        with _state._singleton_lock:
            if _state._searcher is not None:
                _state._searcher.close()
                _state._searcher = None
                _state._searcher_generation_token = None
    print(
        f"daecore: background rebuild + install complete in "
        f"{time.perf_counter() - t0:.1f}s",
        file=sys.stderr,
    )
    return True
