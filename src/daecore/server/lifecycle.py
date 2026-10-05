"""One serving lifetime for lazy resources, background work, and shutdown."""

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from daecore import envconf
from daecore.config import Config
from daecore.inference.providers import query_path_providers
from daecore.observability import profile_io as _profile_io
from daecore.retrieval.embedders import make_embedder
from daecore.retrieval.freshness import index_is_stale
from daecore.retrieval.searcher import SemanticSearcher, resolve_rerank_mode
from daecore.storage.index import connections, errors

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
    # The same stage also lands in daemon_events.jsonl as a content-free
    # boot-lane record, so cold-start telemetry survives without the
    # profile file and Doctor can read it beside the lifecycle events.
    try:
        import os as _os

        from daecore.observability.event_log import append_daemon_event

        append_daemon_event(
            'lifecycle.boot_stage', 'info',
            pid=_os.getpid(), stage=stage, duration_ms=round(dt_ms, 1),
        )
    except Exception:  # noqa: BLE001 - telemetry never blocks warmup
        pass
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
    consumes the cross-encoder (``'replace'``). The readiness coordinator
    (``server.readiness``) drives warm-up at daemon startup. Reranker failure
    enters its qualified fusion-only fallback; failure of the critical
    embedder execution is surfaced to readiness and never deferred to the
    first recall.
    """
    mode = resolve_rerank_mode()
    return mode, mode == 'replace'


class ResidentDeltaEmbedderHandle:
    """Lazy handle to the daemon's resident corpus-embedding session.

    The watcher hands this to every delta so the session — a multi-second
    cold model load — is resolved only when a delta actually has chunks to
    embed. A deletion, rename, or unchanged-content event never constructs
    a session and never touches the circuit breaker. Resolution happens per
    embed call, so a placement change or a breaker-retired session between
    batches picks up the current residency decision.
    """

    def __init__(self, serving: ServingContext) -> None:
        self._serving = serving

    def embed(self, texts, **kwargs):
        return self._serving._resident_delta_embedder().embed(texts, **kwargs)


class ServingClosed(RuntimeError):
    """The serving lifetime has stopped accepting work."""


class ServingWarming(RuntimeError):
    """A newly acquired serving resource still needs background warm-up."""

    def __init__(self, component: str):
        super().__init__(f'{component} is warming')
        self.component = component


@dataclass(frozen=True)
class ServingSnapshot:
    """Content-free observations; reading these never constructs a resource."""

    started_mono: float
    started_wall: float
    index_path: Path | None
    embedder_resident: bool
    searcher_resident: bool
    reranker_resident: bool
    stopping: bool


class ServingContext:
    """Own lazy serving resources from construction through a completed shutdown.

    Request attribution and operation authority remain on each request. The
    resource lock order is rebuild, model construction, then publication.
    """

    def __init__(self, config: Config | None = None) -> None:
        self._config: Config | None = config
        self._model = None
        self._model_key: tuple | None = None
        from daecore.server._embedding_handoff import EmbeddingHandoff

        self._embedding_handoff = EmbeddingHandoff()
        self._model_primed = False
        self._searcher: SemanticSearcher | None = None
        self._stale_check_done: bool = False
        # Set once warm-up has sized the search envelope and scheduled the
        # first preload; a searcher reopened after that warms itself.
        self._search_warmed: bool = False
        self._delta_embedder = None
        self._delta_embedder_key: tuple | None = None
        self._searcher_generation_token: tuple[int, float, int] | None = None
        self._singleton_lock: threading.RLock = threading.RLock()
        self._memory_store = None
        self._outbox_drainer = None
        self._rebuild_lock: threading.Lock = threading.Lock()
        self._model_build_lock: threading.Lock = threading.Lock()
        self._workers_condition = threading.Condition(threading.RLock())
        self._workers: dict[str, threading.Thread] = {}
        self._active_requests = 0
        self._stopping = threading.Event()
        self._closed = False
        self._close_lock = threading.Lock()
        self._pending_close: list[object] = []
        from daecore.server.rate_limit import MCPRateLimiter
        from daecore.server.readiness import ReadinessCoordinator
        from daecore.server.watcher import WatcherService

        self.tool_limits = MCPRateLimiter()
        from daecore.server.search.link_walks import ContinuationCache

        # The walks explore_link can continue, owned by this serving lifetime.
        self.link_walks = ContinuationCache()
        self._watchers = WatcherService(self)
        self._readiness = ReadinessCoordinator(self)
        self._delta_handle = ResidentDeltaEmbedderHandle(self)
        self._attachment_executors = {}
        self._started_mono = time.monotonic()
        self._started_wall = time.time()

    @property
    def readiness(self):
        return self._readiness

    @property
    def watchers(self):
        return self._watchers

    @property
    def delta_embedder(self):
        """A lazy document encoder; unchanged files never load a model."""
        return self._delta_handle

    def snapshot(self) -> ServingSnapshot:
        # These are independent advisory facts. Do not take the construction
        # lock: health must remain responsive while a store or index opens.
        config, searcher = self._config, self._searcher
        return ServingSnapshot(
            self._started_mono, self._started_wall,
            Path(config.index_path) if config is not None else None,
            self._model is not None, searcher is not None,
            searcher is not None and searcher.reranker_status == 'warm',
            self._stopping.is_set(),
        )

    def search_capacity(self):
        from daecore.retrieval.dense import capacity_snapshot

        searcher = self._searcher
        return searcher.capacity() if searcher is not None else capacity_snapshot(None)

    def rerank_degradation(self):
        return getattr(self._searcher, 'rerank_degradation', None)

    def warmed_posture(self) -> str:
        from daecore.server.readiness import POSTURE_FULL, POSTURE_RERANKER_FALLBACK

        searcher = self._searcher
        if searcher is not None and searcher.rerank_degradation is not None:
            return POSTURE_RERANKER_FALLBACK
        return POSTURE_FULL

    def _ensure_open(self) -> None:
        if self._closed:
            raise ServingClosed('serving resources have closed')

    @contextmanager
    def request(self):
        """Keep resources alive until actual execution, including late work, ends."""
        with self._workers_condition:
            if self._stopping.is_set() or self._closed:
                raise ServingClosed('the daemon is stopping; retry after it restarts')
            self._active_requests += 1
        try:
            yield self
        finally:
            with self._workers_condition:
                self._active_requests -= 1
                self._workers_condition.notify_all()

    @contextmanager
    def index_updates(self):
        """Serialize serving-side index changes with generation replacement."""
        with self._rebuild_lock:
            self._ensure_open()
            yield

    @contextmanager
    def inspection_store(self):
        """Borrow a live store or open a temporary, strictly read-only reader."""
        from daecore.memory.store import MemoryStore, StoreNotProvisionedError

        with self._singleton_lock:
            self._ensure_open()
            store = self._memory_store
        if store is not None:
            yield store
            return
        try:
            owned = MemoryStore(self.config(), create=False, recovery_ro=True)
        except StoreNotProvisionedError:
            yield None
            return
        try:
            yield owned
        finally:
            owned.close()

    def run_background(self, name: str, operation: Callable[[], None]) -> bool:
        """Start at most one worker per name and own it until it actually ends."""
        def run() -> None:
            try:
                operation()
            finally:
                with self._workers_condition:
                    self._workers.pop(name)
                    self._workers_condition.notify_all()

        worker = threading.Thread(target=run, name=name, daemon=True)
        with self._workers_condition:
            if self._stopping.is_set() or self._closed:
                raise ServingClosed('the daemon is stopping; background work cannot start')
            if name in self._workers:
                return False
            self._workers[name] = worker
            try:
                worker.start()
            except Exception:
                if worker.ident is None:
                    self._workers.pop(name)
                raise
            return True

    def submit_attachment(self, action: str, operation: Callable) -> Future:
        """Own execution and isolate readiness waits from conversation control."""
        def run():
            with self.request():
                return operation()

        lane = 'ready' if action == 'ready' else 'control'
        with self._workers_condition:
            if self._stopping.is_set() or self._closed:
                raise ServingClosed('the daemon is stopping')
            executor = self._attachment_executors.get(lane)
            if executor is None:
                executor = ThreadPoolExecutor(
                    max_workers=16 if lane == 'ready' else 4,
                    thread_name_prefix=f'daecore-attach-{lane}',
                )
                self._attachment_executors[lane] = executor
            return executor.submit(run)

    def close(self, *, timeout: float = 10.0) -> None:
        """Stop admission and workers before closing any resource they use.

        A timeout preserves ownership and raises; a later close can finish once
        the outstanding work ends. It never turns a live worker into an orphan.
        """
        deadline = time.monotonic() + max(0.0, timeout)
        if not self._close_lock.acquire(timeout=max(0.0, timeout)):
            raise TimeoutError('another serving shutdown is still running')
        try:
            self._close(timeout=max(0.0, deadline - time.monotonic()))
        finally:
            self._close_lock.release()

    def _close(self, *, timeout: float) -> None:
        deadline = time.monotonic() + max(0.0, timeout)
        with self._workers_condition:
            if self._closed and not self._pending_close:
                return
            self._stopping.set()
            self._workers_condition.notify_all()
        self._readiness.stop()
        failures = []
        try:
            self._watchers.close(timeout=max(0.0, deadline - time.monotonic()))
        except Exception as exc:  # noqa: BLE001 untriaged
            failures.append(exc)
        # Readiness waits observe stopping on their next bounded slice.
        for executor in tuple(self._attachment_executors.values()):
            executor.shutdown(wait=False, cancel_futures=True)
        with self._workers_condition:
            while self._workers or self._active_requests:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    names = ', '.join(sorted(self._workers))
                    failures.append(TimeoutError(
                        f'serving shutdown still has {self._active_requests} request(s) and workers: {names or "none"}'
                    ))
                    break
                self._workers_condition.wait(remaining)
        if failures:
            raise ExceptionGroup('serving shutdown is incomplete; resources remain owned', failures)
        # Every executing attachment held request ownership above. Queued work
        # was canceled, so only idle worker exit remains to join now.
        for executor in self._attachment_executors.values():
            executor.shutdown(wait=True)
        self._attachment_executors.clear()
        # Accepted requests and callbacks may still need projection while they
        # finish. Stop its worker only after those producers have drained.
        drainer = self._outbox_drainer
        if drainer is not None:
            try:
                drainer.stop(timeout=max(0.0, deadline - time.monotonic()))
            except Exception as exc:  # noqa: BLE001 untriaged
                raise ExceptionGroup(
                    'serving shutdown is incomplete; resources remain owned', [exc],
                ) from None
            else:
                self._outbox_drainer = None
        with self._rebuild_lock, self._model_build_lock, self._singleton_lock:
            if not self._closed:
                seen = set()
                for resource in (self._searcher, self._memory_store, self._delta_embedder, self._model):
                    if resource is not None and id(resource) not in seen:
                        self._pending_close.append(resource)
                        seen.add(id(resource))
                self._closed = True
                self._embedding_handoff.close()
                self._searcher = self._memory_store = self._delta_embedder = self._model = None
                self._model_primed = self._search_warmed = False
                self._searcher_generation_token = self._delta_embedder_key = self._model_key = None
        pending = []
        for resource in self._pending_close:
            close = getattr(resource, 'close', None)
            if callable(close):
                try:
                    close()
                except Exception as exc:  # noqa: BLE001 untriaged
                    failures.append(exc)
                    pending.append(resource)
        self._pending_close = pending
        if failures:
            raise ExceptionGroup('serving resources could not all close', failures)

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, *_exc):
        self.close()


    # ---------------------------------------------------------------------------
    # Singleton getters
    # ---------------------------------------------------------------------------


    def config(self) -> Config:
        # Configuration is published once, by the constructor or the first load
        # below, and is never replaced or cleared, not even by close. So a
        # published value is returned without the construction lock, which
        # warm-up holds through long builds while the event loop reads
        # configuration for every request. A read that passes the open check
        # can return after close finishes; request admission, not this read,
        # keeps resources alive.
        self._ensure_open()
        config = self._config
        if config is not None:
            return config
        with self._singleton_lock:
            self._ensure_open()
            if self._config is None:
                # Resolve the SERVER's config: in global multi-workspace mode this is
                # daecore's own global config + index + index-matched embedder, not
                # the workspace that launched the daemon. Resolution is lazy so a
                # side-by-side candidate can be imported before an old updater runs
                # the authority migration; actual boot and every config consumer still
                # fail closed. Single-repo mode (no registry) is identical to
                # `load_config()`.
                from daecore.config import load_daemon_config
                self._config = load_daemon_config()
            return self._config


    def memory_store(self, *, prepare: bool = True):
        """Open canonical memory; queryless reads neither provision nor prepare projection."""
        from daecore.security.lock_state import assert_unlocked

        assert_unlocked()
        with self._singleton_lock:
            self._ensure_open()
            if self._memory_store is None:
                from daecore.memory.store import MemoryStore, StoreNotProvisionedError
                cfg = self.config()
                try:
                    ms = MemoryStore(cfg, create=prepare)
                except StoreNotProvisionedError:
                    if not prepare:
                        return None
                    raise
                # Advisory hints share the daemon's warm searcher. Disabling
                # them avoids inference; neither mode suppresses distinct text.
                mem_cfg = getattr(cfg, 'memory', None)
                if mem_cfg is not None and getattr(mem_cfg, 'similar_memory_hints', False):
                    configure_probe = getattr(ms, 'configure_similar_memory_probe', None)
                    if callable(configure_probe):
                        configure_probe(
                            threshold=float(mem_cfg.similar_memory_threshold),
                            probe=self._probe_similar_memory,
                            write_scope=self._embedding_handoff.producer,
                        )
                self._memory_store = ms
            if prepare and self._outbox_drainer is None:
                ms = self._memory_store
                cfg = self.config()
                # The projector owns a separate SQLCipher connection so the live
                # write transaction is never shared with the polling worker.
                from daecore.memory.projection_outbox import (
                    IndexQueryWithdrawalJournal,
                    OutboxDrainer,
                )
                worker_backend = ms.backend.projection_worker_backend()
                try:
                    self._outbox_drainer = OutboxDrainer(
                        worker_backend,
                        project=self._sync_record_index,
                        remove=self._remove_record_from_index,
                        withdrawal_journal=IndexQueryWithdrawalJournal(cfg.index_path),
                        withdraw_results=worker_backend.commit_query_result_link_removal,
                        classify=lambda item: self._classify_pending_record(item, worker_backend),
                        project_links=self._project_record_links_into_index,
                    )
                except BaseException:
                    worker_backend.close()
                    raise
            if prepare:
                # Construction is passive. Publish ownership before starting a
                # thread, and retry a failed start on the next admitted use.
                self._outbox_drainer.start()
            return self._memory_store


    def _classify_pending_record(self, item, reader) -> str:
        """Outbox consumer: run one record's first classification stage.

        Inference uses the warm write classifier on the drainer thread. The
        drainer owns the connection for reads and completion. The canonical
        store lock still serializes it with agent writes, and request reads
        cannot observe an intermediate worker transaction.
        """
        from daecore.memory.deferred_classification import classify_obligation

        with self._singleton_lock:
            store = self._memory_store
        if store is None:
            raise RuntimeError('the canonical store is not open')
        return classify_obligation(store, item, worker_backend=reader)

    def notify_projection(self) -> bool:
        """Wake the derived-index worker without changing canonical write truth."""
        with self._singleton_lock:
            drainer = self._outbox_drainer
        if drainer is None:
            return True
        try:
            drainer.notify()
        except Exception:  # noqa: BLE001 -- the durable outbox remains authoritative
            return False
        return True


    def _probe_similar_memory(self, content: str):
        """Use warm resources; the writer turns unavailable hints into a notice."""
        if self._stopping.is_set() or not self._model_primed:
            raise RuntimeError('similarity resources are not ready')
        # Capture published owners without loading a model or generation here.
        # Let a concurrent retirement reach the writer's optional-probe handler.
        searcher, model = self._searcher, self._model
        if searcher is None or model is None:
            raise RuntimeError('similarity resources are unavailable')
        identity = getattr(model, 'execution_identity', None)

        def save_vector(vector):
            if identity is None or getattr(model, 'execution_identity', None) != identity:
                return
            from daecore.inference.model.registry import get_embed_spec
            from daecore.memory.records.schema import memory_id

            self._embedding_handoff.put(
                content, identity, vector, dimension=get_embed_spec(self.config().embedder_model).dim,
                record_id=memory_id(content),
            )

        return searcher.probe_memory_duplicate(content, model, on_embedding=save_vector)

    def _project_record_into_index(self, record) -> None:
        """Outbox consumer: upsert one flushed memory record's index row.

        Runs on the drainer thread, never the agent's call path. Opens a short
        per-record write connection (the searcher's read connection stays
        untouched) and invalidates the searcher's rowid caches so the new row is
        immediately recallable. Raising is fine — the drainer contains it; the
        record itself is already durable and the next full reindex reconciles.
        """
        from daecore.memory import index_projection
        from daecore.storage.index import generations as gens

        cfg = self.config()
        db_path = str(cfg.index_path)
        from daecore.memory.projection_outbox import ProjectionDeferred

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
        # parallel=None reuses the daemon-owned model route (the persistent
        # Vulkan worker or the in-process CPU session). parallel=1 would spawn a
        # new fastembed worker PER record (subprocess + ONNX reload each time) and,
        # fatally for custom
        # encoders like gte — the worker can't see the runtime add_custom_model
        # registration, so every remember() under gte would raise "not supported".
        model = self._get_model()
        from daecore.inference.model.registry import get_embed_spec

        identity = getattr(model, 'execution_identity', None)
        vec = self._embedding_handoff.take(
            record.content, identity, dimension=get_embed_spec(cfg.embedder_model).dim,
        )
        if vec is not None:
            # The hint carries no publication authority. Recheck the current
            # canonical incarnation, consent and exact text after consuming it.
            from daecore.memory.consent import imported_record_is_eligible

            store = self._memory_store
            current = store.get(record.id) if store is not None else None
            if (current is None or not current.is_current or not imported_record_is_eligible(current)
                    or current.incarnation_id != record.incarnation_id or current.content != record.content):
                raise ProjectionDeferred('canonical memory changed before vector handoff')
            if getattr(model, 'execution_identity', None) != identity:
                vec = None
        if vec is None:
            embedding = model.embed([record.content], batch_size=1, parallel=None)
            vec = next(iter(embedding))
        vec = vec.tolist() if hasattr(vec, 'tolist') else list(vec)
        with gens.generation_lease(cfg.index_path):
            if not gens.index_exists(cfg.index_path):
                raise ProjectionDeferred('serving index disappeared before projection')
            conn = connections.open_db(db_path)
            try:
                from daecore.storage.index.search_atoms import chunk_vector_relation

                chunk_vector_relation(conn)
                index_projection.project_record(conn, record, vec)
                conn.commit()
            finally:
                try:
                    conn.close()
                except Exception:  # noqa: BLE001 untriaged
                    pass


    def _project_record_links_into_index(self, record) -> None:
        """Outbox consumer: refresh one record's links after its citations or
        notes changed. Its text and vector did not, so no model is loaded; a
        short write connection under the publication lease, like an upsert's."""
        from daecore.memory import index_projection
        from daecore.memory.projection_outbox import ProjectionDeferred
        from daecore.storage.index import generations as gens

        cfg = self.config()
        with gens.generation_lease(cfg.index_path):
            if not gens.index_exists(cfg.index_path):
                raise ProjectionDeferred('no serving index exists yet')
            conn = connections.open_db(str(cfg.index_path))
            try:
                index_projection.project_links(conn, record)
                conn.commit()
            finally:
                conn.close()

    def _remove_record_from_index(self, memory_id: str) -> None:
        """Drop a record's index row — the active reaper for SAC supersession (and the
        cycle-back winner on revert). Mirror of ``_project_record_into_index``: a short
        write connection, no embedder (removal is
        content-free). Raising is fine — the store is the source of truth and the next
        full reindex reconciles."""
        from daecore.memory import index_projection
        from daecore.storage.index import generations as gens

        self._embedding_handoff.discard_record(memory_id)
        cfg = self.config()
        db_path = str(cfg.index_path)
        from daecore.memory.projection_outbox import ProjectionDeferred

        with gens.generation_lease(cfg.index_path):
            if not gens.index_exists(cfg.index_path):
                raise ProjectionDeferred('no serving index exists yet')
            conn = connections.open_db(db_path)
            try:
                from daecore.storage.index.search_atoms import chunk_vector_relation

                chunk_vector_relation(conn)
                index_projection.remove_record(conn, memory_id)
                conn.commit()
            finally:
                try:
                    conn.close()
                except Exception:  # noqa: BLE001 untriaged
                    pass


    def _sync_record_index(self, record) -> None:
        """Keep current memory projected for query-time filtering."""

        from daecore.memory.consent import imported_record_is_eligible

        if not record.is_current or not imported_record_is_eligible(record):
            self._remove_record_from_index(record.id)
        else:
            self._project_record_into_index(record)


    def _get_model(self, *, wait: bool = False):
        # Warm path must be genuinely local. Model staging may consult the Hugging
        # Face cache/network, so doing it before this singleton check turns every
        # query into a potential I/O operation even when the model is already live.
        with self._singleton_lock:
            self._ensure_open()
            if self._model is not None:
                return self._model

        cfg = self.config()
        # Resolve the registered bundle OUTSIDE every lock read by requests.
        # Foreground callers refuse contention promptly. Background warmup uses
        # the existing bounded wait for staging and cache ownership.
        # Missing bytes, invalid registration, and ownership failures must reach
        # the caller unchanged. Retrying through construction could hide the
        # first error or wait behind preparation that already refused this call.
        from daecore.inference.model.registry import register_embed_model

        register_embed_model(cfg.embedder_model, wait=wait)
        # Construction takes the dedicated build lock, NEVER the singleton lock:
        # `make_embedder` re-enters staging (and waits there), so holding
        # `_singleton_lock` across it would stall every reader of that lock —
        # the warm-admission gate and the daemon's readiness path included —
        # for the length of a cold download. Double-checked publish, so a
        # thread that waited out a sibling's construction reuses its result.
        from daecore.inference.execution import request_lock

        providers = query_path_providers()
        from daecore.inference.profile import ModelRole, placement

        key = (cfg.embedder_model, placement(ModelRole.QUERY_EMBEDDING).realization, tuple(providers))
        with request_lock(self._model_build_lock, provider=providers[0], availability_wait=False):
            with self._singleton_lock:
                if self._model is not None:
                    return self._model
            # The query-time embedder must use the same authority-resolved model
            # as the indexer; otherwise queries vectorize with bge-base
            # while the index was built with a LoRA (or vice-versa) and recall
            # collapses.
            model = make_embedder(
                providers=providers,
                model_id=cfg.embedder_model,
                **({'share_with': self._delta_embedder}
                   if self._delta_embedder is not None and self._delta_embedder_key == key else {}),
            )
            with self._singleton_lock:
                if self._model is None:
                    self._model = model
                    self._model_key = key
                return self._model


    def _resident_delta_embedder(self):
        """Daemon-resident corpus-embedding session for watched-file deltas.

        One reusable session serves every incremental file change instead of a
        multi-second cold load per changed file. Keyed by the active profile's
        corpus placement, so a placement change rebuilds it; gated by the shared
        circuit breaker, so a suspect corpus-embedding role refuses the session
        (the watcher defers the work) instead of re-running a failing device.
        Raises when construction fails or the breaker is open; the caller treats
        that as a deferred delta, never a crash.
        """
        from daecore.inference.profile import (
            ModelRole,
            ResidencyRefused,
            breaker_snapshot,
            note_failure,
            placement,
            should_attempt,
        )
        from daecore.inference.providers import embedder_providers

        corpus = placement(ModelRole.CORPUS_EMBEDDING)
        cfg = self.config()
        key = (cfg.embedder_model, corpus.realization, tuple(corpus.provider_chain))
        if not should_attempt(ModelRole.CORPUS_EMBEDDING):
            snapshot = breaker_snapshot(ModelRole.CORPUS_EMBEDDING)
            with self._singleton_lock:
                previous = self._delta_embedder
                self._delta_embedder = None
                self._delta_embedder_key = None
            self._close_embedding_view(previous)
            raise ResidencyRefused(
                f'corpus embedding is {snapshot.state} '
                f'({snapshot.last_failure_reason}); deferring live updates'
            )
        with self._singleton_lock:
            self._ensure_open()
            if self._delta_embedder is not None and self._delta_embedder_key == key:
                return self._delta_embedder
        from daecore.inference.execution import request_lock

        with request_lock(self._model_build_lock, provider=corpus.provider_chain[0], availability_wait=False):
            with self._singleton_lock:
                if (
                    self._delta_embedder is not None
                    and self._delta_embedder_key == key
                ):
                    return self._delta_embedder
            try:
                model = make_embedder(
                    providers=embedder_providers(),
                    model_id=cfg.embedder_model,
                    **({'share_with': self._model}
                       if self._model is not None and self._model_key == key else {}),
                )
            except Exception as exc:
                note_failure(
                    ModelRole.CORPUS_EMBEDDING,
                    exc,
                    context='resident session construction failed',
                )
                # ResidencyRefused = "already fed the breaker": the embed path
                # re-raises it without a second note_failure.
                raise ResidencyRefused(
                    f'resident session construction failed: '
                    f'{type(exc).__name__}: {exc}'
                ) from exc
            with self._singleton_lock:
                previous = self._delta_embedder
                self._delta_embedder = model
                self._delta_embedder_key = key
            self._close_embedding_view(previous)
            return model

    def _close_embedding_view(self, previous):
        close = getattr(previous, 'close', None)
        if callable(close):
            try:
                close()
            except BaseException:
                # Publication can replace a view before its native release
                # finishes. Keep failed cleanup owned for shutdown's retry.
                with self._singleton_lock:
                    self._pending_close.append(previous)
                raise


    def searcher(self, *, allow_build: bool = True) -> SemanticSearcher | None:
        """Singleton searcher; queryless reads never schedule index/model work.

        Stale check runs once per process (on first access). Subsequent calls
        skip the check; the operator can use ``daecore refresh`` when needed.

        Lock ordering: ``_rebuild_lock`` then ``_singleton_lock``. The rebuild
        lock guards index replacement/restore so warmup first-build cannot race
        a tool-triggered restore or background swap. Re-check after acquiring
        (double-checked locking) so the wait-then-skip path is cheap when
        another thread already finished the build.
        """
        from daecore.security.lock_state import assert_unlocked
        from daecore.storage.index import generations as gens

        assert_unlocked()

        config = self.config()

        with self._singleton_lock:
            if self._searcher is not None:
                # Out-of-process generation flip check: a CLI refresh installs a
                # new generation by pointer flip while this process serves the old
                # file. The pointer stat is the cheap change token; on change,
                # drop the searcher and fall through to reopen the new
                # generation. Without a pointer (direct isolated database) the token is
                # constant. Every published searcher carries the exact token
                # captured when it opened.
                recorded = self._searcher_generation_token
                if recorded == gens.generation_token(config.index_path):
                    return self._searcher
                self._searcher.close()
                self._searcher = None
                self._searcher_generation_token = None
                self._stale_check_done = True  # freshly installed, not stale

        # Build path: serialise concurrent index replacement via ``_rebuild_lock``.
        # Existing-index reads never run an in-place rebuild. A stale snapshot is
        # served immediately; rebuilds happen through live reindex, CLI refresh,
        # or the explicit AUTO_REFRESH opt-in.
        # Acquire the rebuild lock OUTSIDE the singleton lock to match the ordering
        # used by ``_background_rebuild_and_swap`` and CLI refresh.
        if not gens.index_exists(config.index_path):
            if allow_build:
                self.run_background('daecore-first-build', self._background_first_build)
            # Only the build kernel publishes a usable generation. In particular,
            # a schema-only file is not a valid empty retrieval index.
            return None
        needs_build = allow_build and not self._stale_check_done and index_is_stale(config)
        if needs_build:
            with self._rebuild_lock:
                if not self._stale_check_done and index_is_stale(config):
                    if envconf.get('DAECORE_AUTO_REFRESH_ON_STALE'):
                        print(
                            "daecore: index stale; scheduling background rebuild "
                            "because DAECORE_AUTO_REFRESH_ON_STALE=1 "
                            "(serving existing snapshot until swap)...",
                            file=sys.stderr,
                        )
                        self._start_background_rebuild("stale_index_opt_in")
                    elif envconf.get('DAECORE_WARMUP_SKIP_REBUILD'):
                        print(
                            "daecore: WARNING — index is stale; serving as-is per "
                            "DAECORE_WARMUP_SKIP_REBUILD=1. Run `daecore refresh` "
                            "when ready — but if the drift is a dense "
                            "sequence-budget/clamp change (embedder model id "
                            "unchanged), run `daecore refresh` and Daecore will "
                            "widen or reuse automatically.",
                            file=sys.stderr,
                        )
                    else:
                        print(
                            "daecore: WARNING — index is stale; serving the "
                            "existing snapshot. Live reindex handles edits while "
                            "the daemon is running; otherwise run `daecore "
                            "refresh` — but if the drift is a dense "
                            "sequence-budget/clamp change (embedder model id "
                            "unchanged), run `daecore refresh` and Daecore will "
                            "widen or reuse automatically.",
                            file=sys.stderr,
                        )
                with self._singleton_lock:
                    self._stale_check_done = True

        # First open attempt — under singleton lock so the singleton is published
        # atomically. Schema/embedder drift is identified here and refused below;
        # everything else propagates unchanged.
        index_drift_error: errors.SchemaMismatchError | errors.EmbedderMismatchError | None = None
        with self._singleton_lock:
            if self._searcher is not None:
                return self._searcher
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
                        generation=snapshot.generation,
                    )
                except Exception as e:
                    if not isinstance(e, errors.SchemaMismatchError | errors.EmbedderMismatchError):
                        raise
                    # Readers do not mutate the index; schema drift surfaces as this
                    # exception. Embedder drift is equally unsafe: same-dimension
                    # models can live in different latent spaces. Hoist the rebuild
                    # OUT of the singleton lock so ``_rebuild_lock`` can be acquired
                    # in the canonical order.
                    index_drift_error = e
                    self._searcher = None
                    break
                if opening_token != gens.generation_token(config.index_path):
                    searcher.close()
                    continue
                self._searcher = searcher
                self._searcher_generation_token = opening_token
                # A generation reopened after warm-up starts with an empty
                # share of the search cache; warm it again. Warm-up itself
                # schedules the first searcher's pass once the envelope exists.
                if self._search_warmed:
                    self._schedule_search_preload(searcher)
                return self._searcher
            else:
                raise RuntimeError(
                    'index generation changed repeatedly while opening; retry the request'
                )

        # Schema/embedder drift means the existing DB cannot be safely searched
        # under this runtime. Do not repair it from a read tool; preserve the
        # original exception so callers get a bounded, truthful failure and the
        # operator can run explicit refresh.
        print(
            f"daecore: {index_drift_error} — run `daecore refresh` to rebuild.",
            file=sys.stderr,
        )
        raise index_drift_error


    def query_searcher(self) -> SemanticSearcher | None:
        """Acquire the query's generation without moving cold work into it.

        Request admission may have observed a warm reader just before an
        external refresh replaced its generation. Recheck the actual reader
        acquired here, while inspection continues to use the read-only path.
        """
        from daecore.server.readiness import POSTURE_MODEL_FREE

        readiness = self._readiness.snapshot()
        model_free = readiness.posture == POSTURE_MODEL_FREE
        searcher = self.searcher(allow_build=not model_free)
        if self._readiness.begun and not model_free:
            cold = self._cold_component_for(searcher)
            if cold is not None:
                try:
                    self.start_warm()
                except Exception as exc:  # noqa: BLE001 untriaged
                    print(f'daecore: background warm-up could not start ({exc})', file=sys.stderr)
                raise ServingWarming(cold)
        return searcher

    def embed(self, text: str):
        from daecore.retrieval.query_cache import QUERY_EMBEDDINGS
        from daecore.retrieval.searcher import query_variant_pairs

        model = self._get_model()
        pairs = query_variant_pairs(model, text, cache=QUERY_EMBEDDINGS)
        if pairs:
            # This exact session has completed inference. Query-cache hits are
            # session-bound too. Duplicate detection needs this fact, not the
            # independent reranker's construction or whole-serving readiness.
            with self._singleton_lock:
                if self._model is model:
                    self._model_primed = True
        return pairs


    # ---------------------------------------------------------------------------
    # Recall-path warmth: the read side of the cold-start gate
    # ---------------------------------------------------------------------------


    def is_warm(self) -> bool:
        """Observe completed model execution without waiting for coordination."""
        return not self._stopping.is_set() and self.cold_component() is None

    def cold_component(self) -> str | None:
        """Name the cold component blocking sub-deadline recall serving, or None.

        The admission counterpart of :meth:`is_warm`, read by the MCP
        tool guard (``tool_runtime._assert_content_path_warm``): while a component
        is cold, a recall admitted onto the request path pays that component's
        cold ONNX load inside the tool deadline. Under CPU contention the load can
        exceed the deadline, and the post-timeout watchdog then hard-exits the
        daemon MID-LOAD — discarding the partial warm-up, so the next call finds
        a cold daemon again and the cycle repeats. Refusing fast instead keeps
        the daemon alive while warm-up proceeds off the request path.

        Components:
          - ``'recall-path'``: the embedder/searcher are not published, or the
            embedder has not completed its first inference.
          - ``'reranker'``: rerank is enabled, the active profile serves a
            rerank realization, and the session is neither primed nor in the
            failed/backoff state. This covers BOTH the construct-inline hazard
            (no init attempt yet) and the first-inference hazard: a
            constructed-but-unprimed session is invoked by ``_rerank``, and on
            accelerator providers the first inference pays the deferred
            graph/kernel work — the same multi-second cost as construction.
            A FAILED reranker (``_reranker_failed_at`` set) admits recall: the
            search path serves fusion-only (its designed fallback) and
            ``prepare_reranker``'s own backoff governs the retry. A profile that
            registers no rerank realization (``_reranker_unserved``) is warm:
            fusion order is what it serves, and there is no session to prime.

        Never loads anything itself (None checks + attribute reads only), and any
        introspection surprise reads as warm — this feeds an availability gate,
        not a security gate.
        """
        return self._cold_component_for(self._searcher)

    def _cold_component_for(self, searcher) -> str | None:
        model = self._model
        if self.index_build_in_progress() and searcher is None:
            return 'index'
        if model is None or searcher is None or not self._model_primed:
            return 'recall-path'
        try:
            if searcher.reranker_status == 'cold':
                return 'reranker'
        except Exception:  # noqa: BLE001 — availability gate; unknown state reads warm
            return None
        return None


    def start_warm(self) -> None:
        """Warm a cold path off the request thread; completion permits a retry."""
        def run():
            try:
                self.warm()
            except Exception as exc:  # noqa: BLE001 untriaged
                print(f"daecore: recall warm-up failed ({exc})", file=sys.stderr)

        self.run_background('daecore-recall-warm', run)

    def warm(self) -> None:
        """Pre-load DB + embedder + reranker so first tool call is hot.

        Strategy:
          - First-build path: build the first valid generation in the background;
            readiness waits for it while tools report that the index is building.
          - Existing-index path: open the searcher against the existing (possibly
            stale) index immediately, warm embedder + reranker ONNX in parallel
            (independent loads). If stale, start a background rebuild that
            writes to a temp file and atomic-swaps when complete; tool calls during
            the rebuild are served from the existing snapshot, not blocked.

          Stale index default: serve as-is until live reindex or explicit refresh.
          ``DAECORE_AUTO_REFRESH_ON_STALE=1`` opts into background stale rebuild.
          ``DAECORE_WARMUP_SKIP_REBUILD=1`` keeps the old debug opt-out explicit.

        ``searcher`` refuses schema or embedder drift and directs the
        operator to an explicit refresh; a read request never repairs the index.
        """
        t_total = time.perf_counter()

        t = time.perf_counter()
        config = self.config()
        _profile('config_load', (time.perf_counter() - t) * 1000)
        skip = bool(envconf.get('DAECORE_WARMUP_SKIP_REBUILD'))
        t = time.perf_counter()
        from daecore.storage.index import generations as gens
        # Resolve the pointer: the generational layout retires the bare index.db, so
        # a raw exists-check would report is_first_build=True on every daemon start
        # and dispatch a needless full-corpus rebuild each boot.
        is_first_build = not gens.index_exists(config.index_path)
        _profile('index_path_check', (time.perf_counter() - t) * 1000)

        if is_first_build:
            print('daecore: building the first index in the background...', file=sys.stderr)
            t = time.perf_counter()
            self.run_background('daecore-first-build', self._background_first_build)
            _profile('first_build_dispatch', (time.perf_counter() - t) * 1000)
            is_stale = False
        else:
            t = time.perf_counter()
            is_stale = index_is_stale(config)
            _profile('stale_check', (time.perf_counter() - t) * 1000)

        _profile_state(first_build=is_first_build, stale=is_stale, skip=skip)

        # One envelope per process, from the operator override or the host's
        # memory: it sizes the dense cache and what the preload may keep resident.
        t = time.perf_counter()
        from daecore.retrieval.dense import activate_search_budget

        budget = activate_search_budget()
        _profile('search_budget', (time.perf_counter() - t) * 1000)
        _profile_state(search_budget_source=budget.source, search_budget_mb=budget.limit_bytes >> 20)

        # Suppress the lazy stale-check inside ``searcher`` — staleness is
        # owned by this function from here on out.
        with self._singleton_lock:
            self._stale_check_done = True

        t = time.perf_counter()
        searcher = self.searcher(allow_build=False)
        _profile('searcher_open', (time.perf_counter() - t) * 1000)

        rerank_mode, rerank_eager = _resolve_rerank_eager()
        _profile_state(
            rerank_eager=rerank_eager, rerank_mode=rerank_mode or 'off',
        )

        # Parallel ONNX init: embedder warmup || reranker session construction
        # (when eager). The reranker inference probe runs only after both threads
        # settle so two accelerator executions do not compete during startup.
        index_err: list[BaseException] = []
        embed_err: list[BaseException] = []
        rerank_err: list[BaseException] = []
        embed_dt: list[float] = [0.0]
        rerank_dt: list[float] = [0.0]

        def _track_embed() -> None:
            t0 = time.perf_counter()
            try:
                # Parallel startup can briefly own the model-cache guard.
                self._get_model(wait=True)
                self.embed("warmup")
            except BaseException as e:  # noqa: BLE001 — surface, don't crash
                embed_err.append(e)
            embed_dt[0] = (time.perf_counter() - t0) * 1000

        def _track_rerank() -> None:
            nonlocal searcher
            t0 = time.perf_counter()
            if searcher is None:
                try:
                    searcher = self._wait_for_first_index()
                except BaseException as exc:  # noqa: BLE001 untriaged
                    index_err.append(exc)
                    return
            if not rerank_eager:
                # Stage still emitted (with 0.0ms) so the trace shape stays
                # stable for grep / dashboards; pair with the state line above
                # to disambiguate skipped from instant.
                rerank_dt[0] = (time.perf_counter() - t0) * 1000
                return
            try:
                if searcher is not None:
                    # The embedder can briefly own the shared cache guard.
                    # Wait for that update, not for a competing bundle download.
                    searcher.prepare_reranker(cache_wait=True)
            except BaseException as e:  # noqa: BLE001 untriaged
                rerank_err.append(e)
            rerank_dt[0] = (time.perf_counter() - t0) * 1000

        t_parallel = time.perf_counter()
        t_embed = threading.Thread(target=_track_embed, name='daecore-embedder-warmup')
        t_rerank = threading.Thread(target=_track_rerank, name='daecore-reranker-warmup')
        started = []
        try:
            for thread in (t_embed, t_rerank):
                try:
                    thread.start()
                finally:
                    if thread.ident is not None:
                        started.append(thread)
        finally:
            # A failed second start still leaves the first native load owned.
            for thread in started:
                thread.join()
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
                searcher.warm_reranker()
            except BaseException as e:  # noqa: BLE001 untriaged
                rerank_err.append(e)
            rerank_prime_dt = (time.perf_counter() - t0) * 1000

        _profile('embedder_warmup', embed_dt[0])
        _profile('reranker_init', rerank_dt[0])
        _profile('parallel_block', parallel_dt)
        _profile('reranker_prime', rerank_prime_dt)
        _profile('reranker_warmup', rerank_dt[0] + rerank_prime_dt)

        if index_err:
            raise index_err[0]
        if embed_err:
            # Creating the singleton is not readiness proof: provider graph or
            # first-inference work can fail only when embed() actually runs. Never
            # publish a full posture from an object that failed this execution or
            # push the same failure onto the first recall.
            print(f"daecore: embedder warmup failed ({embed_err[0]})", file=sys.stderr)
            raise RuntimeError(
                f'critical embedder warm-up failed: {embed_err[0]}'
            ) from embed_err[0]
        if rerank_err:
            # Reranker failure is non-fatal: retrieval keeps the fused order and
            # exposes the degradation on the response and diagnostic surfaces.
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
                self._start_background_rebuild("warmup_stale_index_opt_in")
                _profile('background_rebuild_dispatch', (time.perf_counter() - t) * 1000)
            else:
                print(
                    "daecore: WARNING — index is stale; serving as-is per "
                    f"{'DAECORE_WARMUP_SKIP_REBUILD=1' if skip else 'default no-auto-refresh'}. "
                    "Run `daecore refresh` when ready.",
                    file=sys.stderr,
                )

        self._search_warmed = True
        self._schedule_search_preload(searcher)

        _profile('total', (time.perf_counter() - t_total) * 1000)

    def _schedule_search_preload(self, searcher) -> None:
        """Warm one searcher's share of the search cache on a background worker.

        Off the request path: a query arriving meanwhile loads what it needs
        itself and the preload simply finds those entries present. Each
        searcher gets its own worker, so a generation reopened while the
        previous preload winds down is warmed too. A daemon already stopping
        has no first recall left to warm.
        """
        if searcher is None or not envconf.get('DAECORE_SEARCH_PRELOAD'):
            return
        try:
            self.run_background(f'daecore-search-preload-{id(searcher)}', lambda: self._preload_search(searcher))
        except ServingClosed:
            _profile_state(search_preload_skipped='stopping')
        except Exception as exc:  # noqa: BLE001 - optional warming cannot refuse a healthy request
            _profile_state(search_preload_skipped=type(exc).__name__)
            print(f'daecore: search preload could not start ({exc})', file=sys.stderr)

    def _preload_search(self, searcher) -> None:
        """Warm sign codes, the keyword reader and resident rows before the first recall."""
        from daecore.retrieval.searcher import RetrievalStateChanged
        from daecore.storage.database import ReadPoolUnavailable

        t = time.perf_counter()
        try:
            report = searcher.preload_search_state(should_stop=self._stopping.is_set, pace_seconds=0.002)
        except (RetrievalStateChanged, ReadPoolUnavailable) as exc:
            # The searcher reloaded or its readers were busy: ordinary daemon
            # conditions the pass is designed to yield to, not failures.
            _profile_state(search_preload_skipped=type(exc).__name__)
            return
        except (errors.SchemaMismatchError, errors.EmbedderMismatchError, ValueError) as exc:
            # Preload is a read: the operator's explicit refresh owns repair.
            _profile_state(search_preload_failed=type(exc).__name__)
            print(f'daecore: search preload found an invalid index ({exc}); run `daecore refresh --all`.',
                  file=sys.stderr)
            return
        except Exception as exc:  # noqa: BLE001 — availability work; a failure never blocks serving
            print(f"daecore: search preload failed ({exc})", file=sys.stderr)
            return
        _profile('search_preload', (time.perf_counter() - t) * 1000)
        if report is not None:
            _profile_state(search_preload_code_blocks=report['code_blocks'], search_preload_row_blocks=report['row_blocks'],
                           search_preload_resident=report['rows_resident'], search_preload_stopped=report['stopped'])

    def _start_background_rebuild(self, reason: str) -> bool:
        started = self.run_background('daecore-rebuild', self._run_automatic_index_build)
        if started:
            _profile_state(background_rebuild_started=reason)
        return started

    def index_build_in_progress(self) -> bool:
        """Observe the owned first build without opening an index or model."""
        with self._workers_condition:
            return 'daecore-first-build' in self._workers

    def _background_first_build(self) -> None:
        from daecore.storage.index import generations as gens

        # An operator may have published while this worker was starting.
        if gens.index_exists(self.config().index_path):
            return
        try:
            swapped = self._run_automatic_index_build()
        except Exception as exc:  # noqa: BLE001 untriaged
            print(f'daecore: first index build failed ({exc})', file=sys.stderr)
            return
        print(
            'daecore: first index build complete' if swapped else
            'daecore: first index build deferred or failed; run `daecore refresh`',
            file=sys.stderr,
        )

    def _wait_for_first_index(self):
        """Wait only in owned warm-up work, never in a request or health read."""
        from daecore.server.readiness import IndexUnavailable
        from daecore.storage.index import generations as gens

        with self._workers_condition:
            while 'daecore-first-build' in self._workers and not self._stopping.is_set():
                self._workers_condition.wait()
            if self._stopping.is_set():
                raise ServingClosed('the daemon stopped during the first index build')
        searcher = self.searcher(allow_build=False)
        if searcher is None:
            raise IndexUnavailable(gens.generation_token(self.config().index_path))
        return searcher

    def _run_automatic_index_build(self) -> bool:
        """Run one daemon-owned build only while background mutation is admitted."""
        from daecore.daemon.quiescence import background_mutation_unit

        with background_mutation_unit("automatic-index-build") as admitted:
            if not admitted:
                return False
            return bool(self.rebuild())


    def rebuild(self, config_override=None) -> bool:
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
        from daecore.retrieval.build.vectors import BuildCancelled
        from daecore.retrieval.resource_posture import (
            clear_daemon_residency_skip,
            decide_daemon_build_residency,
            record_daemon_residency_skip,
        )
        from daecore.storage.index import generations as gens

        config = config_override if config_override is not None else self.config()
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
                    self._background_rebuild_and_swap_leased()
                    if config_override is None
                    else self._background_rebuild_and_swap_leased(config)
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


    def _background_rebuild_and_swap_leased(self, config_override=None) -> bool:
        """Run the same resumable generation kernel used by operator refreshes."""
        from daecore.retrieval.rebuild import rebuild_while_leased
        from daecore.workspace.registry import load_registry

        config = config_override if config_override is not None else self.config()
        try:
            from daecore.inference.model.registry import register_embed_model

            register_embed_model(config.embedder_model)
        except Exception:  # noqa: BLE001 - build initialization reports the failure
            pass

        t0 = time.perf_counter()
        with self._rebuild_lock:
            try:
                result = rebuild_while_leased(
                    config,
                    load_registry(),
                    # This is the one build the manual-priority fence exists to
                    # displace: automatic, daemon-owned, holding the generation
                    # lease an operator refresh is waiting for.
                )
            except Exception as exc:  # noqa: BLE001 - classified below for durable evidence
                from daecore.inference.residency import ResidencyEscalationRequired
                from daecore.retrieval.build.identity import BuildIdentityError
                from daecore.retrieval.build.state import BuildStateIntegrityError
                from daecore.storage.index.key import IndexKeyUnavailable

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
                except Exception:  # noqa: BLE001 untriaged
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
                except Exception:  # noqa: BLE001 untriaged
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
                except Exception:  # noqa: BLE001 untriaged
                    pass
                print(
                    f"daecore: background rebuild published with its publication "
                    f"incomplete ({publication_incomplete})",
                    file=sys.stderr,
                )
            with self._singleton_lock:
                if self._searcher is not None:
                    self._searcher.close()
                    self._searcher = None
                    self._searcher_generation_token = None
        print(
            f"daecore: background rebuild + install complete in "
            f"{time.perf_counter() - t0:.1f}s",
            file=sys.stderr,
        )
        return True


_context: ServingContext | None = None
_context_lock = threading.Lock()
_transport_active = False


def existing_context() -> ServingContext | None:
    """Observe the bound lifetime without starting another one."""
    return _context


def get_context() -> ServingContext:
    """The current process's lazy serving lifetime, shared by every caller."""
    global _context
    current = _context
    if current is not None:
        return current
    with _context_lock:
        if _context is None:
            _context = ServingContext()
        return _context


def close_serving(*, timeout: float = 10.0) -> None:
    """Close an existing lifetime without creating resources merely to stop them."""
    global _context
    with _context_lock:
        current = _context
    if current is None:
        return
    current.close(timeout=timeout)
    with _context_lock:
        if _context is current:
            _context = None


@contextmanager
def serving_lifetime():
    """Bind transport entry and partial-start cleanup to the same resource owner."""
    global _transport_active
    current = get_context()
    with _context_lock:
        if _transport_active or current.snapshot().stopping:
            raise ServingClosed('another serving lifetime is active or still closing')
        _transport_active = True
    failure = None
    try:
        yield current
    except BaseException as exc:
        failure = exc
        raise
    finally:
        try:
            close_serving()
        except Exception as exc:
            if failure is None:
                raise
            failure.add_note(f'Serving cleanup also failed: {exc!r}')
        finally:
            with _context_lock:
                _transport_active = False
