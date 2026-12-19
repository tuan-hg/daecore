"""One serving lifetime for lazy resources, background work, and shutdown."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from daecore import read_posture
from daecore.config import Config
from daecore.inference.model_fallback import ModelFallback
from daecore.relay_support.diagnostics import stderr_note
from daecore.retrieval.file_turns import FileTurnDispatcher
from daecore.retrieval.freshness import index_is_stale
from daecore.retrieval.reranking import (
    RerankerLifetime,
    construct_rerank_fallback,
    rerank_fallback_route,
)
from daecore.retrieval.searcher import SemanticSearcher
from daecore.server.index_rebuilds import IndexRebuilds
from daecore.server.memory_projection import MemoryProjection
from daecore.server.model_residency import ModelResidency
from daecore.server.update_window import UpdateReadWindow
from daecore.server.warmup import Warmup
from daecore.server.work import ServingClosed, ServingWork
from daecore.storage.index import errors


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
        from daecore.inference.profile import (
            ModelRole,
            ResidencyRefused,
            note_failure,
            note_success,
            placement,
        )
        from daecore.inference.role_health import ROLE_HEALTH

        session = self._serving._resident_delta_embedder()
        role = ModelRole.CORPUS_EMBEDDING
        try:
            vectors = list(session.embed(texts, **kwargs))
        except ResidencyRefused:
            raise
        except Exception as exc:
            note_failure(role, exc)
            ROLE_HEALTH.failed(role, exc, provider=placement(role).provider_chain[0])
            raise
        note_success(role)
        return vectors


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
    classifier_resident: bool
    stopping: bool
    labeling: dict | None = None


class ServingContext:
    """Own lazy serving resources from construction through a completed shutdown.

    Request attribution and operation authority remain on each request. The
    resource lock order is rebuild, model construction, then publication.
    """

    def __init__(self, config: Config | None = None) -> None:
        self._config: Config | None = config
        from daecore.server._embedding_handoff import EmbeddingHandoff

        self._decoder = ExitStack()
        self._embedding_handoff = EmbeddingHandoff()
        self._memory_projection = MemoryProjection(
            config=self.config, model=lambda: self._get_model(projection=True),
            store=lambda: self._memory_store, handoff=self._embedding_handoff,
        )
        self._searcher: SemanticSearcher | None = None
        self._reranker: RerankerLifetime | None = None
        self._stale_check_done: bool = False
        self._searcher_generation_token: tuple[int, float, int] | None = None
        self._singleton_lock: threading.RLock = threading.RLock()
        self._memory_store = None
        self._checked_store = None
        self._outbox_drainer = None
        self._labeler = None
        self._rebuild_lock: threading.Lock = threading.Lock()
        self.file_turns = FileTurnDispatcher(self.index_updates, withheld=self.document_write_withheld,
                                             contract_fault=self._document_contract_fault,
                                             stopping=self._background_work_stopping)
        self._model_build_lock: threading.Lock = threading.Lock()
        self._work = ServingWork()
        self._closed = False
        self._frozen_reads = None
        self.update_window = UpdateReadWindow(self)
        self._read_effect_epoch = 0
        self._read_effect_lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._pending_close: list[object] = []
        # Collaborators call this context's config() on each use, as its own
        # methods do.
        self._model_residency = ModelResidency(
            config=lambda: self.config(), ensure_open=self._ensure_open,
            model_build_lock=self._model_build_lock, singleton_lock=self._singleton_lock,
            keep_failed_close=self._keep_for_close, served_contract=self._served_contract,
            run_background=lambda name, operation: self.run_background(name, operation),
        )
        self._rerank_fallback = ModelFallback(
            name='rerank', route=rerank_fallback_route, construct=self._construct_rerank_fallback,
            run_background=lambda name, operation: self.run_background(name, operation),
            keep_failed_close=self._keep_for_close,
        )
        self._index_rebuilds = IndexRebuilds(
            config=lambda: self.config(), work=self._work,
            rebuild_lock=self._rebuild_lock, retire_searcher=self._retire_searcher,
            build_embedder=self._model_residency.build_embedder,
        )
        self._warmup = Warmup(
            self, stopping=self._work.stopping, skip_stale_check=self._skip_lazy_stale_check,
        )
        from daecore.server.rate_limit import MCPRateLimiter
        from daecore.server.readiness import ReadinessCoordinator
        from daecore.server.watch.service import WatcherService

        self.tool_limits = MCPRateLimiter()
        from daecore.server.reads.continuations import ContinuationCache

        # What a cursor continues from, owned by this serving lifetime.
        self.continuations = ContinuationCache()
        self._watchers = WatcherService(self)
        self._readiness = ReadinessCoordinator(self)
        self._delta_handle = ResidentDeltaEmbedderHandle(self)
        self._started_mono = time.monotonic()
        self._started_wall = time.time()

    @property
    def readiness(self):
        return self._readiness

    @property
    def watchers(self):
        return self._watchers

    @property
    def native_sync_failure_count(self) -> int:
        return self._watchers.native_sync_failure_count()

    @property
    def delta_embedder(self):
        """A lazy document encoder; unchanged files never load a model."""
        return self._delta_handle

    @property
    def index_rebuilds(self):
        return self._index_rebuilds

    def snapshot(self) -> ServingSnapshot:
        # These are independent advisory facts. Do not take the construction
        # lock: health must remain responsive while a store or index opens.
        config, searcher, reranker, labeler = self._config, self._searcher, self._reranker, self._labeler
        return ServingSnapshot(
            self._started_mono, self._started_wall,
            Path(config.index_path) if config is not None else None,
            self._model_residency.serving_view()[0] is not None, searcher is not None,
            reranker is not None and reranker.status == 'warm',
            labeler is not None and labeler.resident,
            self._work.stopping.is_set(),
            self.labeling_status(),
        )

    def labeling_status(self) -> dict | None:
        """Read the worker's last observation without touching its database connection."""
        from dataclasses import asdict

        labeler = self._labeler
        return asdict(labeler.status()) if labeler is not None else None

    def search_capacity(self):
        from daecore.retrieval.dense import capacity_snapshot

        searcher = self._searcher
        return searcher.capacity() if searcher is not None else capacity_snapshot(None)

    def rerank_degradation(self):
        reranker = self._reranker
        return reranker.degradation if reranker is not None else None

    def model_serving(self):
        """What serves recall now, for model health; observed without building, loading or waiting."""
        from daecore.server.model_health import ModelServing

        primed, fallback = self._model_residency.query_serving()
        reranker = self._reranker
        return ModelServing(query_primed=primed, query_fallback=fallback,
                            reranker_cold=None if reranker is None else reranker.status == 'cold',
                            rerank_degradation=self.rerank_degradation(),
                            rerank_fallback=self._rerank_fallback.serving_route(),
                            rerank_scorer=None if reranker is None else reranker.scorer,
                            rerank_pace=None if reranker is None else reranker.measured_pace())

    def _document_contract_fault(self, exc):
        from daecore.server.watch import events as watch_events
        from daecore.server.watch import routing as watch_routing
        from daecore.storage.index.errors import EmbeddingCompatibilityMismatchError

        reason = ('embedding_compatibility_drift' if isinstance(exc, EmbeddingCompatibilityMismatchError)
                  else 'passage_geometry_drift')
        action = 'daecore refresh --all'
        latched = watch_routing._latch_corpus_pause_guarded(scope='*', reason=reason, detail=str(exc), required_action=action)
        if latched is None:
            raise exc
        if latched:
            import os
            watch_events.append_reindex_event({'kind': 'watcher_paused', 'scope': '*', 'reason': reason,
                                              'detail': str(exc), 'required_action': action, 'pid': os.getpid()})

    def document_write_withheld(self, scope):
        if self.index_fault() is None:
            return False
        from daecore.relay_support.diagnostics import stderr_note
        from daecore.server.watch.events import append_reindex_event

        append_reindex_event({'kind': 'watcher_rebuild_skipped', 'scope': '*', 'reason': 'index-fault'})
        stderr_note(f'daecore live-reindex: updates to {scope} withheld; the index needs `daecore refresh --all`')
        return True

    def _background_work_stopping(self) -> bool:
        """Whether background work has been asked to finish: the service is closing, or a stop or maintenance has
        asked it to and waits for the work already admitted to end."""
        if self._work.stopping.is_set():
            return True
        from daecore.daemon.quiescence import get_quiescence_controller

        quiescence = get_quiescence_controller().snapshot()
        return quiescence.requested or quiescence.durable_blocked

    def index_fault(self) -> str | None:
        """Why an unusable published index makes every content call refuse, or None."""
        return self._readiness.index_fault()

    def warmed_posture(self) -> str:
        from daecore.server.readiness import POSTURE_FULL, POSTURE_RERANKER_FALLBACK

        return POSTURE_RERANKER_FALLBACK if self.rerank_degradation() is not None else POSTURE_FULL

    def _ensure_open(self) -> None:
        if self._closed:
            raise ServingClosed('serving resources have closed')

    @contextmanager
    def request(self):
        """Keep resources alive until actual execution, including late work, ends."""
        with self._work.request():
            yield self

    def check_wait(self):
        self._work.check_wait()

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

    @contextmanager
    def inspection_index(self):
        """Hold one existing index snapshot, never starting a model or rebuild.

        A searcher already serving the published generation lends one of its
        idle readers. Otherwise, when every reader is busy with searches, or
        when that searcher closes before lending one, the published generation
        is opened read-only for this read alone, so this read never waits on
        searches.
        """
        from daecore.retrieval.searcher import RetrievalStateChanged
        from daecore.storage.database import ReadPoolBusy, ReadPoolRetired
        from daecore.storage.index import connections
        from daecore.storage.index.generations import index_exists

        base = self.config().index_path
        with ExitStack() as stack:
            connection = None
            if (searcher := self._open_searcher_of(base)) is not None:
                try:
                    connection = stack.enter_context(searcher.exact_snapshot())
                except (RetrievalStateChanged, ReadPoolRetired, ReadPoolBusy):
                    connection = None  # Busy with searches, or reloaded meanwhile: this read opens its own.
            if connection is None:
                if not index_exists(base):
                    yield None
                    return
                connection = connections.open_db_readonly(base, allow_wal=True)
                stack.callback(connection.close)
                connection.execute('BEGIN')
            yield connection

    def _open_searcher_of(self, base) -> SemanticSearcher | None:
        """The searcher already open on the generation ``base`` publishes now, if any; never opens or closes one."""
        from daecore.storage.index.generations import generation_token

        with self._singleton_lock:
            searcher, token = self._searcher, self._searcher_generation_token
        return searcher if searcher is not None and token == generation_token(base) else None

    @contextmanager
    def frozen_resources(self, view):
        """Own one frozen view after its caller has drained writers and recall records.

        No lazy construction occurs. Shutdown closes this owner before waiting
        for admitted work, so the long-lived read pin cannot deadlock draining.
        """
        with self.request(), self._model_residency.held_serving_view() as model:
            with self._read_effect_lock, self._singleton_lock:
                self._ensure_open()
                if self._frozen_reads is not None:
                    raise RuntimeError('a frozen serving view is already owned')
                self._frozen_reads = view
                self._read_effect_epoch += 1
                resources = self.config(), self._searcher, model
            try:
                yield resources
            finally:
                with self._singleton_lock:
                    self._frozen_reads = None

    def _served_contract(self) -> str | None:
        """The embedding-compatibility contract stamped on the generation served now, or None."""
        return getattr(self._searcher, 'embedding_contract', None)

    def prepare_frozen_reads(self, *, timeout: float) -> None:
        """Acquire the published reader without loading models, then settle work.

        The handshake has already drained requests and background mutations.
        A generation reopen may preload RAM caches; wait for that work and any
        late admitted body before pinning the update-start representation.
        Idle supervisors stay alive; their work must pass the quiescence gate.
        """
        deadline = time.monotonic() + timeout
        self.searcher(allow_build=False)
        self._work.wait_idle(timeout=max(0.0, deadline - time.monotonic()), include_supervisors=False)

    def capture_read_effect(self):
        # Response construction runs on the event loop. Capture without
        # waiting for a prior recall record; read_effect rechecks under its
        # lock. Read the epoch first so a concurrent freeze can only leave
        # an older, ineligible token, never authorize a delayed delivery.
        epoch = self._read_effect_epoch
        return epoch if self._frozen_reads is None and not self._closed else None

    @contextmanager
    def read_effect(self, epoch):
        """Serialize capture with the actual recall record, including a delayed delivery."""
        with self._read_effect_lock:
            yield not self._closed and self._frozen_reads is None and epoch == self._read_effect_epoch

    def activate_document_reader(self, *, daemon):
        from daecore.decoder_activation import activate_selected

        self._decoder.enter_context(activate_selected(daemon=daemon))

    def run_background(self, name: str, operation: Callable[[], None], *, supervisor: bool = False) -> bool:
        """Own one named worker until its actual execution ends."""
        return self._work.run_background(name, operation, supervisor=supervisor)

    def submit_attachment(self, action: str, operation: Callable) -> Future:
        """Keep readiness observers separate from attachment lifetime control."""
        return self._work.submit_attachment(action, operation)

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
        if self._closed and not self._pending_close:
            return
        self._work.stop_admission()
        self._readiness.stop()
        store = self._memory_store
        if store is not None:
            store.abandon_check()
        failures = []
        try:
            self._watchers.close(timeout=max(0.0, deadline - time.monotonic()))
        except Exception as exc:  # noqa: BLE001 - collected and raised with the other shutdown failures
            failures.append(exc)
        # Readiness waits observe stopping on their next bounded slice.
        self._work.cancel_attachments()
        if self._frozen_reads is not None:
            try:
                self._frozen_reads.close(timeout=max(0.0, deadline - time.monotonic()))
            except Exception as exc:  # noqa: BLE001 - retain ownership until the frozen worker drains
                failures.append(exc)
        try:
            self._work.wait_idle(timeout=max(0.0, deadline - time.monotonic()))
        except TimeoutError as exc:
            failures.append(exc)
        if failures:
            raise ExceptionGroup('serving shutdown is incomplete; resources remain owned', failures)
        # Every executing attachment held request ownership above. Queued work
        # was canceled, so only idle worker exit remains to join now.
        self._work.join_attachments()
        # Accepted requests and callbacks may still need projection while they
        # finish. Stop its worker, and the labeler, only after those producers
        # have drained.
        labeler = self._labeler
        if labeler is not None:
            try:
                labeler.stop(timeout=max(0.0, deadline - time.monotonic()))
            except Exception as exc:  # noqa: BLE001 - the labeler's failure is raised as an incomplete shutdown
                raise ExceptionGroup(
                    'serving shutdown is incomplete; resources remain owned', [exc],
                ) from None
            else:
                self._labeler = None
        drainer = self._outbox_drainer
        if drainer is not None:
            try:
                drainer.stop(timeout=max(0.0, deadline - time.monotonic()))
            except Exception as exc:  # noqa: BLE001 - the drainer's failure is raised as an incomplete shutdown
                raise ExceptionGroup(
                    'serving shutdown is incomplete; resources remain owned', [exc],
                ) from None
            else:
                self._outbox_drainer = None
        with self._rebuild_lock, self._model_build_lock, self._singleton_lock:
            if not self._closed:
                store = self._memory_store
                self._checked_store = store if store is not None and store.database.checked else None
                seen = set()
                for resource in (
                    self._decoder, self.file_turns, self._searcher, self._reranker, self._memory_store,
                    *self._model_residency.retire(),
                    self._rerank_fallback.retire(),
                ):
                    if resource is not None and id(resource) not in seen:
                        self._pending_close.append(resource)
                        seen.add(id(resource))
                self._closed = True
                self._embedding_handoff.close()
                self._searcher = self._memory_store = None
                self._reranker = None
                self._searcher_generation_token = None
        pending = []
        for resource in self._pending_close:
            close = getattr(resource, 'close', None)
            if callable(close):
                try:
                    close()
                except Exception as exc:  # noqa: BLE001 - every resource gets its close; failures are raised below
                    failures.append(exc)
                    pending.append(resource)
        self._pending_close = pending
        if failures:
            raise ExceptionGroup('serving resources could not all close', failures)
        checked, self._checked_store = self._checked_store, None
        if checked is not None:
            try:
                checked.record_planned_stop()
            except OSError as exc:
                stderr_note(f'daecore: the next start checks memory before its first read ({exc})')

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
                # Resolve the SERVER's config: daecore's own global config + index
                # + index-matched embedder, not the workspace that launched the
                # daemon. Resolution is lazy so a side-by-side candidate can be
                # imported without reading the settings; boot and every config
                # consumer still fail closed.
                from daecore.config import load_daemon_config
                self._config = load_daemon_config()
            return self._config


    def memory_store(self, *, prepare: bool = True, after_planned_stop: bool = False):
        """Open canonical memory; queryless reads neither provision nor prepare projection.

        Only a starting service passes ``after_planned_stop``, and it finishes the check the store then owes.
        """
        prepare = prepare and not read_posture.active()
        from daecore.security.lock_state import assert_unlocked

        assert_unlocked()
        with self._singleton_lock:
            self._ensure_open()
            if self._memory_store is None:
                from daecore.memory.store import MemoryStore, StoreNotProvisionedError
                cfg = self.config()
                try:
                    ms = MemoryStore(cfg, create=prepare, after_planned_stop=after_planned_stop)
                except StoreNotProvisionedError:
                    if not prepare:
                        return None
                    raise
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
                worker_database = ms.database.projection_worker_database()
                try:
                    self._outbox_drainer = OutboxDrainer(
                        worker_database,
                        project=self._memory_projection.project,
                        remove=self._memory_projection.remove,
                        withdrawal_journal=IndexQueryWithdrawalJournal(cfg.index_path),
                        withdraw_results=worker_database.commit_query_result_link_removal,
                        project_links=self._memory_projection.links,
                        publish_file=self._memory_projection.publish_file,
                    )
                except BaseException:
                    worker_database.close()
                    raise
            from daecore.classifier.installation import installed

            if prepare and installed() and self._labeler is None:
                # The labeler plans on its own connection and commits through the store.
                from daecore.daemon.labeler import Labeler, LabelerService

                label_reader = self._memory_store.database.projection_worker_database()
                try:
                    self._labeler = LabelerService(Labeler(
                        self.config(), self._memory_store, label_reader, build_lock=self._model_build_lock,
                    ))
                except BaseException:
                    label_reader.close()
                    raise
            if prepare:
                # Construction is passive. Publish ownership before starting a
                # thread, and retry a failed start on the next admitted use.
                self._outbox_drainer.start()
                if self._labeler is not None:
                    self._labeler.start()
            return self._memory_store

    def discard_store(self, store) -> None:
        """Let go of a store whose check failed after the start, as if it had never opened.

        Each later call opens it again, and is refused with the reason while the damage remains.
        """
        with self._singleton_lock:
            if self._closed or self._memory_store is not store:
                return
            workers = [worker for worker in (self._outbox_drainer, self._labeler) if worker is not None]
            self._memory_store = self._outbox_drainer = self._labeler = None
        for worker in workers:
            worker.stop(timeout=None)
        store.close()

    def notify_projection(self, *, index: bool = True, labels: bool = True) -> bool:
        """Wake derived-data workers without changing canonical write truth."""
        with self._singleton_lock:
            drainer = self._outbox_drainer
            labeler = self._labeler
        try:
            if index and drainer is not None:
                drainer.notify()
            if labels and labeler is not None:
                labeler.notify()
        except Exception:  # noqa: BLE001 -- the durable outbox remains authoritative
            return False
        # An early index-only signal counts only when it reached a worker.
        # The normal notification still tolerates an inactive worker.
        if index and not labels and drainer is None:
            return False
        return True


    def similarity_warmup_pending(self) -> bool:
        """Observe only the query encoder needed for an optional write hint.

        Never start warm-up here or wait for the reranker or classifier. A
        stopped, unstarted or terminal coordinator cannot make a cold encoder
        ready for this call; the ordinary probe then supplies its notice.
        """
        if (self._work.stopping.is_set() or self._model_residency.serving_view()[1]
                or self._warmup.query_finished
                or not self._readiness.begun or self._readiness.snapshot().terminal):
            return False
        return self.config().memory.similar_memory_hints

    def probe_similar_memory(self, content: str, *, limit: int, on_ready=None) -> list[tuple[str, float]]:
        """The ``limit`` projected owned memories closest to ``content``, as ``(memory_id, cosine)`` nearest
        first. The saved text's embedding is handed to projection, which then need not compute it again
        unless it ran first; a failure after the embedding leaves that hand-over in place."""
        with self.request():
            return self._model_residency.run_query(
                lambda model: self._probe_similar(model, content, limit=limit, on_ready=on_ready), served_only=True)

    def _probe_similar(self, model, content: str, *, limit: int, on_ready) -> list[tuple[str, float]]:
        searcher = self.searcher(allow_build=False)
        if searcher is None:
            raise RuntimeError('similarity resources are unavailable')
        identity = getattr(model, 'execution_identity', None)

        def save_vector(vector):
            if identity is None or getattr(model, 'execution_identity', None) != identity:
                return
            from daecore.inference.model.registry import get_embed_spec
            from daecore.memory.records.contracts import memory_id

            record_id = memory_id(content)
            accepted = self._embedding_handoff.put(
                content, identity, vector, dimension=get_embed_spec(self.config().embedder_model).dim,
                record_id=record_id,
            )
            # The save committed first, so the memory may already be retired or erased, and its
            # removal found nothing to discard. Read after the hand-over lands, the memory is current
            # or the hand-over goes; a removal after this read discards it itself.
            try:
                saved = self.memory_store(prepare=False).get(record_id)
            except BaseException:
                self._embedding_handoff.discard_record(record_id)
                raise
            if saved is None or not saved.is_current:
                self._embedding_handoff.discard_record(record_id)
            elif accepted and on_ready is not None:
                # The neighbor search has already pinned its index snapshot.
                # Signal the worker without waiting for it or changing that snapshot.
                on_ready()

        from daecore.inference.execution import inference_wait

        # The probe owns its read snapshot through inference. A concurrent
        # reader retirement reaches the related step's handler.
        # The check needs milliseconds of model time, so it waits its turn
        # on a busy model queue as a query embedding does; only a model
        # that is not ready yet skips it.
        with inference_wait('required'):
            return searcher.probe_memory_neighbors(content, model, limit=limit, on_embedding=save_vector)


    def _get_model(self, *, wait: bool = False, projection: bool = False):
        return self._model_residency.query_model(wait=wait, projection=projection)

    def _resident_delta_embedder(self):
        return self._model_residency.delta_embedder()

    def _construct_rerank_fallback(self, route):
        with self._model_build_lock:
            return construct_rerank_fallback(route, model_id=self.config().reranker_model)

    def _keep_for_close(self, resource) -> None:
        """Keep a resource whose release failed owned until shutdown retries it."""
        with self._singleton_lock:
            self._pending_close.append(resource)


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

        allow_build = allow_build and not read_posture.active()
        assert_unlocked()

        config = self.config()

        served = self._served_searcher(config)
        if served is not None:
            return served

        # Build path: serialise concurrent index replacement via ``_rebuild_lock``.
        # Existing-index reads never run an in-place rebuild. A stale snapshot is
        # served immediately; rebuilds happen through live reindex, CLI refresh,
        # or the explicit AUTO_REFRESH opt-in.
        # Acquire the rebuild lock OUTSIDE the singleton lock to match the ordering
        # used by ``_background_rebuild_and_swap`` and CLI refresh.
        if not gens.index_exists(config.index_path):
            if allow_build:
                self._index_rebuilds.start_first_build()
            # Only the build kernel publishes a usable generation. In particular,
            # a schema-only file is not a valid empty retrieval index.
            return None
        if allow_build:
            self._warn_once_of_a_stale_index(config)
        return self._open_published_generation(config)

    def _served_searcher(self, config) -> SemanticSearcher | None:
        """The searcher already open, unless another process has published a newer generation since."""
        from daecore.storage.index import generations as gens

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
        return None

    def _warn_once_of_a_stale_index(self, config) -> None:
        """Report pending work once. Startup and the file worker own convergence."""
        if not self._stale_check_done:
            if index_is_stale(config):
                stderr_note('daecore: workspace files await synchronization')
            self._stale_check_done = True

    def _open_published_generation(self, config) -> SemanticSearcher:
        """Open the generation the pointer names now, or record why this index cannot be served."""
        from daecore.storage.index import generations as gens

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
                    if self._reranker is None:
                        self._reranker = RerankerLifetime(config.reranker_model, fallback=self._rerank_fallback)
                    searcher = SemanticSearcher(
                        db_path,
                        embedder_model=config.embedder_model,
                        reranker_model=config.reranker_model,
                        generation=snapshot.generation,
                        reranker=self._reranker,
                        # Damage a later read finds is a fault of this generation.
                        on_fault=partial(self._readiness.record_index_fault, opening_token),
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
                self._warmup.preload_reopened(searcher)
                return self._searcher
            else:
                raise RuntimeError(
                    'index generation changed repeatedly while opening; retry the request'
                )

        # An index that cannot serve both lanes under the installed models is a
        # fault, never repaired from a read: Daecore stays unavailable until a
        # valid generation replaces this one. Callers get the original exception.
        self._readiness.record_index_fault(opening_token, str(index_drift_error))
        stderr_note(f"daecore: {index_drift_error}")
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
                except Exception as exc:  # noqa: BLE001 - the request still reports warming; a later one retries
                    stderr_note(f'daecore: background warm-up could not start ({exc})')
                raise ServingWarming(cold)
        return searcher

    def embed(self, text: str, *, wait: bool = False):
        from daecore.retrieval.query_cache import QUERY_EMBEDDINGS
        from daecore.retrieval.searcher import query_variant_pairs

        def unit(model):
            pairs = query_variant_pairs(model, text, cache=QUERY_EMBEDDINGS)
            if pairs:
                # This exact session has completed inference. Query-cache hits are
                # session-bound too. Duplicate detection needs this fact, not the
                # independent reranker's construction or whole-serving readiness.
                self._model_residency.mark_primed(model)
            return pairs

        return self._model_residency.run_query(unit, wait=wait)


    # ---------------------------------------------------------------------------
    # Recall-path warmth: the read side of the cold-start gate
    # ---------------------------------------------------------------------------


    def is_warm(self) -> bool:
        """Observe completed model execution without waiting for coordination."""
        return not self._work.stopping.is_set() and self.cold_component() is None

    def cold_component(self) -> str | None:
        """Name the cold component blocking sub-deadline recall serving, or None.

        The admission counterpart of :meth:`is_warm`, read by the MCP
        content-access gate (``content_access.check_content_access``): while a component
        is cold, a recall admitted onto the request path pays that component's
        cold ONNX load inside the tool deadline. Under CPU contention the load can
        exceed the deadline, and the post-timeout watchdog then hard-exits the
        daemon MID-LOAD — discarding the partial warm-up, so the next call finds
        a cold daemon again and the cycle repeats. Refusing fast instead keeps
        the daemon alive while warm-up proceeds off the request path.

        Components:
          - ``'recall-path'``: the embedder/searcher are not published, or the
            embedder has not completed its first inference.
          - ``'reranker'``: rerank is enabled and the session is neither
            primed nor in the failed/backoff state. This covers BOTH the construct-inline hazard
            (no init attempt yet) and the first-inference hazard: a
            constructed-but-unprimed session is invoked by recall, and on
            accelerator providers the first inference pays the deferred
            graph/kernel work — the same multi-second cost as construction.
            A FAILED reranker (status ``fallback``) admits recall: the
            search path serves fusion-only (its designed fallback) and the
            reranker lifetime's own backoff governs the retry. Reranking the
            operator turned off (status ``off``) is warm: fusion order is what
            it serves, and there is no session to prime.

        Never loads anything itself (None checks + attribute reads only), and any
        introspection surprise reads as warm — this feeds an availability gate,
        not a security gate.
        """
        return self._cold_component_for(self._searcher)

    def _cold_component_for(self, searcher) -> str | None:
        model, served = self._model_residency.serving_view()
        if self.index_build_in_progress() and searcher is None:
            return 'index'
        if model is None or searcher is None or not served:
            return 'recall-path'
        try:
            if searcher.reranker.status == 'cold':
                return 'reranker'
        except Exception:  # noqa: BLE001 — availability gate; unknown state reads warm
            return None
        return None


    def start_warm(self) -> None:
        """Warm a cold path off the request thread; completion permits a retry."""
        def run():
            try:
                self.warm()
            except Exception as exc:  # noqa: BLE001 - a failed background warm-up is reported; a later request retries
                stderr_note(f"daecore: recall warm-up failed ({exc})")

        self.run_background('daecore-recall-warm', run)

    def warm(self) -> None:
        """Pre-load DB + embedder + reranker so first tool call is hot."""
        self._warmup.warm()

    def index_build_in_progress(self) -> bool:
        """Observe the owned first build without opening an index or model."""
        return self._index_rebuilds.first_build_in_progress()

    def _skip_lazy_stale_check(self) -> None:
        with self._singleton_lock:
            self._stale_check_done = True

    def _retire_searcher(self) -> None:
        """Close the served reader once a rebuild has replaced its generation."""
        with self._singleton_lock:
            if self._searcher is not None:
                self._searcher.close()
                self._searcher = None
                self._searcher_generation_token = None


_context: ServingContext | None = None
_context_lock = threading.Lock()
_transport_active = False


def existing_context() -> ServingContext | None:
    """Observe the bound lifetime without starting another one."""
    return _context


def get_context() -> ServingContext:
    """The current process's lazy serving lifetime, shared by every caller."""
    global _context
    frozen = read_posture.current()
    if frozen is not None:
        return frozen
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
