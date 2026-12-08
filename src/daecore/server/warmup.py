"""Warm-up of one serving lifetime's recall path, off the request path."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

from daecore import envconf, exception_text
from daecore.relay_support.diagnostics import stderr_note
from daecore.retrieval.freshness import index_is_stale
from daecore.retrieval.reranking import resolve_rerank_mode
from daecore.server import boot_profile
from daecore.server.work import ServingClosed
from daecore.storage.index import errors

if TYPE_CHECKING:
    from daecore.server.lifecycle import ServingContext


# A required model refused for memory tries again after this many seconds,
# doubling up to the second figure, until it runs or the service stops.
_MEMORY_RETRY_FIRST_SECONDS = 5.0
_MEMORY_RETRY_MOST_SECONDS = 60.0


def _refused_for_memory(exc: BaseException) -> tuple[str, str] | None:
    """The plain cause and fix when ``exc`` is a refusal for memory, else None."""
    from daecore.inference.failures import accelerator_failure, memory_refusal

    fault = accelerator_failure(exc)
    return memory_refusal(fault) if fault is not None else None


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


class Warmup:
    """Open the served generation, execute the embedder and reranker, and preload search state.

    The serving context is reached through its public methods; the model
    getter, the stop signal and the stale-check hand-off are passed in.
    """

    def __init__(
        self, serving: ServingContext, *,
        stopping: threading.Event, skip_stale_check: Callable[[], None],
    ) -> None:
        self._serving = serving
        self._stopping = stopping
        self._skip_stale_check = skip_stale_check
        # Set once warm-up has sized the search envelope and scheduled the
        # first preload; a searcher reopened after that warms itself.
        self._search_warmed = False
        self._query_finished = False

    @property
    def query_finished(self) -> bool:
        """Whether this warm-up's query attempt ended, successfully or not."""
        return self._query_finished

    def warm(self) -> None:
        """Pre-load DB + embedder + reranker so first tool call is hot.

        Strategy:
          - First-build path: build the first valid generation in the background;
            readiness waits for it while tools report that the index is building.
          - Existing-index path: open the published searcher and warm its models.
            The startup sweep and file worker settle pending document updates.

        ``searcher`` refuses schema or embedder drift and directs the
        operator to an explicit refresh; a read request never repairs the index.
        """
        self._query_finished = False
        t_total = time.perf_counter()

        t = time.perf_counter()
        config = self._serving.config()
        boot_profile.stage('config_load', (time.perf_counter() - t) * 1000)
        skip = bool(envconf.get('DAECORE_WARMUP_SKIP_REBUILD'))
        t = time.perf_counter()
        from daecore.storage.index import generations as gens
        # Resolve the pointer: the generational layout retires the bare index.db, so
        # a raw exists-check would report is_first_build=True on every daemon start
        # and dispatch a needless full-corpus rebuild each boot.
        is_first_build = not gens.index_exists(config.index_path)
        boot_profile.stage('index_path_check', (time.perf_counter() - t) * 1000)

        if is_first_build:
            stderr_note('daecore: building the first index in the background...')
            t = time.perf_counter()
            self._serving.index_rebuilds.start_first_build()
            boot_profile.stage('first_build_dispatch', (time.perf_counter() - t) * 1000)
            is_stale = False
        else:
            t = time.perf_counter()
            is_stale = index_is_stale(config)
            boot_profile.stage('stale_check', (time.perf_counter() - t) * 1000)

        boot_profile.state(first_build=is_first_build, stale=is_stale, skip=skip)

        # One envelope per process, from the operator override or the host's
        # memory: it sizes the dense cache and what the preload may keep resident.
        t = time.perf_counter()
        from daecore.retrieval.dense import activate_search_budget

        budget = activate_search_budget()
        boot_profile.stage('search_budget', (time.perf_counter() - t) * 1000)
        boot_profile.state(search_budget_source=budget.source, search_budget_mb=budget.limit_bytes >> 20)

        # Suppress the lazy stale-check inside ``searcher`` — staleness is
        # owned by this function from here on out.
        self._skip_stale_check()

        t = time.perf_counter()
        searcher = self._serving.searcher(allow_build=False)
        boot_profile.stage('searcher_open', (time.perf_counter() - t) * 1000)

        rerank_mode, rerank_eager = _resolve_rerank_eager()
        boot_profile.state(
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
                self._embed_when_memory_allows()
            except BaseException as e:  # noqa: BLE001 — surface, don't crash
                embed_err.append(e)
            finally:
                # Optional write hints must not wait on the independent
                # reranker after the query encoder has already failed.
                self._query_finished = True
            embed_dt[0] = (time.perf_counter() - t0) * 1000

        def _track_rerank() -> None:
            nonlocal searcher
            t0 = time.perf_counter()
            if searcher is None:
                try:
                    searcher = self._wait_for_first_index()
                except BaseException as exc:  # noqa: BLE001 - collected and reported after the parallel warm-up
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
                    searcher.reranker.prepare(cache_wait=True)
            except BaseException as e:  # noqa: BLE001 - collected and reported after the parallel warm-up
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
                searcher.reranker.warm()
            except BaseException as e:  # noqa: BLE001 - collected and reported after the parallel warm-up
                rerank_err.append(e)
            rerank_prime_dt = (time.perf_counter() - t0) * 1000

        boot_profile.stage('embedder_warmup', embed_dt[0])
        boot_profile.stage('reranker_init', rerank_dt[0])
        boot_profile.stage('parallel_block', parallel_dt)
        boot_profile.stage('reranker_prime', rerank_prime_dt)
        boot_profile.stage('reranker_warmup', rerank_dt[0] + rerank_prime_dt)

        if index_err:
            raise index_err[0]
        if embed_err:
            # Creating the singleton is not readiness proof: provider graph or
            # first-inference work can fail only when embed() actually runs. Never
            # publish a full posture from an object that failed this execution or
            # push the same failure onto the first recall.
            stderr_note(f"daecore: embedder warmup failed ({embed_err[0]})")
            raise RuntimeError(
                f'critical embedder warm-up failed: {embed_err[0]}'
            ) from embed_err[0]
        if rerank_err:
            # Reranker failure is non-fatal: retrieval keeps the fused order and
            # exposes the degradation on the response and diagnostic surfaces.
            stderr_note(f"daecore: reranker warmup failed ({rerank_err[0]})")

        if is_stale and not is_first_build:
            stderr_note('daecore: workspace files await synchronization')

        self._search_warmed = True
        self._schedule_search_preload(searcher)

        boot_profile.stage('total', (time.perf_counter() - t_total) * 1000)

    def _embed_when_memory_allows(self) -> None:
        """Run warm-up's embedding, waiting while memory refuses it.

        Other programs' memory use is temporary, and a service that gave up
        here would stay failed until it restarted. Warm-up stays in progress,
        says what it waits for, and tries again as memory frees, until the
        embedding runs or the service stops. Any other failure is raised.
        """
        delay, waiting = _MEMORY_RETRY_FIRST_SECONDS, False
        while True:
            try:
                # Parallel startup can briefly own the model-cache guard.
                self._serving.embed("warmup", wait=True)
                break
            except Exception as exc:
                refusal = _refused_for_memory(exc)
                if refusal is None:
                    raise
            # Outside the handler: the refused attempt's error, and what it
            # still references, is released before the wait.
            cause, fix = refusal
            self._serving.readiness.note_waiting(f'{cause}; waiting for it to free, or {fix}')
            if not waiting:
                stderr_note(f'daecore: the embedding model waits for free memory ({cause})')
                waiting = True
            if self._stopping.wait(delay):
                raise ServingClosed('serving resources have closed')
            delay = min(delay * 2, _MEMORY_RETRY_MOST_SECONDS)
        if waiting:
            self._serving.readiness.note_waiting(None)

    def preload_reopened(self, searcher) -> None:
        """Warm a generation opened after warm-up; warm-up preloads the first one itself."""
        if self._search_warmed:
            self._schedule_search_preload(searcher)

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
            self._serving.run_background(
                f'daecore-search-preload-{id(searcher)}', lambda: self._preload_search(searcher),
            )
        except ServingClosed:
            boot_profile.state(search_preload_skipped='stopping')
        except Exception as exc:  # noqa: BLE001 - optional warming cannot refuse a healthy request
            boot_profile.state(search_preload_skipped=exception_text.type_name(exc))
            stderr_note(f'daecore: search preload could not start ({exc})')

    def _preload_search(self, searcher) -> None:
        """Warm sign codes, the keyword reader and resident rows before the first recall."""
        from daecore.retrieval.searcher import RetrievalStateChanged
        from daecore.storage.database import ReadPoolRetired

        t = time.perf_counter()
        try:
            report = searcher.preload_search_state(should_stop=self._stopping.is_set, pace_seconds=0.002)
        except (RetrievalStateChanged, ReadPoolRetired) as exc:
            # The searcher reloaded or its readers were busy: ordinary daemon
            # conditions the pass is designed to yield to, not failures.
            boot_profile.state(search_preload_skipped=exception_text.type_name(exc))
            return
        except (errors.SchemaMismatchError, errors.EmbedderMismatchError, ValueError) as exc:
            # Preload is a read: the operator's explicit refresh owns repair, and
            # an index fault its reader raised is already recorded.
            boot_profile.state(search_preload_failed=exception_text.type_name(exc))
            stderr_note(f'daecore: search preload found an invalid index ({exc}); run `daecore refresh --all`.')
            return
        except Exception as exc:  # noqa: BLE001 — availability work; a failure never blocks serving
            stderr_note(f"daecore: search preload failed ({exc})")
            return
        boot_profile.stage('search_preload', (time.perf_counter() - t) * 1000)
        if report is not None:
            boot_profile.state(search_preload_code_blocks=report['code_blocks'], search_preload_row_blocks=report['row_blocks'],
                           search_preload_resident=report['rows_resident'], search_preload_stopped=report['stopped'])

    def _wait_for_first_index(self):
        """Wait only in owned warm-up work, never in a request or health read."""
        from daecore.server.readiness import IndexUnavailable
        from daecore.storage.index import generations as gens

        self._serving.index_rebuilds.wait_for_first_build()
        searcher = self._serving.searcher(allow_build=False)
        if searcher is None:
            raise IndexUnavailable(gens.generation_token(self._serving.config().index_path))
        return searcher
