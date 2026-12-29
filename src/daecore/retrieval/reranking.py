"""Query-time reranking: the operator's posture and a reranker session lifetime.

`resolve_rerank_mode` reads the validated posture. A `RerankerLifetime` owns a serving session: lazy
construction under the shared circuit breaker, retention by in-flight calls, failure and success accounting, and
the warm-up probe. While its configured route cannot serve, an approved fallback realization may rank the same
complete head in its place; otherwise a degraded reranker leaves recall in fusion order, and `RerankDegradation`
says why.
"""
from __future__ import annotations

import math
import threading
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from typing import Any

from daecore import envconf, exception_text, read_posture
from daecore.inference.role_health import ROLE_HEALTH, session_identity
from daecore.relay_support.diagnostics import stderr_note
from daecore.runtime_contracts import CPU_PROVIDER
from daecore.storage.index import model_policy

_RERANK_MODES = frozenset({'replace', 'off'})
# A device too slow to rerank the whole head within a call's time reranks only this many first-pass candidates:
# above the 20 a reply can hold, so the relevance threshold still chooses among them.
PARTIAL_RERANK_CANDIDATES = 25
# Not even those fit: results keep fusion order, unconfirmed. The device's speed, not a fault.
RERANK_TIME_LIMITED = 'rerank_time_limited'


def resolve_rerank_mode() -> str:
    """Return the one validated query-time reranker posture."""
    mode = str(envconf.get('DAECORE_RERANK_MODE')).strip().lower()
    if mode not in _RERANK_MODES:
        raise ValueError(
            'DAECORE_RERANK_MODE must be `replace` or `off`; '
            f'got {mode!r}'
        )
    return mode


def rerank_requested() -> bool:
    """Whether the operator's posture asks recall to rerank."""
    return resolve_rerank_mode() == 'replace'


@dataclass(frozen=True)
class RerankDegradation:
    """A recall that served fusion order because the reranker is degraded.

    Records a realization that SHOULD serve but failed, with the shared
    circuit breaker's live state. Exposed as `rerank_degradation` so the
    response, health, and Doctor can mark the degradation instead of leaving
    it to a stderr line. ``route_unavailable`` says the configured route
    cannot serve now after its own bounded recovery, so an approved fallback
    may rank in its place; an input, configuration or caller-time failure
    leaves it false. ``provider`` is where the failure happened, so its cause
    is worded for that device.
    """

    code: str  # generic reranker state or a specific accelerator cause
    reason: str
    route_unavailable: bool = False
    provider: str = 'GPU'

    @property
    def message(self) -> str:
        from daecore.inference.failures import accelerator_message

        if self.code == RERANK_TIME_LIMITED:
            return ("This device could not rerank the candidates within the call's time limit, so results keep "
                    'hybrid fusion order and their relevance is unconfirmed.')
        cause = accelerator_message(self.code, self.provider)
        if cause is not None:
            return f'{cause} Results keep hybrid fusion order.'
        return (
            f'{self.code}: reranking is degraded ({self.reason}); results '
            'keep hybrid fusion order.'
        )


def _failure_degradation(error: BaseException, reason: str) -> RerankDegradation:
    """One failure of a reranker session or its construction, as this searcher's degradation."""
    from daecore.inference.failures import accelerator_failure, primary_unavailable

    fault = accelerator_failure(error)
    if fault is not None and fault.code == 'gpu_request_deadline':
        # The call's time ran out before the reranker could serve it, as a pass that stops does.
        return RerankDegradation(code=RERANK_TIME_LIMITED, reason=reason, provider=fault.provider)
    return RerankDegradation(code=fault.code if fault else 'rerank-failed', reason=reason,
                             route_unavailable=primary_unavailable(error),
                             provider=fault.provider if fault else 'GPU')


def _callers_own(error: BaseException) -> bool:
    """Whether ``error`` is only its caller's limit: that caller's time ran out and nothing failed for others.

    Such a failure, of a build or of a call, degrades that caller alone: it
    never retires the session, cools the role or publishes a degradation.
    """
    from daecore.inference.failures import accelerator_failure

    fault = accelerator_failure(error)
    return fault is not None and fault.caller_limit


def _breaker_degradation(previous: RerankDegradation | None) -> RerankDegradation:
    """The shared breaker's refusal, as this searcher's degradation.

    It keeps the route judgement of the failure this owner last recorded.
    """
    from daecore.inference.profile import ModelRole, breaker_snapshot

    snapshot = breaker_snapshot(ModelRole.RERANKING)
    return RerankDegradation(
        code='gpu_cooling' if snapshot.temporary else 'rerank-suspended',
        reason=snapshot.last_failure_reason or snapshot.state,
        route_unavailable=previous is not None and previous.route_unavailable,
        provider=previous.provider if previous is not None else 'GPU',
    )


def _refuse_partial_query(window: tuple[int, int] | None) -> None:
    """Refuse a query the reranker would read only in part, whatever its overflow action would do."""
    from daecore.inference.sequence_budget import QueryWindowExceeded

    if window is not None and window[0] > window[1]:
        raise QueryWindowExceeded(model='reranker', tokens=window[0], limit=window[1])


def rerank_fallback_route() -> tuple[str, tuple[str, ...]] | None:
    """The fallback realization the active profile approves for reranking, with its provider chain, or None.

    No index approval is involved: stored vectors never depend on the
    reranker, and the realization that produced scores selects the
    relevance mapping that reads them.
    """
    from daecore.inference.profile import ModelRole, placement, realization_chain

    for realization in placement(ModelRole.RERANKING).fallback_realizations:
        if chain := realization_chain(ModelRole.RERANKING, realization):
            return realization, chain
    return None


def construct_rerank_fallback(route: tuple[str, tuple[str, ...]], *, model_id: str | None):
    """Build the fallback session for ``route``, refusing one that did not build as approved."""
    from daecore.inference.failures import NON_RETRYABLE, AcceleratorError
    from daecore.inference.roles.lora_reranker import make_reranker

    realization, chain = route
    # Built off the request path: it may wait for the short cache-ownership
    # update, never for another process's first download.
    session = make_reranker(providers=list(chain), model_id=model_id, wait=False, cache_wait=True)
    if session.realization != realization or session.provider != chain[0]:
        session.close()
        # Typed on the fallback's own provider, so the configured route keeps its cause.
        raise AcceleratorError('gpu_provider_failed', provider=chain[0], operation='rerank fallback construction',
                               detail=f'the {realization} rerank fallback did not build as approved',
                               fault_kind=NON_RETRYABLE)
    return session


def _is_finite_score(value) -> bool:
    """Reject absent or non-finite native model scores before ordering."""
    if value is None:
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


class RerankerLifetime:
    """One serving owner's reranker, independent of its index readers.

    A fault reported through the model worker keeps the session: the
    worker's recovery owner paces its retries and the session recovers on its
    next use. Any other failure's pacing belongs to the ONE shared
    circuit-breaker policy (`daecore.inference.profile`): bounded cooldown
    between attempts, latched suspect after repeated consecutive failures —
    never a caller-specific constant, and never a permanent silent disable
    after one transient blip. Each call holds its session through `session()`,
    so a session retired by a failure stays resident until its last call returns.

    A serving owner passes the ``fallback`` it owns. While the configured
    route cannot serve, that fallback's session scores in its place; its
    outcomes reach health on its own provider and never touch the configured
    route's breaker, warmth or degradation. It is released once the
    configured route serves again.
    """

    def __init__(self, model_id: str | None = None, *, fallback=None) -> None:
        # `None` falls back to the env-time `model_policy.RERANKER_MODEL` for
        # callers that construct a searcher without a resolved Config.
        self._model_id = model_id
        self._fallback = fallback
        self._session: Any = None
        self._lock = threading.RLock()
        self._warm_lock = threading.Lock()
        self._active = 0
        self._closed = False
        # True only after one successful inference, not merely session
        # construction. Vulkan can defer substantial graph/provider work to
        # the first run, so object residency alone is not a truthful warmth
        # signal.
        self._warmed = False
        self._attempted = False
        self._failed = False
        self._degradation: RerankDegradation | None = None

    @property
    def model_id(self) -> str:
        return self._model_id or model_policy.RERANKER_MODEL

    @property
    def degradation(self) -> RerankDegradation | None:
        """The live rerank degradation, or None when reranking is healthy or the
        operator turned it off. Sticky while the shared breaker holds failures;
        cleared by the next successful rerank."""
        return self._degradation

    def measured_pace(self) -> float | None:
        """The serving session's recent pace against its reference time, or ``None`` without one."""
        session = self._session
        return session.measured_pace() if session is not None else None

    @property
    def scorer(self) -> str | None:
        """Report only a session that has successfully scored passages."""
        session = self._session
        if not self._warmed or self._failed or self._degradation is not None or session is None:
            return None
        return session.scorer

    @property
    def status(self) -> str:
        """Observe warm, cold, fallback, or off without waiting for model work."""
        if self._failed:
            return 'fallback'
        if self._warmed:
            return 'warm'
        if not rerank_requested():
            return 'off'
        return 'cold'

    @property
    def unloaded(self) -> bool:
        """Whether its model was unloaded for lack of use. The next call loads it, which a frozen read cannot do."""
        return getattr(getattr(self._session, 'session', None), 'unloaded', False)

    def prepare(self, *, cache_wait: bool = False) -> RerankDegradation | None:
        """Build the session when due.

        Returns the degradation of a build that failed only for this caller,
        which no other caller sees, or None.
        """
        from daecore.inference.execution import request_lock

        with request_lock(self._lock, provider='GPU', availability_wait=False):
            if self._closed:
                raise RuntimeError('reranker lifetime is closed')
            # Retired sessions remain resident until their last in-flight call
            # returns. Loading a replacement sooner can double device memory.
            if self._session is None and self._active:
                return None
            return self._init_locked(cache_wait=cache_wait)

    def close(self) -> None:
        """Retire this owner without releasing an active call's model.

        Each borrower retains the session through its call. Dropping our
        reference leaves native disposal with the session's existing
        scheduler-owned cleanup, after the last borrower lets it go.
        """
        with self._lock:
            self._closed = True
            self._session = None
            self._warmed = False

    def _init_locked(self, *, cache_wait: bool) -> RerankDegradation | None:
        # Retry pacing and suspect latching live in the shared breaker.
        from daecore.inference.profile import ModelRole, note_failure, placement, should_attempt

        if self._attempted and (self._session is not None or not should_attempt(ModelRole.RERANKING)):
            return None
        self._attempted = True
        rerank_placement = placement(ModelRole.RERANKING)
        if not should_attempt(ModelRole.RERANKING):
            self._session = None
            self._warmed = False
            self._failed = True
            self._degradation = _breaker_degradation(self._degradation)
            return None
        try:
            # Use fully-qualified `daecore.*` imports. Bare `from indexer
            # import ...` works in editable / source-tree mode (cwd is on
            # sys.path) but silently fails under `pip install daecore`
            # — the `ModuleNotFoundError` would be swallowed by the
            # broad `except` below, leaving rerank invisibly disabled.
            from daecore.inference.providers import rerank_providers
            from daecore.inference.roles.lora_reranker import make_reranker
            self._session = make_reranker(
                providers=rerank_providers(),
                model_id=self.model_id,
                wait=False,
                cache_wait=cache_wait,
            )
            self._warmed = False
            self._failed = False
        except Exception as e:  # noqa: BLE001 - logged and recorded once; recall degrades to fusion
            from daecore._exclusive_lock import ExecutionQueueLockError

            if isinstance(e, ExecutionQueueLockError):
                raise
            reason = exception_text.reason(e)
            if _callers_own(e):
                # This caller's time ran out during the build; the next caller builds again.
                return _failure_degradation(e, reason)
            # Log once instead of swallowing silently. Without the log,
            # a failed reranker init is invisible — fusion-only recall
            # measurably degrades but the failure mode is subtle.
            snapshot = note_failure(ModelRole.RERANKING, e)
            ROLE_HEALTH.failed(ModelRole.RERANKING, e, provider=rerank_placement.provider)
            if getattr(e, 'degradation_code', None) == (
                'reranker-provider-unavailable'
            ):
                # Bounded: every note here is written under the lifetime lock.
                stderr_note(
                    f"daecore: reranker skipped ({e}); serving fusion-only "
                    f"retrieval (breaker {snapshot.state})", bounded=True,
                )
            else:
                stderr_note(
                    f"daecore: reranker init failed ({reason}); "
                    f"falling back to fusion-only retrieval "
                    f"(breaker {snapshot.state})", bounded=True,
                )
            self._session = None
            self._warmed = False
            self._failed = True
            self._degradation = _failure_degradation(e, reason)
        return None

    @contextmanager
    def session(self) -> Iterator[tuple[Any, RerankDegradation | None]]:
        """Retain one session for a call without locking native inference."""
        from daecore.inference.execution import declining, request_lock
        from daecore.inference.failures import AcceleratorError
        from daecore.inference.profile import ModelRole, should_attempt

        session = None
        try:
            # Reranking is optional: a wait here, or a rebuild, that runs out of time leaves fusion order.
            with declining(), request_lock(self._lock, provider='GPU', availability_wait=False):
                callers_own = self.prepare() if not read_posture.active() else None
                session = self._session
                if session is not None and not should_attempt(ModelRole.RERANKING):
                    session = None
                    self._degradation = _breaker_degradation(self._degradation)
                degradation = (callers_own or self._degradation) if session is None else None
                if session is not None:
                    self._active += 1
        except AcceleratorError as exc:
            degradation = _failure_degradation(exc, str(exc))
        try:
            yield session, degradation
        finally:
            if session is not None:
                with self._lock:
                    self._active -= 1

    def check_query(self, query: str) -> None:
        """Refuse, before any search work, a query the reranker would read only in part.

        Only a session that will score the query counts it: a profile without
        a reranker, the operator's ``off`` and a degraded reranker read nothing.
        The limit holds whatever the registered overflow action would do.
        """
        if not rerank_requested():
            return
        with self.session() as (session, _degradation):
            if session is None:
                return
            try:
                window = session.query_window(query)
            except Exception as exc:  # noqa: BLE001 - a counting fault degrades like a scoring fault
                # Scoring would meet the same fault; fusion order serves, as it would then.
                self.failed(session, exc, context='query count')
                return
        _refuse_partial_query(window)

    @contextmanager
    def fallback_session(self, query: str) -> Iterator[Any]:
        """Lend the approved fallback's session for ``query`` after the configured route failed, or yield None.

        Starts or joins its build off the request path. None when this owner
        has no fallback, none is approved, a frozen read finds none built, the
        build failed (recorded on the fallback's provider), or the session
        could not count the query. A query it would read only in part is
        refused, as the configured route refuses it. Its pass stops, as the
        configured route's does, before any batch it cannot finish in the
        request's remaining time.
        """
        from daecore._exclusive_lock import ExecutionQueueLockError
        from daecore.inference.execution import declining
        from daecore.inference.failures import accelerator_failure
        from daecore.inference.model_fallback import NoFallback
        from daecore.inference.profile import ModelRole

        if self._fallback is None:
            yield None
            return
        with ExitStack() as borrowed:
            try:
                with declining():
                    session = borrowed.enter_context(self._fallback.borrowed(build=True))
            except NoFallback:
                session = None
            except Exception as exc:  # noqa: BLE001 - a failed build leaves the configured route's failure standing
                if isinstance(exc, ExecutionQueueLockError):
                    raise
                # A call whose own time ran out waiting for the build leaves it to carry on for the next call.
                if (fault := accelerator_failure(exc)) is None or fault.code != 'gpu_request_deadline':
                    if (route := rerank_fallback_route()) is not None:
                        ROLE_HEALTH.failed(ModelRole.RERANKING, exc, provider=route[1][0])
                    stderr_note(f'daecore: reranker fallback could not be built ({exception_text.reason(exc)})')
                session = None
            if session is not None:
                try:
                    window = session.query_window(query)
                except Exception as exc:  # noqa: BLE001 - a counting fault degrades like a scoring fault
                    self.failed(session, exc, context='query count')
                    session = None
                else:
                    _refuse_partial_query(window)
            yield session

    def failed(self, session, error: BaseException, *, context: str | None = None) -> RerankDegradation:
        """Count a failed session once, even when several active calls fail."""
        from daecore._exclusive_lock import ExecutionQueueLockError
        from daecore.inference.failures import accelerator_failure
        from daecore.inference.profile import ModelRole, note_failure

        if isinstance(error, ExecutionQueueLockError):
            raise error
        fault = accelerator_failure(error)
        detail = exception_text.reason(error)
        if context:
            detail = f'{context}: {detail}'
        degradation = _failure_degradation(error, detail)
        if _callers_own(error):
            # This call alone ran out of time: the session, its warmth and
            # every other caller's ranking are unaffected.
            return degradation
        if self._fallback is not None and self._fallback.holds(session):
            ROLE_HEALTH.failed(ModelRole.RERANKING, error, provider=session.provider, model=session.weights_path)
            stderr_note(f'daecore: reranker fallback failed ({detail}); returning fusion-order candidates')
            return degradation
        with self._lock:
            if self._session is session:
                note_failure(ModelRole.RERANKING, error, context=context)
                ROLE_HEALTH.failed(ModelRole.RERANKING, error, provider=session.provider, model=session.weights_path)
                self._warmed = False
                if fault is None or not (fault.temporary or fault.worker_owned):
                    # Neither a smaller batch nor the worker's recovery owner
                    # repairs this session: build another once the breaker allows.
                    self._session = None
                self._failed = True
                self._degradation = degradation
                stderr_note(f'daecore: reranker failed ({detail}); returning fusion-order candidates', bounded=True)
        return degradation

    def succeeded(self, session) -> bool:
        from daecore.inference.profile import ModelRole, note_success

        if self._fallback is not None and self._fallback.mark_primed(session):
            ROLE_HEALTH.succeeded(ModelRole.RERANKING, session.provider, model=session.weights_path,
                                  realization=session.realization, session=session_identity(session))
            return True
        with self._lock:
            # A late success cannot resurrect a session retired by another call,
            # nor, from an older worker generation, clear a newer failure.
            if self._session is not session or not ROLE_HEALTH.succeeded(
                    ModelRole.RERANKING, session.provider, model=session.weights_path,
                    realization=session.realization, session=session_identity(session)):
                return False
            note_success(ModelRole.RERANKING)
            self._warmed = True
            self._failed = False
            self._degradation = None
        if self._fallback is not None:
            # The configured route serves again; a fallback no call still uses is released.
            self._fallback.release_if_idle()
        return True

    def warm(self) -> bool:
        """Warm once without holding the status lock during native execution."""
        from daecore.inference.execution import request_lock

        with (request_lock(self._warm_lock, provider='GPU', availability_wait=False),
              self.session() as (session, _degradation)):
            if session is None:
                return False
            if self._warmed:
                return True
            try:
                batch_size = int(getattr(session, 'batch_size', 16))
                warmup_inputs = getattr(session, 'warmup_inputs', None)
                if callable(warmup_inputs):
                    # Background CPU work starts one row at a time. The first
                    # full-length pair primes the model and the second can
                    # measure its pace. Leave the full batch to setup and search.
                    if session.provider == CPU_PROVIDER:
                        batch_size = min(batch_size, 2)
                    query, passages = warmup_inputs(batch_size=batch_size)
                else:
                    query = 'warmup retrieval query'
                    passages = ['Warmup context passage for local retrieval inference.'] * batch_size
                scores = list(session.rerank(query, passages, batch_size=batch_size))
                if len(scores) != len(passages) or any(not _is_finite_score(score) for score in scores):
                    raise ValueError('warmup probe returned invalid scores')
            except Exception as exc:  # noqa: BLE001 - model faults preserve fusion retrieval
                self.failed(session, exc, context='warmup probe failed')
                return False
            return self.succeeded(session)


__all__ = ['RerankDegradation', 'RerankerLifetime', 'rerank_requested', 'resolve_rerank_mode']
