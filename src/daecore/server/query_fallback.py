"""The approved alternative query view that serves while the configured query route cannot."""

from __future__ import annotations

import threading
from collections.abc import Callable
from contextlib import contextmanager

from daecore.config import Config


class NoQueryFallback(Exception):
    """No approved fallback view can serve this unit, so the configured route's failure stands."""


class QueryFallback:
    """One demand-built view of a query realization the served index approves.

    The configured route stays the profile's choice: this view serves a query
    unit only after that route failed it, and its successes prove nothing about
    that route. It is built off the request path, so a first load that outlasts
    one request still finishes and serves the next. It is released only after
    the configured route serves again and no unit or frozen read still uses it.
    """

    def __init__(
        self, *, config: Callable[[], Config], served_contract: Callable[[], str | None],
        run_background: Callable[[str, Callable[[], None]], bool], build_lock: threading.Lock,
        keep_failed_close: Callable[[object], None],
    ) -> None:
        self._config = config
        self._served_contract = served_contract
        self._run_background = run_background
        self._build_lock = build_lock
        self._keep_failed_close = keep_failed_close
        self._lock = threading.Lock()
        self._view = None
        self._realization: str | None = None
        self._primed = False
        self._users = 0
        self._building: threading.Event | None = None
        self._error: BaseException | None = None

    def serving(self):
        """The built view, when it has completed an inference, else None."""
        return self._view if self._primed else None

    def serving_route(self) -> tuple[str, str] | None:
        """The realization and lead provider of a primed view the served index approves now, else None."""
        with self._lock:
            realization = self._realization if self._view is not None and self._primed else None
        if realization is None:
            return None
        route = self.route()
        return (realization, route[1][0]) if route is not None and route[0] == realization else None

    @property
    def built(self) -> bool:
        return self._view is not None

    def mark_primed(self, view) -> bool:
        """Record completed inference by ``view``; False when it is not this fallback's view."""
        with self._lock:
            if view is None or view is not self._view:
                return False
            self._primed = True
            return True

    def route(self):
        """The fallback realization and provider chain the served index approves, or None.

        The active profile lists what may serve; the compatibility contract
        stamped on the generation now served must approve that realization for
        queries, so its vectors are comparable with the stored corpus vectors.
        """
        from daecore.inference.profile import (
            ModelRole,
            get_compatibility_contract,
            placement,
            realization_chain,
        )

        stored = self._served_contract()
        contract = get_compatibility_contract(stored) if stored else None
        if contract is None:
            return None
        for realization in placement(ModelRole.QUERY_EMBEDDING).fallback_realizations:
            chain = realization_chain(ModelRole.QUERY_EMBEDDING, realization)
            if chain and realization in contract.approved_query_realizations:
                return realization, chain, contract
        return None

    @contextmanager
    def borrowed(self, *, build: bool):
        """Lend the fallback view for one unit; with ``build``, start or join its construction.

        Raises NoQueryFallback when none is approved, or none is built and
        ``build`` is false. A failed construction raises its own error, such as
        a refused memory admission, and a wait that outlasts the request raises
        the request's deadline result.
        """
        view = self._acquire(build=build)
        try:
            yield view
        finally:
            with self._lock:
                self._users -= 1

    @contextmanager
    def held(self):
        """Keep a primed view from release while a frozen read holds it; yields it or None."""
        with self._lock:
            view = self._view if self._primed else None
            if view is not None:
                self._users += 1
        try:
            yield view
        finally:
            if view is not None:
                with self._lock:
                    self._users -= 1

    def _acquire(self, *, build: bool):
        from daecore import read_posture

        # Judged for every unit: the generation served now may not be the one it was built for.
        route = self.route()
        with self._lock:
            if self._view is not None:
                if route is None or route[0] != self._realization:
                    raise NoQueryFallback('the served index does not approve the built query fallback')
                self._users += 1
                return self._view
        if not build or read_posture.active():
            raise NoQueryFallback('no approved query fallback is built')
        if route is None:
            raise NoQueryFallback('the served index approves no query fallback')
        done = self._start_build(route)
        from daecore.inference.execution import operation_seconds, request_failure
        from daecore.inference.failures import AcceleratorError

        remaining = operation_seconds(float('inf'))
        if not done.wait(None if remaining == float('inf') else max(0., remaining)):
            raise request_failure(AcceleratorError('gpu_request_deadline', provider=route[1][0],
                                                   operation='query fallback'))
        with self._lock:
            if self._view is None:
                error = self._error
                if error is None:
                    raise NoQueryFallback('the query fallback was not built')
                raise error
            self._users += 1
            return self._view

    def _start_build(self, route) -> threading.Event:
        with self._lock:
            if self._building is not None:
                return self._building
            done = self._building = threading.Event()
            self._error = None

        def build():
            try:
                view = self._construct(route)
                # Shutdown drains this lane before it retires views, so a view
                # published here is always among those it closes.
                with self._lock:
                    self._view, self._realization, self._primed = view, route[0], False
            except BaseException as exc:  # noqa: BLE001 - kept for the waiting units, which raise it
                with self._lock:
                    self._error = exc
            finally:
                with self._lock:
                    self._building = None
                done.set()

        started = False
        try:
            started = self._run_background('daecore-query-fallback', build)
        finally:
            if not started:
                with self._lock:
                    self._building = None
                done.set()
        return done

    def _construct(self, route):
        from daecore.inference.profile import ModelRole
        from daecore.retrieval.embedders import make_embedder

        realization, chain, contract = route
        with self._build_lock:
            view = make_embedder(providers=list(chain), model_id=self._config().embedder_model,
                                 role=ModelRole.QUERY_EMBEDDING)
        # Judge the session that was built, not the placement that asked for it.
        if view.input_spec.model_id != contract.model_id or view.realized_provider != chain[0]:
            view.close()
            # Typed on the fallback's own provider, so the configured route keeps its cause.
            from daecore.inference.failures import NON_RETRYABLE, AcceleratorError

            raise AcceleratorError('gpu_provider_failed', provider=chain[0], operation='query fallback construction',
                                   detail=f'the {realization} query fallback did not build as approved',
                                   fault_kind=NON_RETRYABLE)
        return view

    def release_if_idle(self) -> None:
        """Release the view after the configured route served, unless a unit or frozen read uses it."""
        with self._lock:
            if self._view is None or self._users or self._building is not None:
                return
            view, self._view, self._primed = self._view, None, False
        self._close(view)

    def retire(self):
        """Detach the view for shutdown, once no build lane runs; the caller closes what this returns."""
        with self._lock:
            view, self._view, self._primed = self._view, None, False
        return view

    def _close(self, view):
        try:
            view.close()
        except BaseException:
            self._keep_failed_close(view)
            raise
