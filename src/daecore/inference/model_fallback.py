"""An approved alternative realization that serves while a model's configured route cannot."""

from __future__ import annotations

import threading
from collections.abc import Callable
from contextlib import contextmanager


class NoFallback(Exception):
    """No approved fallback can serve this unit, so the configured route's failure stands."""


class ModelFallback:
    """One demand-built view of an alternative realization its role approves.

    The configured route stays the profile's choice: this view serves a unit
    only after that route failed it, and its successes prove nothing about
    that route. It is built off the request path, so a first load that outlasts
    one request still finishes and serves the next. It is released only after
    the configured route serves again and no unit or frozen read still uses it.

    ``route`` returns the approved realization, its provider chain and what
    approved it, or None; it is judged for every unit. ``construct`` builds a
    view of that route and refuses one that did not build as approved.
    """

    def __init__(
        self, *, name: str, route: Callable[[], tuple | None], construct: Callable[[tuple], object],
        run_background: Callable[[str, Callable[[], None]], bool], keep_failed_close: Callable[[object], None],
    ) -> None:
        self._name = name
        self._route = route
        self._construct = construct
        self._run_background = run_background
        self._keep_failed_close = keep_failed_close
        self._lock = threading.Lock()
        self._view = None
        self._realization: str | None = None
        self._primed = False
        self._users = 0
        self._building: threading.Event | None = None
        self._error: BaseException | None = None
        # The configured route served while a unit used the view or it was
        # still being built: the last unit to leave releases it.
        self._release_wanted = False

    def serving(self):
        """The built view, when it has completed an inference, else None."""
        return self._view if self._primed else None

    def serving_route(self) -> tuple[str, str] | None:
        """The realization and lead provider of a primed view approved now, else None."""
        with self._lock:
            realization = self._realization if self._view is not None and self._primed else None
        if realization is None:
            return None
        route = self._route()
        return (realization, route[1][0]) if route is not None and route[0] == realization else None

    @property
    def built(self) -> bool:
        return self._view is not None

    def holds(self, view) -> bool:
        """Whether ``view`` is this fallback's built view."""
        with self._lock:
            return view is not None and view is self._view

    def mark_primed(self, view) -> bool:
        """Record completed inference by ``view``; False when it is not this fallback's view."""
        with self._lock:
            if view is None or view is not self._view:
                return False
            self._primed = True
            return True

    @contextmanager
    def borrowed(self, *, build: bool):
        """Lend the fallback view for one unit; with ``build``, start or join its construction.

        Raises NoFallback when none is approved, or none is built and
        ``build`` is false. A failed construction raises its own error, such as
        a refused memory admission, and a wait that outlasts the request raises
        the request's deadline result.
        """
        view = self._acquire(build=build)
        try:
            yield view
        finally:
            self._leave()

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
                self._leave()

    def _leave(self) -> None:
        """End one unit's use; the last to leave performs a release the configured route asked for."""
        with self._lock:
            self._users -= 1
            view = self._take_released_locked() if self._release_wanted else None
        if view is not None:
            try:
                self._close(view)
            except Exception:  # noqa: BLE001 - kept for shutdown; the unit's own result stands
                pass

    def _acquire(self, *, build: bool):
        from daecore import read_posture

        if build:
            # Only a unit whose configured route just failed may build, so the
            # view is needed again: an earlier release request no longer holds.
            with self._lock:
                self._release_wanted = False
        # Judged for every unit: what approved the built view may have changed.
        route = self._route()
        with self._lock:
            if self._view is not None:
                return self._lend_locked(route)
        if not build or read_posture.active():
            raise NoFallback(f'no approved {self._name} fallback is built')
        if route is None:
            raise NoFallback(f'no {self._name} fallback is approved')
        done = self._start_build(route)
        from daecore.inference.execution import operation_seconds, request_failure
        from daecore.inference.failures import AcceleratorError

        remaining = operation_seconds(float('inf'))
        if not done.wait(None if remaining == float('inf') else max(0., remaining)):
            raise request_failure(AcceleratorError('gpu_request_deadline', provider=route[1][0],
                                                   operation=f'{self._name} fallback'))
        # Approval may have been withdrawn while the view was built.
        route = self._route()
        with self._lock:
            if self._view is None:
                error = self._error
                if error is None:
                    raise NoFallback(f'the {self._name} fallback was not built')
                raise error
            return self._lend_locked(route)

    def _lend_locked(self, route):
        if route is None or route[0] != self._realization:
            raise NoFallback(f'the built {self._name} fallback is no longer approved')
        self._users += 1
        return self._view

    def _take_released_locked(self):
        """Detach the view when no unit uses it and no build runs; the caller closes it."""
        if self._view is None or self._users or self._building is not None:
            return None
        view, self._view, self._primed, self._release_wanted = self._view, None, False, False
        return view

    def _start_build(self, route) -> threading.Event:
        with self._lock:
            if self._view is not None:
                # Built between this unit's first look and its claim: join that view.
                done = threading.Event()
                done.set()
                return done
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
            started = self._run_background(f'daecore-{self._name}-fallback', build)
        finally:
            if not started:
                with self._lock:
                    self._building = None
                done.set()
        return done

    def release_if_idle(self) -> None:
        """Release the view after the configured route served.

        While a unit or frozen read uses it, or a build runs, the last unit to
        leave releases it instead, unless a later unit's configured route fails
        again first.
        """
        with self._lock:
            view = self._take_released_locked()
            if view is None and (self._view is not None or self._building is not None):
                self._release_wanted = True
        if view is not None:
            self._close(view)

    def retire(self):
        """Detach the view for shutdown, once no build lane runs; the caller closes what this returns."""
        with self._lock:
            view, self._view, self._primed, self._release_wanted = self._view, None, False, False
        return view

    def _close(self, view):
        try:
            view.close()
        except BaseException:
            self._keep_failed_close(view)
            raise
