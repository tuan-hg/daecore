"""Event counts and watcher-health evidence for one candidate build.

Reconciliation always re-hashes the complete source inventory. These counts
never select files or decide publication, and retain no paths or event rows.
"""
from __future__ import annotations

import threading
from collections.abc import Iterable

from daecore import file_probe
from daecore.retrieval.watch_specs import derive_watch_specs


def _observer_class():
    """Return the watchdog ``Observer`` class, or None when it is unavailable.

    A missing or broken watchdog installation removes watcher evidence;
    authoritative inventory reconciliation can still complete the build.
    """
    try:
        from watchdog.observers import Observer
    except ImportError:
        return None
    return Observer


class HintCaptureSession:
    """Thread-safe counts drained by the build while watchdog delivers events."""

    def __init__(self) -> None:
        self._observers: tuple[object, ...] = ()
        self._lock = threading.Lock()
        self._pending = 0
        self._closed = False
        # Once coverage is lost, later health cannot vouch for the gap.
        self._alive_latched = False

    # -- ingress ---------------------------------------------------------

    def note_event(self) -> None:
        """Count one observed event without retaining its path or payload."""
        with self._lock:
            self._pending += 1

    # -- egress ----------------------------------------------------------

    def drain_count(self) -> int:
        """Take all observations since the last drain, without database I/O."""
        with self._lock:
            pending, self._pending = self._pending, 0
        return pending

    def attach(self, observer: object, *, complete: bool) -> None:
        """Bind a started observer, claiming liveness coverage from now on.

        Called once at startup, after the observer thread is running -- the
        handler is already bound to this session, so the session that records
        events must be the one that owns the observer.
        """
        self._observers = (*self._observers, observer)
        self._alive_latched = complete

    @property
    def alive(self) -> bool:
        """Whether every observer has stayed up for the whole session."""
        if not self._alive_latched:
            return False
        for observer in self._observers:
            try:
                if not observer.is_alive():
                    self._alive_latched = False
                    return False
            except Exception:  # noqa: BLE001 - an unqueryable observer is not proof
                self._alive_latched = False
                return False
        return True

    def close(self) -> None:
        """Stop observers. Idempotent and never raises."""
        if self._closed:
            return
        self._closed = True
        for observer in self._observers:
            for method, args in (("stop", ()), ("join", (5.0,))):
                call = getattr(observer, method, None)
                if call is None:
                    continue
                try:
                    call(*args)
                except Exception:  # noqa: BLE001 - teardown is best-effort
                    pass


def _make_handler(session: HintCaptureSession):
    """Build a watchdog handler that forwards events into ``session``."""
    from watchdog.events import FileSystemEventHandler

    class _Handler(FileSystemEventHandler):
        def on_created(self, event):
            if not event.is_directory:
                session.note_event()

        def on_modified(self, event):
            if not event.is_directory:
                session.note_event()

        def on_deleted(self, event):
            if not event.is_directory:
                session.note_event()

        def on_moved(self, event):
            if event.is_directory:
                return
            # Both endpoints matter: the old identity disappears and a new one
            # may appear, and the inventory will confirm which actually did.
            session.note_event()
            session.note_event()

    return _Handler()


def start_hint_capture(configs: Iterable[object]) -> HintCaptureSession:
    """Start capturing file-system hints for one candidate build.

    ``configs`` is the same resolved-workspace iterable the inventory capture
    reads. ``derive_watch_specs`` selects the build's source targets; the daemon
    separately watches each workspace root recursively.

    Returns an inert session (``alive`` False, empty drains) when ``watchdog``
    is unavailable or no watched directory exists yet -- both are missing
    evidence, not failures.
    """
    configs = list(configs)
    observer_factory = _observer_class()
    if observer_factory is None:
        return HintCaptureSession()
    specs = [
        (directory, recursive)
        for directory, recursive in derive_watch_specs(configs)
        if file_probe.path_exists(directory)
    ]
    if not specs:
        return HintCaptureSession()

    session = HintCaptureSession()
    handler = _make_handler(session)
    observer = observer_factory()
    scheduled = 0
    for directory, recursive in specs:
        try:
            observer.schedule(handler, str(directory), recursive=recursive)
            scheduled += 1
        except (OSError, RuntimeError):
            # An unwatchable directory costs evidence for that subtree only.
            continue
    if not scheduled:
        return session
    try:
        observer.start()
    except RuntimeError:
        session.attach(observer, complete=False)
        session.close()
        return session
    session.attach(observer, complete=scheduled == len(specs))
    return session


__all__ = [
    "HintCaptureSession",
    "start_hint_capture",
]
