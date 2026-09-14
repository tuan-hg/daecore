"""Build-side capture of file-system events observed while a candidate builds.

The reconcile loop's authority is a COMPLETE normalized inventory re-hashed
from disk (see ``retrieval/build/inventory.py``). This module supplies the
other, weaker thing: durable replay hints and liveness evidence. A hint marks
where a change was seen and proves the observer was running; it can never
decide what gets read, applied, or published.

That asymmetry is what makes every degradation here safe. No ``watchdog``
installed, an observer that dies mid-build, an event outside every configured
root, or a burst that overruns the buffer all reduce the amount of *evidence*
recorded -- never the completeness of the capture the reconcile loop performs.
Absence of hints is therefore not an error and never blocks publication.

Hints live only in memory and in the candidate database; nothing is written
beside the index.
"""
from __future__ import annotations

import threading
import time
from collections.abc import Iterable
from pathlib import Path

from daecore.retrieval.build.state import append_event_hint
from daecore.retrieval.watch_specs import derive_watch_specs

# Bound the in-memory buffer so a rename storm degrades to a single 'overflow'
# marker instead of unbounded growth inside a long build.
HINT_BUFFER_LIMIT = 4096

# Kinds this module emits. Screened at ingress rather than at drain so an
# unexpected kind costs one hint instead of raising into the reconcile loop.
_EMITTED_KINDS = frozenset({"created", "modified", "deleted", "moved", "watch_error"})


def _observer_class():
    """Return the watchdog ``Observer`` class, or None when it is unavailable.

    Guarded exactly like the daemon watcher's import: ``watchdog`` is an
    optional runtime dependency, and its absence must degrade to no evidence
    rather than failing a build.
    """
    try:
        from watchdog.observers import Observer
    except ImportError:
        return None
    return Observer


def _workspace_roots(configs: Iterable[object]) -> list[tuple[str, Path]]:
    """Resolved ``(workspace_id, repo_root)`` pairs, longest root first."""
    roots: list[tuple[str, Path]] = []
    for config in configs:
        workspace_id = str(getattr(config, "workspace_id", "") or "")
        if not workspace_id:
            continue
        try:
            root = Path(config.repo_root).resolve()
        except OSError:
            continue
        roots.append((workspace_id, root))
    # Longest root wins so a nested workspace is attributed to itself.
    roots.sort(key=lambda pair: len(str(pair[1])), reverse=True)
    return roots


def _normalize(
    roots: list[tuple[str, Path]],
    abs_path: Path,
) -> tuple[str | None, str | None]:
    """Map an event path onto the inventory's identity convention.

    Returns ``(None, None)`` for a path no configured workspace owns: such an
    event is still liveness evidence, but attributing it to a workspace would
    be a guess.
    """
    from daecore.admission.discovery import DiscoveryContentSnapshotStore

    try:
        resolved = Path(abs_path).resolve()
    except OSError:
        return None, None
    for workspace_id, root in roots:
        if resolved == root or root in resolved.parents:
            key = DiscoveryContentSnapshotStore.source_key(root, resolved)
            if key.startswith("@absolute:"):
                return None, None
            return workspace_id, key.replace("\\", "/")
    return None, None


class HintCaptureSession:
    """Buffers observed events for one candidate build.

    Thread-safe: watchdog delivers events on its own threads while the build
    thread drains. ``note_event`` is the single ingress, so the handler stays a
    thin adapter and the buffering semantics are directly exercisable.
    """

    def __init__(
        self,
        configs: Iterable[object] = (),
        *,
        observers: tuple[object, ...] = (),
    ) -> None:
        self._roots = _workspace_roots(configs)
        self._observers = tuple(observers)
        self._lock = threading.Lock()
        self._buffer: list[tuple[float, str, str | None, str | None]] = []
        self._overflowed = False
        self._closed = False
        # Liveness is a latch: once evidence could have been missed, later
        # health cannot retroactively vouch for the gap.
        self._alive_latched = bool(observers)

    # -- ingress ---------------------------------------------------------

    def note_event(self, kind: str, abs_path: Path | str | None = None) -> None:
        """Buffer one observed event. Never raises into the observer thread."""
        if kind not in _EMITTED_KINDS:
            return
        workspace_id: str | None = None
        normalized_path: str | None = None
        if abs_path is not None:
            try:
                workspace_id, normalized_path = _normalize(self._roots, Path(abs_path))
            except Exception:  # noqa: BLE001 - evidence must never kill the watcher
                workspace_id, normalized_path = None, None
        observed_at = time.time()
        with self._lock:
            if len(self._buffer) >= HINT_BUFFER_LIMIT:
                self._overflowed = True
                return
            self._buffer.append((observed_at, kind, workspace_id, normalized_path))

    # -- egress ----------------------------------------------------------

    def drain_into(self, conn) -> int:
        """Append every buffered hint to the candidate. Caller owns the commit."""
        with self._lock:
            pending = self._buffer
            self._buffer = []
            overflowed = self._overflowed
            self._overflowed = False
        for observed_at, kind, workspace_id, normalized_path in pending:
            append_event_hint(
                conn,
                kind=kind,
                workspace_id=workspace_id,
                normalized_path=normalized_path,
                observed_at=observed_at,
            )
        if overflowed:
            append_event_hint(conn, kind="overflow")
        return len(pending) + (1 if overflowed else 0)

    def attach(self, observer: object) -> None:
        """Bind a started observer, claiming liveness coverage from now on.

        Called once at startup, after the observer thread is running -- the
        handler is already bound to this session, so the session that records
        events must be the one that owns the observer.
        """
        self._observers = (*self._observers, observer)
        self._alive_latched = True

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
                session.note_event("created", event.src_path)

        def on_modified(self, event):
            if not event.is_directory:
                session.note_event("modified", event.src_path)

        def on_deleted(self, event):
            if not event.is_directory:
                session.note_event("deleted", event.src_path)

        def on_moved(self, event):
            if event.is_directory:
                return
            # Both endpoints matter: the old identity disappears and a new one
            # may appear, and the inventory will confirm which actually did.
            session.note_event("moved", event.src_path)
            session.note_event("created", event.dest_path)

    return _Handler()


def start_hint_capture(configs: Iterable[object]) -> HintCaptureSession:
    """Start capturing file-system hints for one candidate build.

    ``configs`` is the same resolved-workspace iterable the inventory capture
    reads, so hints and inventory items share one path convention. Watch
    targets come from the shared ``derive_watch_specs`` derivation, so the
    build can never disagree with the daemon about which directories back a
    source.

    Returns an inert session (``alive`` False, empty drains) when ``watchdog``
    is unavailable or no watched directory exists yet -- both are missing
    evidence, not failures.
    """
    configs = list(configs)
    observer_factory = _observer_class()
    if observer_factory is None:
        return HintCaptureSession(configs)
    specs = [
        (directory, recursive)
        for directory, recursive in derive_watch_specs(configs)
        if directory.exists()
    ]
    if not specs:
        return HintCaptureSession(configs)

    session = HintCaptureSession(configs)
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
        return session
    session.attach(observer)
    return session


__all__ = [
    "HINT_BUFFER_LIMIT",
    "HintCaptureSession",
    "start_hint_capture",
]
