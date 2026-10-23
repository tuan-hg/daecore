"""Filesystem event filtering, coalescing notifications and content-free outcomes."""
from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

from daecore import exception_text
from daecore.observability import query_log
from daecore.observability.semconv import validate_event_record
from daecore.relay_support.diagnostics import stderr_note

# watchdog's default Windows mask also reports last-access, attribute, and
# security changes as modifications; an ACL change on a workspace root then
# arrives as an edit of every file under it. The mask is a module global read
# at every directory read, so narrowing it before an observer starts covers
# every watch of every observer in this process, including the build's
# hint-capture observer, which wants the same edits and nothing more.
_WINDOWS_EDIT_NOTIFY_FLAGS = (
    'FILE_NOTIFY_CHANGE_FILE_NAME',
    'FILE_NOTIFY_CHANGE_DIR_NAME',
    'FILE_NOTIFY_CHANGE_SIZE',
    'FILE_NOTIFY_CHANGE_LAST_WRITE',
    'FILE_NOTIFY_CHANGE_CREATION',
)


def _append_watcher_failed(error: str) -> None:
    """Record that this process's watcher boot did not produce a live watcher."""
    append_reindex_event({
        'kind': 'watcher_failed',
        'inserted': 0, 'deleted': 0, 'unchanged': 0, 'chunk_count': 0,
        'error': error,
        'pid': os.getpid(),
    })


def _append_native_watcher_failed(error: str) -> None:
    """Record failure of the independent native-memory filesystem observer."""
    append_reindex_event({
        'kind': 'native_watcher_failed',
        'error': error,
        'pid': os.getpid(),
    })


def append_reindex_event(event: dict) -> None:
    """Append one event line to reindex_events.jsonl. Best-effort.

    Schema (v1) includes ordinary delta outcomes plus explicit watcher
    lifecycle, overload-recovery, durable-pause, and native-sync records.
    Common delta fields are:
        {
          "ts": "<ISO8601 UTC>",
          "kind": "created" | "modified" | "deleted" | "no_match"
                | "no_chunks" | "error",
          "source_path": "<repo-relative posix>" (omitted on watcher_failed),
          "inserted": <int>, "deleted": <int>, "unchanged": <int>,
          "chunk_count": <int>,
          "duration_ms": <int> (apply latency; omitted on watcher_failed),
          "error": "<msg>" (only on watcher_failed)
        }
    """
    import json as _json
    from datetime import UTC as _UTC
    from datetime import datetime as _dt

    from daecore.observability.rotate import append_with_rotation as _rotate_append
    try:
        path = query_log.reindex_log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        full = {'ts': _dt.now(_UTC).strftime('%Y-%m-%dT%H:%M:%S.%f')[:-3] + 'Z', **event}
        issues = validate_event_record('reindex_events', full, file=path.name)
        if issues:
            stderr_note(f"daecore reindex_log: dropped invalid event ({issues[0].message})", bounded=True)
            return
        line = _json.dumps(full, ensure_ascii=False, separators=(',', ':')) + '\n'
        _rotate_append(path, line)
    except OSError as e:
        stderr_note(f"daecore reindex_log: append failed ({exception_text.reason(e)})", bounded=True)


def _stat_identity(path: Path) -> tuple[int, int] | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return (stat.st_mtime_ns, stat.st_size)


class _ModificationGate:
    """Admit a modified event only when the file's identity moved.

    Windows raises a "modified" notification for a last-access or attribute
    update, so with NTFS access times enabled every first read of a source
    file in an hour arrives as an edit. A modified event is admitted only when
    the file's ``(mtime_ns, size)`` moved since the last admitted event for
    that path; the first event after boot always passes, and the bytes check
    behind the gate answers a true repeat for one hash. Each observer handler
    owns one gate, so two observers watching the same file each see their own
    transition, and a handler consults it only for paths it accepts, so the
    map holds source files and nothing else.
    """

    # FAT, exFAT, and some SMB shares round mtime to whole seconds, so two
    # same-size saves inside one tick share an identity. A file written within
    # this window is admitted regardless; the bytes check settles it.
    SETTLE_SECONDS = 2.0

    def __init__(self) -> None:
        self._seen: dict[str, tuple[int, int]] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _key(path: Path) -> str:
        return os.path.normcase(str(path))

    def observable(self, path: Path) -> bool:
        """True when ``path`` changed size or mtime since its last admitted event."""
        identity = _stat_identity(path)
        if identity is None:
            return True  # vanished between the event and the stat: the delta decides
        key = self._key(path)
        with self._lock:
            previous = self._seen.get(key)
            self._seen[key] = identity
        if previous != identity:
            return True
        return time.time() - identity[0] / 1e9 < self.SETTLE_SECONDS

    def forget(self, path: Path) -> None:
        with self._lock:
            self._seen.pop(self._key(path), None)

    def forget_tree(self, root: Path) -> None:
        """Drop every entry under a deleted or renamed directory."""
        prefix = self._key(root).rstrip(os.sep) + os.sep
        with self._lock:
            for key in [key for key in self._seen if key.startswith(prefix)]:
                del self._seen[key]


def narrow_windows_notify_flags() -> None:
    """Subscribe Windows observers to edits, creations, and renames only."""
    if sys.platform != 'win32':
        return
    try:
        from watchdog.observers import winapi

        mask = 0
        for name in _WINDOWS_EDIT_NOTIFY_FLAGS:
            mask |= int(getattr(winapi, name))
    except Exception:  # noqa: BLE001 - an unknown backend keeps its own mask
        return
    winapi.WATCHDOG_FILE_NOTIFY_FLAGS = mask


def create_observer():
    """Construct a service observer whose native cleanup tolerates retries."""
    from watchdog.observers import Observer

    narrow_windows_notify_flags()
    if sys.platform != 'win32':
        return Observer()

    # Observer already selected and imported its backend. Preserve polling
    # fallback and replacement factories without importing a failed backend.
    windows = sys.modules.get('watchdog.observers.read_directory_changes')
    if windows is None or Observer is not windows.WindowsApiObserver:
        return Observer()

    from watchdog.observers.api import BaseObserver

    class CloseOnceWindowsEmitter(windows.WindowsApiEmitter):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._close_lock = threading.Lock()
            self._close_completed = False

        def on_thread_stop(self):
            # watchdog keeps the closed HANDLE and calls this hook on every
            # stop. A later stop must not close a reused OS handle. Leave its
            # read-side fields alone; serialize only the native cleanup hook.
            with self._close_lock:
                if not self._close_completed:
                    super().on_thread_stop()
                    self._close_completed = True

    return BaseObserver(CloseOnceWindowsEmitter)


def _native_sync_event(report, source_path: str, duration_ms: int) -> dict:
    """One native_memory_sync event, shaped to the reindex_events schema."""
    errors = [*report.errors, *(f'skipped: {item}' for item in report.skipped)]
    return {
        'kind': 'native_memory_sync',
        'source_path': source_path,
        'inserted': report.records_imported,
        'updated': report.records_updated,
        'deleted': report.records_withdrawn,
        'withdrawn': report.records_withdrawn,
        'pending_removal': report.records_pending_removal,
        'transient_unavailable_sources': report.transient_unavailable_sources,
        'unchanged': report.skipped_unchanged,
        'chunk_count': report.records_imported + report.records_updated,
        'duration_ms': duration_ms,
        'errors': errors,
        'substages': {
            stage: round(elapsed, 3) for stage, elapsed in sorted(report.stage_ms.items())
        },
        'unchanged_replays': report.unchanged_replays,
        'classification_deferred': report.classification_deferred,
    }


def _queue_error(kind: str, identity: str, exc: BaseException) -> None:
    append_reindex_event({
        'kind': 'error',
        'source_path': identity,
        'inserted': 0,
        'deleted': 0,
        'unchanged': 0,
        'chunk_count': 0,
        'error': f'{kind} queue callback failed: {exception_text.reason(exc)}',
    })


def _queue_exhausted(
    scope: str,
    attempts: int,
    reason: str,
    *,
    resumes: str,
) -> None:
    """Persist a visible receipt after bounded recovery attempts, naming what resumes the scope."""
    # attempts == 0 means the work never got a recovery attempt at all — a
    # shutdown drain retained it (e.g. admission fenced while the daemon was
    # stopping); "blocked after 0 recovery attempts" would misread as a
    # failure count.
    detail = (
        f'watcher scope blocked after {attempts} recovery attempts: {reason}'
        if attempts > 0
        else f'watcher scope retained unapplied work at shutdown: {reason}'
    )
    append_reindex_event({
        'kind': 'error',
        'source_path': scope,
        'inserted': 0,
        'deleted': 0,
        'unchanged': 0,
        'chunk_count': 0,
        'error': f'{detail}; {resumes}',
    })


def _native_queue_exhausted(scope: str, attempts: int, reason: str) -> None:
    # Maintenance-fence refusals DEFER (never exhaust), so reaching here means
    # the native sync itself failed repeatedly, each time against a freshly
    # read file list.
    _queue_exhausted(
        scope,
        attempts,
        reason,
        resumes='it resumes on its next change after a short cooldown or after the next full native-memory sync',
    )


def _scope_rearmed(scope: str) -> None:
    """A change after a blocked scope's cooldown re-armed its recovery."""
    append_reindex_event({
        'kind': 'watcher_unblocked',
        'scope': scope,
        'recovery': 'change-after-cooldown',
    })


def _on_corpus_queue_overflow(scope: str, dropped: int) -> None:
    append_reindex_event({
        'kind': 'watcher_overflow',
        'scope': scope,
        'dropped_paths': dropped,
        'recovery': 'workspace-inventory-rescan',
    })


def _on_native_queue_overflow(scope: str, dropped: int) -> None:
    append_reindex_event({
        'kind': 'native_watcher_overflow',
        'scope': scope,
        'dropped_paths': dropped,
        'recovery': 'native-source-reconciliation',
    })


def make_handler(*, accept, enqueue, accept_deleted=None):
    """Keep platform event ordering and repeated-modification filtering in one handler."""
    from watchdog.events import FileSystemEventHandler

    class Handler(FileSystemEventHandler):
        def __init__(self):
            super().__init__()
            self._gate = _ModificationGate()
            self._accept = accept
            self._accept_deleted = accept if accept_deleted is None else accept_deleted

        def on_created(self, event):
            if event.is_directory or not self._accept(event.src_path):
                return
            self._gate.observable(Path(event.src_path))
            enqueue(event.src_path)

        def on_modified(self, event):
            if event.is_directory or not self._accept(event.src_path):
                return
            if self._gate.observable(Path(event.src_path)):
                enqueue(event.src_path)

        def on_deleted(self, event):
            if event.is_directory:
                self._gate.forget_tree(Path(event.src_path))
                return
            self._gate.forget(Path(event.src_path))
            if self._accept_deleted(event.src_path):
                enqueue(event.src_path)

        def on_moved(self, event):
            if event.is_directory:
                self._gate.forget_tree(Path(event.src_path))
                return
            self._gate.forget(Path(event.src_path))
            if self._accept_deleted(event.src_path):
                enqueue(event.src_path)
            if self._accept(event.dest_path):
                self._gate.observable(Path(event.dest_path))
                enqueue(event.dest_path)

    return Handler()
