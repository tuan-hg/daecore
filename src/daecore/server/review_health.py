"""Dated hygiene counts for authenticated health. Polling never waits for a copy search."""
import logging
import sqlite3
import threading
import time
from contextlib import closing
from datetime import timedelta

from daecore.exception_text import type_name
from daecore.storage.database import EncryptedDbUnavailable
from daecore.storage.index import connections
from daecore.storage.index.generations import (
    GenerationSnapshotChangedError,
    capture_generation_snapshot,
)
from daecore.storage.index.hygiene_review import flagged_file_count
from daecore.storage.index.key import IndexKeyUnavailable
from daecore.storage.index.link_revisions import links_revision
from daecore.storage.index.link_view import IndexLinkView
from daecore.time_utils import utc_now
from daecore.workspace.registry import load_registry_cached

# Polling health coalesces background copy searches and retries a failed measurement after a minute.
_RETRY_SECONDS = 60.0
_LOG = logging.getLogger(__name__)


def _index_unavailable(exc):
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, (FileNotFoundError, EncryptedDbUnavailable, IndexKeyUnavailable, GenerationSnapshotChangedError)):
            return True
        if (getattr(exc, 'sqlite_errorcode', 0) or 0) & 0xff in (
                sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED, sqlite3.SQLITE_CANTOPEN):
            return True
        exc = exc.__cause__
    return False


class ReviewHealth:
    def __init__(self):
        self.lock = threading.Lock()
        self.key = self.observation = self.revision = None
        self.busy = False
        self.retry = 0.
        self.error = None

    def _failed(self, exc):
        """Publish under the lock. With no valid revision the next success must count again."""
        now = utc_now()
        kind = type_name(exc)
        error = kind, _index_unavailable(exc)
        if error != self.error and not error[1]:
            _LOG.warning('Document review count is unknown (%s)', kind)
        self.error = error
        self.revision = None
        self.retry = time.monotonic() + _RETRY_SECONDS
        self.observation = {'state': 'unknown', 'observed_at': now.isoformat(), 'flagged_files': None,
                            'error': kind, 'retry_at': (now + timedelta(seconds=_RETRY_SECONDS)).isoformat()}
        return self.observation

    def observe(self, context):
        with self.lock:
            if self.key is None and time.monotonic() < self.retry:
                return self.observation
        try:
            return self._observe(context)
        except Exception as exc:  # noqa: BLE001 - scope, snapshot and scheduling failures are reported in health
            with self.lock:
                self.key = None
                return self._failed(exc)

    def _observe(self, context):
        registry = load_registry_cached()
        scopes = tuple(entry.workspace_id for entry in registry.serving_workspaces())
        if not scopes:
            with self.lock:
                self.key = self.revision = self.error = None
                self.retry = 0.
                self.observation = {'observed_at': utc_now().isoformat(), 'flagged_files': {}}
                return self.observation
        snapshot = capture_generation_snapshot(context.config().index_path)
        roots = {entry.workspace_id: entry.root_path for entry in registry.workspaces}
        key = snapshot.path, snapshot.generation, scopes, tuple(roots.items())
        with self.lock:
            if self.key != key:
                self.key, self.revision, self.observation, self.retry = key, None, None, 0.
            if self.busy or time.monotonic() < self.retry:
                return self.observation
            self.busy = True
            previous = self.revision

        def measure():
            try:
                with closing(connections.open_db_readonly(snapshot.path, allow_wal=True, require_current_schema=True,
                                                           metadata_only=True)) as conn:
                    conn.execute('BEGIN')
                    view = IndexLinkView(conn, scopes, roots=roots)
                    # A same-byte edit can change the time used to order two versions
                    # without changing either document. Refresh after its next sweep too.
                    epochs = tuple(conn.execute(
                        'SELECT membership_epoch FROM ledger_workspaces WHERE workspace_id=?', (ws,),
                    ).fetchone() for ws in scopes)
                    revision = links_revision(conn, scopes, view.visibility), tuple(r[0] if r else None for r in epochs)
                    if revision == previous:
                        return
                    counts = {ws: flagged_file_count(conn, ws, visibility=view.visibility(ws)) for ws in scopes}
                    with self.lock:
                        if self.key == key:
                            self.observation = {'observed_at': utc_now().isoformat(), 'flagged_files': counts}
                            self.revision = revision
                            self.error = None
            except Exception as exc:  # noqa: BLE001 - the background worker publishes a failed observation
                with self.lock:
                    if self.key == key:
                        self._failed(exc)
            finally:
                with self.lock:
                    self.busy = False
                    if self.key == key:
                        self.retry = time.monotonic() + _RETRY_SECONDS

        try:
            started = context.run_background('daecore-document-review-counts', measure)
        except BaseException:
            with self.lock:
                self.busy = False
            raise
        with self.lock:
            if not started:
                self.busy = False
            return self.observation
