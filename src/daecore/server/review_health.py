"""Dated hygiene counts for authenticated health. Polling never waits for a copy search."""
import json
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
from daecore.storage.index.hygiene_review import review_counts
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

    def _failed(self, errors, counts=None, signals=None):
        """Publish under the lock. With no valid revision the next success must count again."""
        now = utc_now()
        current = {ws: (type_name(exc), _index_unavailable(exc)) for ws, exc in errors.items()}
        for ws, (kind, expected) in current.items():
            if (self.error or {}).get(ws) != (kind, expected) and not expected:
                _LOG.warning('Document review count is unknown for %s (%s)', ws or 'the index', kind)
        self.error = current
        self.revision = None
        self.retry = time.monotonic() + _RETRY_SECONDS
        self.observation = {'state': 'partial' if counts else 'unknown', 'observed_at': now.isoformat(),
                            'flagged_files': counts or None,
                            'signal_counts': signals or None,
                            'retry_at': (now + timedelta(seconds=_RETRY_SECONDS)).isoformat()}
        kinds = {kind for kind, _ in current.values()}
        if len(kinds) == 1:
            self.observation['error'], = kinds
        if None not in current:
            self.observation['workspace_errors'] = {ws: kind for ws, (kind, _) in current.items()}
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
                return self._failed({None: exc})

    def _observe(self, context):
        registry = load_registry_cached()
        scopes = tuple(entry.workspace_id for entry in registry.serving_workspaces())
        if not scopes:
            with self.lock:
                self.key = self.revision = self.error = None
                self.retry = 0.
                self.observation = {'observed_at': utc_now().isoformat(), 'flagged_files': {}, 'signal_counts': {}}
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
                    counts, signals, errors = {}, {}, {}
                    for ws in scopes:
                        try:
                            counts[ws], signals[ws] = review_counts(conn, ws, visibility=view.visibility(ws))
                        except Exception as exc:  # noqa: BLE001 - account for this scope and finish the others
                            errors[ws] = exc
                    with self.lock:
                        if self.key == key:
                            _update_offer_counts(counts, claim=False)
                            if errors:
                                self._failed(errors, counts, signals)
                                return
                            self.observation = {'observed_at': utc_now().isoformat(), 'flagged_files': counts,
                                                'signal_counts': signals}
                            self.revision = revision
                            self.error = None
            except Exception as exc:  # noqa: BLE001 - the background worker publishes a failed observation
                with self.lock:
                    if self.key == key:
                        self._failed({None: exc})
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

    def cleanup_offers(self, observation, scopes):
        """Claim new or increased counts for a live agent reply. HTTP polls never consume an offer."""
        with self.lock:
            if observation is None or observation is not self.observation:
                return set()
            measured = {ws: n for ws, n in (observation.get('flagged_files') or {}).items() if ws in scopes}
            return _update_offer_counts(measured, claim=True)


def _update_offer_counts(counts, *, claim):
    """Under the measurement lock, lower counts on observation and raise them only on an agent claim."""
    from daecore._atomic_file import publish_bytes
    from daecore.paths import home

    if not counts:
        return set()
    receipt = home() / 'document-review-offers.json'
    try:
        try:
            saved = json.loads(receipt.read_bytes())
        except FileNotFoundError:
            saved = {}
        except (ValueError, RecursionError):
            saved = None
        previous = {ws: n for ws, n in saved.items() if type(n) is int and n >= 0} if isinstance(saved, dict) else {}
        updated = previous.copy()
        offers = set()
        for ws, n in counts.items():
            before = previous.get(ws, 0)
            if n < before:
                updated[ws] = n
            elif claim and n > before:
                updated[ws] = n
                offers.add(ws)
        if saved != previous or updated != previous:
            publish_bytes(receipt, json.dumps(updated, sort_keys=True).encode())
        return offers
    except OSError as exc:
        _LOG.warning('Could not record the document cleanup offer (%s)', type_name(exc))
        return set()


document_review = ReviewHealth()
