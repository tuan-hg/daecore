"""Read-only installation totals, with explicitly dated watch observations."""
from __future__ import annotations

import json
import time

from daecore import exception_text, file_probe
from daecore.time_utils import utc_now

INVENTORY_REFRESH_SECONDS = 30.0
# Each ``status`` run is a new process with only this read, and counting a large
# store can outlast a watch's two-second refresh, so the first read gets longer.
FIRST_READ_SECONDS = 30.0


class InventoryReader:
    """Count without proving every row of the store, as Doctor's integrity checks do;
    never run a population query on every tick.

    Failed refreshes retain a dated observation, explicitly marked retained.
    A first failure has no counts. The two authorities fail independently.
    """

    def __init__(self, *, recent_returns=False):
        self._store = None
        self._recent_returns = recent_returns
        self._next_refresh = 0.0
        self._snapshot = {}
        self._serving = None

    def close(self):
        if self._store is not None:
            self._store.close()
            self._store = None

    def sample(self, *, now=None, offline_review=False) -> dict:
        from daecore.retrieval.workspace_resolution import serving_workspace_ids

        now = now or utc_now()
        cached = time.monotonic() < self._next_refresh
        result = {}
        for section in ('memory', 'corpus'):
            prior = self._snapshot.get(section, {})
            previous = prior if section == 'memory' else {}
            try:
                if section == 'corpus':
                    serving = serving_workspace_ids()
                    # A dated count can be reused or retained only for the same visible membership.
                    if self._serving == (serving, offline_review):
                        previous = prior
                    self._serving = serving, offline_review
                if cached and previous:
                    result[section] = previous
                    continue
                data = self._memory(now) if section == 'memory' else read_corpus_inventory(
                    serving=serving, offline_review=offline_review)
                result[section] = {'state': 'available', 'observed_at': now.isoformat(),
                                   'data': data, 'error': None, 'interrupted': False}
            except Exception as exc:  # noqa: BLE001 - independent observation boundary
                from daecore.storage.database import is_database_interruption

                result[section] = {
                    'state': 'retained' if previous.get('data') is not None else 'unavailable',
                    'observed_at': previous.get('observed_at'),
                    'data': previous.get('data'),
                    'error': exception_text.reason(exc),
                    # Ran out of time or met other work holding the database; a later read can succeed.
                    'interrupted': isinstance(exc, TimeoutError) or is_database_interruption(exc),
                }
                if section == 'memory':
                    self.close()
        self._snapshot = result
        # Wait after completion; a slow observation cannot build a poll backlog.
        if not cached:
            self._next_refresh = time.monotonic() + INVENTORY_REFRESH_SECONDS
        return result

    def _memory(self, now):
        from daecore.config import load_config
        from daecore.memory.consent import consent_state
        from daecore.memory.store import (
            MemoryStore,
            StoreNotProvisionedError,
            empty_inventory_counts,
        )

        budget = {}
        if self._store is None:
            try:
                self._store = MemoryStore(load_config(), create=False, recovery_ro=True)
            except StoreNotProvisionedError:
                counts = empty_inventory_counts()
                if self._recent_returns:
                    from daecore.memory.canonical import recall_returns

                    counts.update(recall_returns.summary(None, now, sharing=False))
                return counts
            budget['timeout_seconds'] = FIRST_READ_SECONDS
        result = self._store.database.inventory_counts(consent=consent_state(), now=now, recent_returns=self._recent_returns,
                                                       prove_rows=False, **budget)
        result['bytes'] = self._store.database.store_path.stat().st_size
        return result


def read_corpus_inventory(*, serving=None, offline_review=False) -> dict:
    """Group corpus rows once; no payloads, vectors, source walks or writes."""
    from daecore.storage.index import connections
    from daecore.storage.index.generations import capture_generation_snapshot, observed_index_base

    snapshot = capture_generation_snapshot(observed_index_base())
    if not file_probe.path_exists(snapshot.path):
        if snapshot.generation is not None:
            raise FileNotFoundError('the published index generation is missing')
        if serving is None:
            from daecore.retrieval.workspace_resolution import serving_workspace_ids

            serving = serving_workspace_ids()
        return {'generation': None, 'chunks': 0, 'files': 0, 'workspaces': [
            {'workspace_id': ws, 'files': 0, 'chunks': 0, 'state_counts': None, 'flagged_files': None}
            for ws in sorted(serving)]}
    deadline = time.monotonic() + 2.0
    conn = connections.open_db_readonly(snapshot.path, allow_wal=True, require_current_schema=True, metadata_only=True, deadline=deadline)
    try:
        conn.execute('BEGIN')
        workspaces = corpus_counts(conn, serving=serving)
        if offline_review:
            scopes = [row['workspace_id'] for row in workspaces]
            counts = offline_review_counts(conn, scopes, scopes)
            for row in workspaces:
                total, _, error = counts[row['workspace_id']]
                row['flagged_files'] = total
                if error:
                    row['review_error'] = error
        return {'generation': snapshot.generation, 'chunks': sum(row['chunks'] for row in workspaces),
                'files': sum(row['files'] for row in workspaces), 'workspaces': workspaces}
    finally:
        conn.close()


def corpus_counts(conn, *, serving=None) -> list[dict]:
    """Passages, searchable files and ledger states for the same serving membership as a corpus read."""
    from daecore.retrieval.workspace_resolution import serving_workspace_ids
    from daecore.storage.index import file_ledger

    if serving is None:
        serving = serving_workspace_ids()
    searchable = {row['workspace_id']: dict(row) for row in conn.execute(
        """SELECT workspace_id, COUNT(*) AS chunks,
                  COUNT(DISTINCT source_path) AS files
           FROM chunks WHERE memory_id IS NULL AND workspace_id IN (SELECT value FROM json_each(?))
           GROUP BY workspace_id ORDER BY workspace_id""", (json.dumps(serving),),
    )}
    result = []
    for scope, counts in sorted(file_ledger.file_state_counts(conn, serving).items()):
        row = searchable.get(scope, {'workspace_id': scope, 'chunks': 0, 'files': 0})
        result.append(dict(row, state_counts=counts))
    return result


def offline_review_counts(conn, serving, requested):
    """Count visible files under the caller's existing read deadline, preserving each workspace's error."""
    from daecore.storage.database import is_database_interruption
    from daecore.storage.index.hygiene_review import review_counts
    from daecore.storage.index.link_view import IndexLinkView
    from daecore.workspace.registry import load_registry

    result = {}
    if requested:
        try:
            roots = {e.workspace_id: e.root_path for e in load_registry().workspaces}
            view = IndexLinkView(conn, serving, roots=roots)
        except Exception as exc:  # noqa: BLE001 - the ledger counts remain usable
            return dict.fromkeys(requested, (None, None, exception_text.type_name(exc)))
        remaining = iter(requested)
        for scope in remaining:
            try:
                total, signals = review_counts(conn, scope, visibility=view.visibility(scope))
                result[scope] = total, signals, None
            except Exception as exc:  # noqa: BLE001 - each workspace retains its own result
                result[scope] = None, None, exception_text.type_name(exc)
                if isinstance(exc, TimeoutError) or is_database_interruption(exc):
                    result.update(dict.fromkeys(remaining, result[scope]))
                    break
    return result


def read_inventory(*, recent_returns=False, now=None, offline_review=False) -> dict:
    reader = InventoryReader(recent_returns=recent_returns)
    try:
        return reader.sample(now=now, offline_review=offline_review)
    finally:
        reader.close()
