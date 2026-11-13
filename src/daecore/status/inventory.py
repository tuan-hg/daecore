"""Read-only installation totals, with explicitly dated watch observations."""
from __future__ import annotations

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

    def __init__(self):
        self._store = None
        self._next_refresh = 0.0
        self._snapshot = {}

    def close(self):
        if self._store is not None:
            self._store.close()
            self._store = None

    def sample(self) -> dict:
        if self._snapshot and time.monotonic() < self._next_refresh:
            return self._snapshot
        result = {}
        for section, read in (('memory', self._memory), ('corpus', read_corpus_inventory)):
            observed_at = utc_now().isoformat()
            try:
                data = read()
                result[section] = {'state': 'available', 'observed_at': observed_at,
                                   'data': data, 'error': None, 'interrupted': False}
            except Exception as exc:  # noqa: BLE001 - independent observation boundary
                from daecore.storage.database import is_database_interruption

                previous = self._snapshot.get(section, {})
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
        self._next_refresh = time.monotonic() + INVENTORY_REFRESH_SECONDS
        return result

    def _memory(self):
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
                return empty_inventory_counts()
            budget['timeout_seconds'] = FIRST_READ_SECONDS
        result = self._store.database.inventory_counts(consent=consent_state(), now=utc_now(),
                                                       prove_rows=False, **budget)
        result['bytes'] = self._store.database.store_path.stat().st_size
        return result


def read_corpus_inventory() -> dict:
    """Group corpus rows once; no payloads, vectors, source walks or writes."""
    from daecore.storage.index import connections
    from daecore.storage.index.generations import capture_generation_snapshot, observed_index_base

    snapshot = capture_generation_snapshot(observed_index_base())
    if not file_probe.path_exists(snapshot.path):
        if snapshot.generation is not None:
            raise FileNotFoundError('the published index generation is missing')
        return {'generation': None, 'chunks': 0, 'files': 0, 'workspaces': []}
    deadline = time.monotonic() + 2.0
    conn = connections.open_db_readonly(snapshot.path, allow_wal=True, require_current_schema=True, metadata_only=True, deadline=deadline)
    try:
        conn.execute('BEGIN')
        workspaces = corpus_counts(conn)
        return {'generation': snapshot.generation, 'chunks': sum(row['chunks'] for row in workspaces),
                'files': sum(row['files'] for row in workspaces), 'workspaces': workspaces}
    finally:
        conn.close()


def corpus_counts(conn) -> list[dict]:
    """Per-workspace chunks and files, as status and ``sources`` both report them."""
    return [dict(row) for row in conn.execute(
        """SELECT workspace_id, COUNT(*) AS chunks,
                  COUNT(DISTINCT source_path) AS files
           FROM chunks WHERE memory_id IS NULL GROUP BY workspace_id
           ORDER BY workspace_id""",
    ).fetchall()]


def read_inventory() -> dict:
    reader = InventoryReader()
    try:
        return reader.sample()
    finally:
        reader.close()
