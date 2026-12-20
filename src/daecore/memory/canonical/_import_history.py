"""Checkpoint-owned evidence of verified memory imports."""
from __future__ import annotations

import hashlib
from contextlib import closing

from daecore.memory.canonical.errors import MemoryStoreIntegrityError


class ImportHistory:
    """Local publication records share their manifest's transaction and restore boundary."""

    def __init__(self, config, master_key):
        from daecore.memory.canonical.location import resolve_memory_store_location
        from daecore.security.key_material import derive_memory_key

        self.directory = resolve_memory_store_location(config).store_dir
        self.key = derive_memory_key(master_key)

    def _open(self, mode):
        from daecore.memory.canonical.database import CanonicalDatabase

        return closing(CanonicalDatabase(self.directory, self.key, mode=mode))

    def record(self, export_id, digest, payload):
        from daecore.memory.canonical._transfer import already_applied
        from daecore.operations.context import require_operation_authority
        from daecore.operations.contract import Authority, Effect

        require_operation_authority(Authority.CANONICAL_STORE, Effect.REPLACE)
        with self._open('active') as store:
            store.finish_check()
            with store._worker_transaction() as conn:
                if not already_applied(conn, export_id, digest):
                    raise MemoryStoreIntegrityError('missing import manifest binding')
                conn.executemany('INSERT INTO daecore_meta(key,value) VALUES (?,?)', (
                    ('import_proof:' + export_id, hashlib.sha256(payload).hexdigest()),
                    ('import_result:' + export_id, payload.decode('utf-8')),
                ))
        if self.read(export_id, digest) != payload:
            raise MemoryStoreIntegrityError('the import result did not persist')

    def read(self, export_id, digest):
        from daecore.memory.canonical._transfer import already_applied

        with self._open('recovery-ro') as store, store.query_snapshot(frozen=True) as reader:
            conn = reader._connection()
            if not already_applied(conn, export_id, digest):
                raise MemoryStoreIntegrityError('the import is no longer in this store')
            keys = ('import_result:' + export_id, 'import_proof:' + export_id)
            values = dict(conn.execute('SELECT key,value FROM daecore_meta WHERE key IN (?,?)', keys))
            if not values:
                return None
            data = values.get(keys[0])
            if not isinstance(data, str) or len(data) > 32768:
                raise MemoryStoreIntegrityError('the protected import result is missing or unreadable')
            payload = data.encode('utf-8')
            if hashlib.sha256(payload).hexdigest() != values.get(keys[1]):
                raise MemoryStoreIntegrityError('the protected import result does not match its publication')
            return payload
