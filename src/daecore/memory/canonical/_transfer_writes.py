"""Export the store, and import a transfer or a restored copy into it."""
from __future__ import annotations

import json
from collections.abc import Iterable
from contextlib import contextmanager
from typing import Any

from daecore.memory.canonical import (
    _imported_files,
    _transfer,
)
from daecore.memory.canonical._removal_writes import RemovalWrites
from daecore.memory.canonical._store_writes import requires_store_effect
from daecore.memory.canonical.errors import MemoryStoreIntegrityError
from daecore.memory.records.schema import MemoryRecord
from daecore.operations.context import require_operation_authority
from daecore.operations.contract import Authority, Effect


class TransferWrites(RemovalWrites):
    """Read one coherent export, and add an import to the store whole or not at all."""

    def import_read_view(self, identities: Iterable[str], *, export_id: str, manifest_digest: str, registry, projects, selected_scopes=None):
        """Read the forget floor, matching memories and project offers from one pinned view."""
        from dataclasses import replace

        from daecore.memory.canonical.project_links import citation_work_bytes

        self._provision_snapshot_source()
        with self.query_snapshot(frozen=True) as reader:
            conn = reader._connection()
            plan = None
            if projects:
                plan = reader.project_view(registry).plan_import(projects, export_id)
                scopes = selected_scopes if selected_scopes is not None else [o.original_id for o in plan.offers if len(o.targets) == 1]
                plan = replace(plan, citation_bytes=citation_work_bytes(conn, scopes))
            return (reader.erasure_generation_floor(), _transfer.import_matches(conn, identities),
                    _transfer.already_applied(conn, export_id, manifest_digest), plan)

    @contextmanager
    def stage_import(self, work, members):
        """Lend an exclusion writer for this group's new database until its connection closes."""
        from daecore.memory.canonical.connections import STORE_FILENAME
        from daecore.memory.canonical.location import memory_store_location_for_home
        from daecore.memory.canonical.store_schema import _initialize_schema
        from daecore.private_files import control_directory
        from daecore.storage.database import open_encrypted_db

        require_operation_authority(Authority.RECOVERY_ARTIFACT, Effect.MUTATE)
        payload = work.payload_for('transfer-candidate')
        directory = memory_store_location_for_home(payload).store_dir
        path = directory / STORE_FILENAME
        if self.store_path != path or self._conn is not None or self._mode != 'active':
            raise ValueError('the staged store must belong to the import work group')
        # Never adopt an existing payload, including one redirected to another store.
        payload.mkdir(mode=0o700)
        with control_directory(directory, create=True, trusted=True):
            conn = self._conn = open_encrypted_db(path, self._key, durability='full')
            try:
                _initialize_schema(conn)
                self._commit_transfer(members, erasure_generation=0)

                def converge(exclusions, prepare_inverse, admit, *, converted_records):
                    if self._conn is not conn or work.payload_for('transfer-candidate') != payload:
                        raise ValueError('the staged import writer is closed or its work group changed')
                    require_operation_authority(Authority.RECOVERY_ARTIFACT, Effect.MUTATE)
                    return self._converge_exclusions(exclusions, prepare_inverse, admit, converted_records=converted_records)

                yield converge
            finally:
                self.close()

    def iter_transfer_snapshot(self, *, retained_event=None, project_registry=None) -> Iterable[tuple[str, Any]]:
        """Yield one coherent snapshot of the transferable families.

        Every row is read inside a single read transaction, so a concurrent
        writer cannot make the members disagree with each other. A held row
        refuses the whole read, and a malformed row raises rather than being
        quarantined: transfer opens the source read-only and never mutates it.
        Yields ``('meta', dict)`` first, whose ``file_places`` names where each
        imported memory with a place is in its file, then ``('record', MemoryRecord)`` in
        ``(created_at, id)`` order, events in stored order, then the decisions that own their effects.
        """
        self._provision_snapshot_source()
        with self.query_snapshot(frozen=True) as reader:
            members = _transfer.members(reader._connection(), retained_event=retained_event)
            kind, metadata = next(members)
            if project_registry is not None:
                metadata['projects'] = reader.project_view(project_registry)
            # Where each imported memory is in its file, from the same snapshot as the memories.
            metadata['file_places'] = _imported_files.read_placed(reader._connection())
            yield kind, metadata
            yield from members

    def import_projection_records(self, obligations):
        """Read only the newly queued identities, in bounded batches, from a single snapshot."""
        from itertools import batched

        self._provision_snapshot_source()
        with self.query_snapshot(frozen=True) as reader:
            conn = reader._connection()
            for batch in batched(obligations, 128):
                rows = conn.execute(
                    'SELECT r.id,r.document,o.seq,o.op FROM json_each(?) wanted '
                    'JOIN records r ON r.id=wanted.value JOIN projection_outbox o ON o.record_id=r.id '
                    'ORDER BY wanted.key', (json.dumps([item[1] for item in batch]),))
                for (seq, identity, op), row in zip(batch, rows, strict=True):
                    if (row[2], row[0], row[3]) != (seq, identity, op):
                        raise MemoryStoreIntegrityError('the selected projection obligation changed')
                    record = MemoryRecord.from_dict(json.loads(row[1]))
                    if record.id != identity or op != ('upsert' if record.is_current else 'delete'):
                        raise MemoryStoreIntegrityError('the projection obligation disagrees with its memory')
                    yield record

    @requires_store_effect(Effect.MUTATE)
    def link_replayed_projects(self, registry, manifest, digest, observation, pairs):
        from daecore.memory.canonical.project_links import apply_import, project_view

        with self._worker_transaction() as conn:
            if not _transfer.already_applied(conn, manifest.export_id, digest):
                return False
            plan = project_view(conn, registry).plan_import(manifest.projects, manifest.export_id)
            if plan.observation != observation:
                return False
            apply_import(conn, plan, pairs, enqueue=True)
            return True

    def kept_project_citations(self, scopes, through):
        """Stream existing holders from the same before-store boundary used by verification."""
        with self.query_snapshot(frozen=True) as reader:
            conn = reader._connection()
            rows = conn.execute(
                'SELECT document FROM records WHERE rowid<=? AND id IN '
                '(SELECT holder_id FROM canonical_citations WHERE scope IN (SELECT value FROM json_each(?))) '
                'ORDER BY id', (through, json.dumps(scopes)))
            for row in rows:
                yield MemoryRecord.from_dict(json.loads(row[0]))

    def verified_import_members(self, proof):
        """Read the retained identity set and the added history from one coherent snapshot."""
        self._provision_snapshot_source()
        with self.query_snapshot(frozen=True) as reader:
            conn = reader._connection()
            _transfer.verify_kept(conn, proof)
            yield from _transfer.members(conn, previous=proof)

    @requires_store_effect(Effect.REPLACE)
    def acknowledge_import_projection(self, obligations):
        with self._worker_transaction() as conn:
            for seq, identity, op in obligations:
                if conn.execute('DELETE FROM projection_outbox WHERE seq=? AND record_id=? AND op=?',
                                (seq, identity, op)).rowcount != 1:
                    raise MemoryStoreIntegrityError('the projection obligation changed during publication')

    @requires_store_effect(Effect.REPLACE)
    def publish_transfer(
        self,
        members: Iterable[tuple[str, Any]],
        *,
        erasure_generation: int,
        export_id: str,
        manifest_digest: str,
        duplicates: Iterable[tuple[str, Any]] = (),
        project_change=None,
    ) -> _transfer.ImportWrite:
        """Return the committed obligations and the evidence needed for independent readback."""
        from daecore.digests import is_sha256
        from daecore.memory.records.contracts import is_revision_token

        if not is_revision_token(export_id) or not is_sha256(manifest_digest):
            raise ValueError('invalid export identity or manifest digest')
        return self._commit_transfer(members, erasure_generation=erasure_generation,
                                     binding=(export_id, manifest_digest), duplicates=duplicates, project_change=project_change)

    def _commit_transfer(self, members, *, erasure_generation, binding=None, duplicates=(), project_change=None):
        conn = self._connection()
        try:
            conn.execute('BEGIN IMMEDIATE')
            write = _transfer.start_import(conn) if binding is not None else None
            counts = _transfer.publish(conn, members, erasure_generation=erasure_generation,
                                       binding=binding, duplicates=duplicates, write=write, project_change=project_change)
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        if write is not None:
            write.counts = counts
        return write
