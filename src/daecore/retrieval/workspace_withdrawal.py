"""Prepare one corpus withdrawal without opening models or other source roots."""
from __future__ import annotations

import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from daecore.storage.index import connections, generations, metadata, pointer
from daecore.storage.index.document_writers import replace_workspace_documents


@dataclass
class PreparedWithdrawal:
    base: Path
    target: Path | None
    removed_chunks: int = 0
    published: bool = False

    def commit(self) -> None:
        if self.target is not None:
            generations.commit_generation(self.base, self.target)
        self.published = True


@contextmanager
def prepare_workspace_withdrawal(config, workspace_id: str, *, expected_config_hash: str):
    """Keep a copied generation unserved until membership preimages are rechecked."""
    from daecore.memory.projection_outbox import enqueue_query_result_withdrawals
    from daecore.retrieval.build.discovery import ws_discovery_inventory_key
    from daecore.retrieval.build.global_build import _discard_generation
    from daecore.retrieval.workspace_resolution import _ws_source_manifest_key

    base = Path(config.index_path)
    with generations.generation_lease(base):
        if not generations.index_exists(base):
            yield PreparedWithdrawal(base, None)
            return
        serving = pointer.resolve_index_path(base)
        generations.refuse_next_generation_candidate(base)
        target = generations.begin_generation(base)
        prepared = PreparedWithdrawal(base, target)
        referenced = False
        try:
            connections.snapshot_index_copy(serving, target)
            conn = connections.open_db(str(target))
            try:
                cursor = conn.execute(
                    'SELECT id FROM chunks WHERE workspace_id = ? AND memory_id IS NULL',
                    (workspace_id,),
                )
                while rows := cursor.fetchmany(512):
                    ids = [str(row[0]) for row in rows]
                    enqueue_query_result_withdrawals(conn, ids)
                    prepared.removed_chunks += len(ids)
                conn.execute('DELETE FROM chunks WHERE workspace_id = ? AND memory_id IS NULL', (workspace_id,))
                conn.execute('DELETE FROM chunk_parents WHERE workspace_id = ?', (workspace_id,))
                replace_workspace_documents(conn, workspace_id, ())
                conn.execute('DELETE FROM ingestion_reports WHERE workspace_id = ?', (workspace_id,))
                metadata.delete_meta(conn, _ws_source_manifest_key(workspace_id))
                metadata.delete_meta(conn, ws_discovery_inventory_key(workspace_id))
                # Only membership changed in this copy. A pending policy edit
                # on another workspace must remain pending after withdrawal.
                if metadata.get_meta(conn, 'config_hash') == expected_config_hash:
                    metadata.set_meta(conn, 'config_hash', config.registry_signature or '')
                metadata.set_meta(conn, 'indexed_at', str(int(time.time())))
                metadata.set_meta(conn, 'indexed_at_micro', repr(time.time()))
                metadata.set_meta(conn, 'rebuild_nonce', uuid.uuid4().hex)
                # IndexConnection.commit owns native lexical synchronization
                # and catalog payload durability; never bypass it with SQL COMMIT.
                conn.commit()
            except BaseException:
                conn.rollback()
                raise
            finally:
                conn.close()
            yield prepared
        except BaseException as exc:
            referenced = generations.generation_may_be_referenced(exc)
            raise
        finally:
            if not prepared.published and not referenced:
                _discard_generation(target)
        if prepared.published:
            generations.prune_generations(base)


def finish_removal(entry, *, confirm_absence=None, approve=None) -> dict:
    """Finish an admitted intent; a retry cannot select another registration."""
    from dataclasses import replace

    import tomlkit

    from daecore.config import (
        authority_config_path,
        config_from_authority,
        parse_authority_document,
        validate_authority_document,
    )
    from daecore.workspace.availability import RemovalDeferred, request_removal
    from daecore.workspace.config_transaction import run_removal_transaction
    from daecore.workspace.registry import load_registry

    registry = load_registry()
    current = registry.get(entry.workspace_id)
    if current is None:
        return {'workspace_id': entry.workspace_id, 'removed_chunks': 0, 'already_removed': True}
    if current != entry:
        raise RemovalDeferred('workspace changed before removal could finish')
    path = authority_config_path()
    preimage = path.read_bytes()
    original = parse_authority_document(preimage, source=path)
    validate_authority_document(original, registry)
    expected_config_hash = config_from_authority(original, registry=registry).registry_signature
    document = tomlkit.parse(preimage.decode('utf-8'))
    del document['workspace'][entry.workspace_id]
    postimage = tomlkit.dumps(document).encode('utf-8')
    remaining = replace(registry, workspaces=tuple(
        item for item in registry.workspaces if item.workspace_id != entry.workspace_id
    ))
    proposed = parse_authority_document(postimage, source=path)
    validate_authority_document(proposed, remaining)
    config = config_from_authority(proposed, registry=remaining)

    def compose(updated):
        if updated != remaining or path.read_bytes() != preimage:
            raise RemovalDeferred('configuration changed while corpus withdrawal was prepared')
        return postimage

    if approve is not None:
        from contextlib import closing

        count = 0
        if generations.index_exists(config.index_path):
            with closing(connections.open_db_readonly(config.index_path, allow_wal=True)) as conn:
                count = conn.execute('SELECT count(*) FROM chunks WHERE workspace_id = ? AND memory_id IS NULL',
                                     (entry.workspace_id,)).fetchone()[0]
        # Approval names the whole workspace, with its current count for
        # review. Never hold a generation or configuration lock at a prompt.
        if not approve(count):
            return {'workspace_id': entry.workspace_id, 'cancelled': True}
    with prepare_workspace_withdrawal(
        config, entry.workspace_id, expected_config_hash=expected_config_hash,
    ) as withdrawal:
        # Index preparation finishes before the durable fence. A failure here
        # leaves the registration unchanged and ordinary refreshes unblocked.
        if entry.availability != 'removing' or approve is not None:
            entry = request_removal(entry)
            registry = replace(registry, workspaces=tuple(
                entry if item.workspace_id == entry.workspace_id else item
                for item in registry.workspaces
            ))
        # Filesystem I/O happens outside the configuration locks. The probe
        # owner imposes a process deadline; cached errors cannot authorize expiry.
        if entry.missing_since:
            if entry.disabled or confirm_absence is None or not confirm_absence(entry):
                raise RemovalDeferred('fresh confirmed absence is required before automatic removal')
        run_removal_transaction(
            entry, expected_registry=registry, compose_authority=compose,
            before_publish=withdrawal.commit,
        )
    return {'workspace_id': entry.workspace_id, 'removed_chunks': withdrawal.removed_chunks,
            'already_removed': False}
