"""Prepare one corpus withdrawal without opening models or other source roots."""
from __future__ import annotations

import hashlib
import time
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daecore.storage.index import connections, file_ledger, generations, metadata, pointer
from daecore.storage.index.document_writers import replace_workspace_documents
from daecore.storage.index.name_inventory import remove_workspace_inventory


@dataclass(frozen=True)
class RemovalInventory:
    chunk_count: int
    documents: tuple[str, ...]
    digest: str


def _inventory(connection, workspace_id: str) -> RemovalInventory:
    """One scan of selected chunk identities and one of document identities/bytes."""
    digest = hashlib.sha256()
    count = 0
    for row in connection.execute('SELECT id FROM chunks WHERE workspace_id=? AND memory_id IS NULL ORDER BY id',
                                  (workspace_id,)):
        digest.update(str(row[0]).encode('utf-8') + b'\0')
        count += 1
    documents = []
    for row in connection.execute('SELECT id,source_path,hex(input_sha256_bytes),corpus_state FROM documents '
                                  'WHERE workspace_id=? ORDER BY id', (workspace_id,)):
        for value in row:
            digest.update(str(value).encode('utf-8') + b'\0')
        documents.append(str(row[1]))
    return RemovalInventory(count, tuple(sorted(documents)), digest.hexdigest())


def removal_inventory(config, workspace_id: str) -> RemovalInventory:
    from daecore.sqlite_identity import read_snapshot

    if not generations.index_exists(config.index_path):
        return RemovalInventory(0, (), hashlib.sha256().hexdigest())
    deadline = time.monotonic() + 5.0
    with closing(connections.open_db_readonly(config.index_path, allow_wal=True, require_current_schema=True, metadata_only=True, deadline=deadline)) as connection:
        with read_snapshot(connection):
            return _inventory(connection, workspace_id)


@dataclass(frozen=True)
class RemovalPlan:
    entry: Any
    registry: Any
    remaining: Any
    config: Any
    config_path: Path
    preimage: bytes
    postimage: bytes
    expected_config_hash: str
    inventory: RemovalInventory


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
def prepare_workspace_withdrawal(config, workspace_id: str, *, expected_config_hash: str,
                                 expected_inventory: RemovalInventory | None = None):
    """Keep a copied generation unserved until membership preimages are rechecked."""
    from daecore.memory.projection_outbox import enqueue_query_result_withdrawals
    from daecore.retrieval.build.discovery import ws_discovery_inventory_key
    from daecore.retrieval.build.global_build import discard_generation
    from daecore.retrieval.workspace_resolution import ws_source_manifest_key

    base = Path(config.index_path)
    with generations.generation_lease(base):
        if not generations.index_exists(base):
            if expected_inventory is not None and expected_inventory != removal_inventory(config, workspace_id):
                raise ValueError('indexed files changed after removal approval; review a new plan')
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
                if expected_inventory is not None and _inventory(conn, workspace_id) != expected_inventory:
                    raise ValueError('indexed files changed after removal approval; review a new plan')
                prepared.removed_chunks = conn.execute(
                    'SELECT COUNT(*) FROM chunks WHERE workspace_id = ? AND memory_id IS NULL', (workspace_id,),
                ).fetchone()[0]
                enqueue_query_result_withdrawals(conn, (str(row[0]) for row in conn.execute(
                    'SELECT id FROM chunks WHERE workspace_id = ? AND memory_id IS NULL ORDER BY id', (workspace_id,),
                )))
                conn.execute('DELETE FROM chunks WHERE workspace_id = ? AND memory_id IS NULL', (workspace_id,))
                conn.execute('DELETE FROM chunk_parents WHERE workspace_id = ?', (workspace_id,))
                replace_workspace_documents(conn, workspace_id, ())
                remove_workspace_inventory(conn, workspace_id)
                conn.execute('DELETE FROM ingestion_reports WHERE workspace_id = ?', (workspace_id,))
                file_ledger.clear_workspace(conn, workspace_id)
                metadata.delete_meta(conn, ws_source_manifest_key(workspace_id))
                metadata.delete_meta(conn, ws_discovery_inventory_key(workspace_id))
                # Only membership changed in this copy. A pending policy edit
                # on another workspace must remain pending after withdrawal.
                if metadata.get_meta(conn, 'config_hash') == expected_config_hash:
                    metadata.set_meta(conn, 'config_hash', config.registry_signature or '')
                metadata.IndexWatermark.now().stamp(conn)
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
                discard_generation(target)
        if prepared.published:
            generations.prune_generations(base)


def plan_removal(entry) -> RemovalPlan:
    """Resolve the exact configuration and indexed file impact without changing either."""
    from dataclasses import replace

    import tomlkit

    from daecore.config import (
        authority_config_path,
        config_from_authority,
        parse_authority_document,
        validate_authority_document,
    )
    from daecore.workspace.availability import RemovalDeferred
    from daecore.workspace.registry import load_registry

    registry = load_registry()
    current = registry.get(entry.workspace_id)
    if current is None:
        raise RemovalDeferred('workspace is no longer registered')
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

    return RemovalPlan(entry, registry, remaining, config, path, preimage, postimage,
                       expected_config_hash, removal_inventory(config, entry.workspace_id))


def finish_removal(entry, *, confirm_absence=None, approve=None, plan: RemovalPlan | None = None) -> dict:
    """Apply one approved impact; configuration and file membership are rechecked."""
    from dataclasses import replace

    from daecore.workspace.availability import RemovalDeferred, request_removal
    from daecore.workspace.config_transaction import (
        recover_config_transaction,
        run_removal_transaction,
    )
    from daecore.workspace.registry import load_registry

    prior = recover_config_transaction()
    if prior.status == 'corrupt':
        raise RemovalDeferred(prior.detail)
    registry = load_registry()
    if registry.get(entry.workspace_id) is None:
        return {'workspace_id': entry.workspace_id, 'removed_chunks': 0, 'already_removed': True}
    plan = plan or plan_removal(entry)
    if entry != plan.entry or registry != plan.registry or plan.config_path.read_bytes() != plan.preimage:
        raise RemovalDeferred('configuration changed after removal approval; review a new plan')
    remaining, path, preimage, postimage = plan.remaining, plan.config_path, plan.preimage, plan.postimage
    config, expected_config_hash = plan.config, plan.expected_config_hash

    def compose(updated):
        if updated != remaining or path.read_bytes() != preimage:
            raise RemovalDeferred('configuration changed while corpus withdrawal was prepared')
        return postimage

    if approve is not None and not approve(plan.inventory.chunk_count):
        return {'workspace_id': entry.workspace_id, 'cancelled': True}
    with prepare_workspace_withdrawal(
        config, entry.workspace_id, expected_config_hash=expected_config_hash, expected_inventory=plan.inventory,
    ) as withdrawal:
        # Index preparation finishes before the durable fence. A failure here
        # leaves the registration unchanged and ordinary refreshes unblocked.
        if entry.availability != 'removing' or approve is not None:
            # A previous journal can need the canonical writer. Settle it outside this index lease.
            entry = request_removal(entry, recover=False)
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
    settled = recover_config_transaction()
    if settled.status == 'corrupt':
        raise RemovalDeferred(settled.detail)
    return {'workspace_id': entry.workspace_id, 'removed_chunks': withdrawal.removed_chunks,
            'already_removed': False}
