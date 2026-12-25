"""Withdraw one workspace, listed or left over, without opening models or other source roots."""
from __future__ import annotations

import hashlib
import time
from collections import Counter
from collections.abc import Callable, Collection, Mapping
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from daecore.storage.index import connections, file_ledger, metadata, pointer
from daecore.storage.index.document_writers import replace_workspace_documents
from daecore.storage.index.generations import candidates, lease, publication, retention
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

    if not pointer.index_exists(config.index_path):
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
            publication.commit_generation(self.base, self.target)
        self.published = True


@contextmanager
def prepare_workspace_withdrawal(config, workspace_id: str, *, expected_config_hash: str,
                                 expected_inventory: RemovalInventory | None = None):
    """Keep a copied generation unserved until membership preimages are rechecked."""
    from daecore.memory.projection_outbox import enqueue_query_result_withdrawals
    from daecore.retrieval.build.global_build import discard_generation

    base = Path(config.index_path)
    with lease.generation_lease(base):
        if not pointer.index_exists(base):
            if expected_inventory is not None and expected_inventory != removal_inventory(config, workspace_id):
                raise ValueError('indexed files changed after removal approval; review a new plan')
            yield PreparedWithdrawal(base, None)
            return
        serving = pointer.resolve_index_path(base)
        candidates.refuse_next_generation_candidate(base)
        target = candidates.begin_generation(base)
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
                replace_workspace_documents(conn, workspace_id, ())
                remove_workspace_inventory(conn, workspace_id)
                file_ledger.clear_workspace(conn, workspace_id)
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
            referenced = publication.generation_may_be_referenced(exc)
            raise
        finally:
            if not prepared.published and not referenced:
                discard_generation(target)
        if prepared.published:
            retention.prune_generations(base)


def plan_removal(entry) -> RemovalPlan:
    """Resolve the exact configuration and indexed file impact without changing either."""
    from dataclasses import replace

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
    postimage = _without_sections(preimage, {entry.workspace_id})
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


@dataclass(frozen=True)
class Leftover:
    """A workspace that the index or the settings still hold after someone deleted its entry from the workspace list
    by hand. Its name is None when the memory store's projects do not keep it."""

    workspace_id: str
    display_name: str | None
    availability: ClassVar[str] = 'unlisted'


@dataclass(frozen=True)
class LeftoverPlan:
    """What removing one leftover changes, as the person reviews it."""

    entry: Leftover
    label: str
    registry: Any
    config: Any
    config_path: Path
    preimage: bytes
    postimage: bytes
    inventory: RemovalInventory
    descriptor: Any

    @property
    def in_settings(self) -> bool:
        return self.postimage != self.preimage


def _indexed_leftovers(config, registry) -> set[str]:
    """The workspaces the served index holds and the list does not name."""
    from daecore.retrieval.build.served_evidence import served_workspaces

    if not pointer.index_exists(config.index_path):
        return set()
    with closing(connections.open_db_readonly(config.index_path, allow_wal=True, metadata_only=True)) as serving:
        return served_workspaces(serving) - {entry.workspace_id for entry in registry.workspaces}


def leftover_labels(registry, workspace_ids: Collection[str], *, config=None) -> dict[str, str]:
    """What `daecore remove` takes for each leftover: its name if that is known and no other workspace has it."""
    if not workspace_ids:
        return {}
    projects = _projects(registry, config)
    return _labels(registry, {key: getattr(projects.get(key), 'display_name', None) for key in workspace_ids})


def leftover_removals(config, connection, *, named: bool) -> tuple[str, ...]:
    """The command that clears each workspace this index holds and the list does not name. Only ``named`` reads the
    memory store, for the names; without it each command gives the ID."""
    from daecore.retrieval.build.served_evidence import workspace_ids
    from daecore.workspace.registry import load_registry
    from daecore.workspace.scope import command_argument

    try:
        registry = load_registry()
    except (OSError, ValueError):
        return ()  # A list that cannot be read proves nothing left over.
    unlisted = workspace_ids(connection) - {entry.workspace_id for entry in registry.workspaces}
    labels = leftover_labels(registry, unlisted, config=config) if named else dict(zip(unlisted, unlisted, strict=True))
    return tuple(f'daecore remove {command_argument(label)}' for label in sorted(labels.values()))


def find_leftover(registry, selector: str) -> LeftoverPlan | None:
    """Plan the removal of the leftover this selector names, or None when it names none.

    Ask only after the list itself has no such workspace: a plain name always means the listed one.
    """
    from daecore.workspace.scope import AmbiguousWorkspaceError

    try:
        settings = _Settings.read(registry)
    except FileNotFoundError:
        return None  # Nothing was set up here, so nothing is left over.
    projects = _projects(registry, settings.config)
    names = {}
    for key in settings.unlisted | _indexed_leftovers(settings.config, registry):
        names[key] = getattr(projects.get(key), 'display_name', None)
    text = selector.strip()
    matches = [Leftover(key, name) for key, name in sorted(names.items()) if text in _selectors(key, name)]
    if len(matches) > 1:
        raise AmbiguousWorkspaceError(text, tuple(matches))
    if not matches:
        return None
    entry, = matches
    key = entry.workspace_id
    return LeftoverPlan(entry, _labels(registry, names)[key], registry, settings.config, settings.path,
                        settings.payload, settings.without(key), removal_inventory(settings.config, key),
                        projects.get(key))


def finish_leftover_removal(plan: LeftoverPlan, *, approve: Callable[[int], bool]) -> dict:
    """Withdraw the leftover's passages, then its section of the settings file. A removal that stops between the two
    leaves a smaller leftover, which the next one finishes."""
    from daecore.workspace.config_transaction import finish_unlisted_removal

    key = plan.entry.workspace_id
    if not approve(plan.inventory.chunk_count):
        return {'workspace_id': key, 'cancelled': True}
    candidates.refuse_next_generation_candidate(plan.config.index_path)
    if removal_inventory(plan.config, key) != plan.inventory:
        raise ValueError('indexed files changed after removal approval; review a new plan')
    _release_links(plan)
    with prepare_workspace_withdrawal(plan.config, key, expected_config_hash=plan.config.registry_signature,
                                      expected_inventory=plan.inventory) as withdrawal:
        finish_unlisted_removal(key, expected_registry=plan.registry, preimage=plan.preimage,
                                postimage=plan.postimage, before_publish=withdrawal.commit)
    return {'workspace_id': key, 'removed_chunks': withdrawal.removed_chunks, 'already_removed': False}


def _release_links(plan: LeftoverPlan) -> None:
    """Free the projects linked to it, as an ordinary removal does, so that another folder can take them.

    First, because the memory store's lock may not be taken under the index lease that the withdrawal holds. If the
    withdrawal is refused after all, nothing in use is lost: a link to an unlisted workspace already counts for nothing.
    """
    from daecore.workspace.availability import RemovalDeferred
    from daecore.workspace.config_transaction import configuration_writer_locks
    from daecore.workspace.project_membership import apply_project
    from daecore.workspace.registry import load_registry

    with configuration_writer_locks():
        if load_registry() != plan.registry or plan.config_path.read_bytes() != plan.preimage:
            raise RemovalDeferred('configuration changed after removal approval; review a new plan')
        if plan.descriptor is not None and plan.descriptor.minted_here:
            apply_project(plan.registry, plan.descriptor, removed=True, config=plan.config)


@dataclass(frozen=True)
class _Settings:
    """The settings file, and the configuration it gives once the sections of unlisted workspaces are ignored: with
    one of them the file does not load."""

    path: Path
    payload: bytes
    unlisted: frozenset[str]
    config: Any

    @classmethod
    def read(cls, registry) -> _Settings:
        from daecore.config import (
            authority_config_path,
            config_from_authority,
            parse_authority_document,
            validate_authority_document,
        )

        path = authority_config_path()
        payload = path.read_bytes()
        unlisted = frozenset(parse_authority_document(payload, source=path).stanzas) - {
            entry.workspace_id for entry in registry.workspaces}
        listed = parse_authority_document(_without_sections(payload, unlisted), source=path)
        validate_authority_document(listed, registry)
        return cls(path, payload, unlisted, config_from_authority(listed, registry=registry))

    def without(self, workspace_id: str) -> bytes:
        return _without_sections(self.payload, self.unlisted & {workspace_id})


def _without_sections(payload: bytes, workspace_ids: Collection[str]) -> bytes:
    import tomlkit

    if not workspace_ids:
        return payload
    document = tomlkit.parse(payload.decode('utf-8'))
    for key in workspace_ids:
        del document['workspace'][key]
    return tomlkit.dumps(document).encode('utf-8')


def _projects(registry, config) -> Mapping[str, Any]:
    """The projects saved memories belong to, which keep a name after the list has lost it. An ID needs none, so a
    memory store that cannot be read only costs the names."""
    from daecore.workspace import project_membership

    try:
        return project_membership.read_projects(registry, config=config).descriptors
    except Exception:  # noqa: BLE001 - the workspace ID still selects it
        return {}


def _selectors(workspace_id: str, name: str | None) -> tuple[str, ...]:
    from daecore.workspace.identity import qualified_name

    return (workspace_id,) if name is None else (workspace_id, name, qualified_name(name, workspace_id))


def _labels(registry, names: Mapping[str, str | None]) -> dict[str, str]:
    from daecore.workspace.identity import qualified_name
    from daecore.workspace.project_links import UNKNOWN_PROJECT

    uses = Counter([*(entry.display_name for entry in registry.workspaces), *names.values()])
    return {key: key if name in (None, UNKNOWN_PROJECT) else name if uses[name] == 1 else qualified_name(name, key)
            for key, name in names.items()}
