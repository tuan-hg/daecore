"""Hourly workspace-name observations on the existing scheduler worker."""
from __future__ import annotations

import time
from contextlib import closing
from pathlib import Path

from daecore import exception_text
from daecore.retrieval.name_history import current_observation_epoch

NAME_SCAN_INTERVAL = 3600.0
NAME_SCAN_STARTUP_DELAY = 120.0


def name_observation_task(config, *, stop_event=None):
    """A boot-bound callback; constructing it never walks a workspace."""
    boot_id = current_observation_epoch() or ''

    def run():
        from daecore.memory.store import MemoryStore, StoreNotProvisionedError
        from daecore.retrieval.name_history import reconcile_name_history
        from daecore.workspace.registry import load_registry

        try:
            store = MemoryStore(config, create=False)
        except StoreNotProvisionedError:
            store = None
        # A round that fails or cannot run writes nothing: every row keeps the scan
        # that last judged it, which readers already treat as unresolved.
        try:
            cancelled = _cancellation_probe(stop_event)
            capture = store.capture_name_targets(cancelled=cancelled) if store is not None else None
            registry = load_registry()
            results = observe_names(config, boot_id=boot_id, registry=registry, cancelled=cancelled)
            if results is None:
                return 300.0
            unjudged = []
            published = store is None or reconcile_name_history(
                store, config, results, registry=registry, boot_id=boot_id, cancelled=cancelled, capture=capture,
                unjudged=unjudged,
            ) is not None
            # Say why a workspace went unjudged even when the round must run again.
            _record_unjudged(unjudged)
            if not published:
                return 300.0  # The registry, policy or index changed, or a newer publication won.
            # A workspace left out stays unresolved until the ordinary hourly
            # pass; one offline workspace cannot accelerate healthy scans.
            return None
        finally:
            if store is not None:
                store.close()

    return run


def _record_unjudged(unjudged) -> None:
    """Say which workspaces this hour's check could not judge, and why.

    The check itself completes either way, so without this record a workspace
    whose references went unchecked looks the same as one that was checked.
    """
    from daecore.observability.event_log import append_daemon_event

    for workspace_id, reason, detail in unjudged:
        try:
            append_daemon_event('code_references.workspace_unjudged', 'warn', workspace_id=workspace_id,
                                reason=reason, **({'detail': detail} if detail else {}))
        except Exception:  # noqa: BLE001 - a record that cannot be written must not fail the check
            return


def _cancellation_probe(stop_event):
    from daecore.daemon.quiescence import get_quiescence_controller
    from daecore.storage.index import generations

    next_check, blocked = 0.0, False

    def cancelled():
        nonlocal next_check, blocked
        if stop_event is not None and stop_event.is_set():
            return True
        now = time.monotonic()
        if now >= next_check:
            snapshot = get_quiescence_controller().snapshot()
            blocked = snapshot.requested or snapshot.durable_blocked
            try:
                blocked = blocked or generations.manual_build_priority_requested_by_other()
            except generations.BuildPriorityFenceError:
                blocked = True
            next_check = now + 0.25
        return blocked

    return cancelled


def observe_names(config, *, boot_id: str, stop_event=None, registry=None, cancelled=None, clock=time.time):
    """Observe registered coverage under its last published discovery policy."""
    from daecore.config import load_authority, resolve_workspace_policy
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect
    from daecore.retrieval.name_scan import scan_workspace, unavailable_workspace
    from daecore.retrieval.workspace_resolution import resolve_workspace_config
    from daecore.storage.index import generations
    from daecore.storage.index.connections import open_db
    from daecore.storage.index.name_inventory import (
        name_inventory_faults,
        remove_workspace_inventory,
    )
    from daecore.storage.index.pointer import resolve_index_path
    from daecore.storage.index.schema import schema_version_fault
    from daecore.workspace.registry import load_registry

    require_operation_authority(Authority.INDEX_GENERATION, Effect.REPLACE)
    if not generations.index_exists(config.index_path):
        return None
    base = Path(config.index_path)
    opened_path = resolve_index_path(base)
    registry = load_registry() if registry is None else registry
    authority = load_authority('ordinary')
    entries = () if registry is None else registry.workspaces
    cancelled = cancelled or _cancellation_probe(stop_event)

    results = []
    with closing(open_db(opened_path)) as conn:
        if schema_version_fault(conn) or name_inventory_faults(conn):
            return None
        registered = {entry.workspace_id for entry in entries}
        for (workspace_id,) in conn.execute('SELECT workspace_id FROM name_scans').fetchall():
            if workspace_id not in registered:
                with conn:
                    remove_workspace_inventory(conn, workspace_id)
                results.append(unavailable_workspace(conn, workspace_id=workspace_id, policy_hash='',
                                                     root_identity='', boot_id=boot_id, error='workspace removed', clock=clock))
        for entry in entries:
            # Before the workspace's own errors are caught: a cancelled round ends here, and leaves every
            # current scan as it was rather than recording the rest as unavailable.
            if cancelled():
                raise InterruptedError('name observation cancelled')
            policy = None
            try:
                if entry.disabled or entry.availability != 'available':
                    raise OSError('workspace unavailable')
                policy = resolve_workspace_policy(authority, entry.workspace_id)
                applied = resolve_workspace_config(entry, embedder_model=config.embedder_model,
                                                   manifest_index_path=base, manifest_only=True, authority_doc=authority)
                if applied is None:
                    raise ValueError('published workspace policy unavailable')
            except (OSError, ValueError) as exc:
                results.append(unavailable_workspace(conn, workspace_id=entry.workspace_id,
                                                     policy_hash='' if policy is None else policy.policy_hash,
                                                     root_identity=entry.root_identity, boot_id=boot_id,
                                                     error=exception_text.type_name(exc), clock=clock))
                continue

            def current(entry=entry, policy=policy):
                latest = load_registry()
                return (latest is not None and latest.get(entry.workspace_id) == entry
                        and resolve_index_path(base) == opened_path
                        and resolve_workspace_policy(load_authority('ordinary'), entry.workspace_id).policy_hash == policy.policy_hash)

            results.append(scan_workspace(
                conn, root=Path(entry.root_path), workspace_id=entry.workspace_id,
                policy_hash=policy.policy_hash, boot_id=boot_id,
                declared_sources=tuple(source for source in applied.sources if source.origin == 'declared'),
                ignore_patterns=applied.ignore_patterns,
                discovery_enabled=not policy.sources or policy.cascade,
                expected_root_identity=entry.root_identity, cancelled=cancelled, verify_current=current, clock=clock,
            ))
    return tuple(results)


__all__ = ['NAME_SCAN_INTERVAL', 'name_observation_task', 'observe_names']
