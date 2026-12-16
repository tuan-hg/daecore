"""Hourly workspace-name observations on the existing scheduler worker."""
from __future__ import annotations

import time
from contextlib import closing, suppress
from pathlib import Path

from daecore import exception_text
from daecore.retrieval.name_history import current_observation_epoch

NAME_SCAN_STARTUP_DELAY = 120.0


def name_observation_task(config, *, stop_event=None):
    """A boot-bound callback; constructing it never walks a workspace."""
    boot_id = current_observation_epoch() or ''

    def run():
        from daecore.memory.name_state import CheckRecord, UnfinishedReason
        from daecore.memory.store import MemoryStore, StoreNotProvisionedError
        from daecore.retrieval.name_history import reconcile_name_history
        from daecore.workspace.registry import load_registry

        store = None
        # A round that fails or cannot run publishes nothing: readers keep the previous result.
        try:
            try:
                store = MemoryStore(config, create=False)
            except StoreNotProvisionedError:
                pass  # No memory exists to name anything: each workspace is checked with no names.
            cancelled = _cancellation_probe(stop_event)
            capture = store.capture_name_targets(cancelled=cancelled) if store is not None else None
            registry = load_registry()
            from daecore.daemon.sync_policy import read_sync_policy
            from daecore.server.lifecycle import get_context

            turns = get_context().file_turns if read_sync_policy().automatic else None
            results = observe_names(config, boot_id=boot_id, registry=registry, cancelled=cancelled, file_turns=turns)
            if results is None:
                _record(CheckRecord.unfinished(UnfinishedReason.INDEX_UNAVAILABLE))
                return 300.0
            unchecked = []
            report = reconcile_name_history(
                store, config, results, registry=registry, boot_id=boot_id, cancelled=cancelled, capture=capture,
                unchecked=unchecked,
            )
            if report.missing or report.unexpected:
                # What it staged did not match the names it set out to check: a defect, so it published nothing,
                # and an immediate rerun would repeat it. The next hourly check tries again.
                _record(CheckRecord.unfinished(UnfinishedReason.UNACCOUNTED, missing=report.missing,
                                               unexpected=report.unexpected))
                return None
            if not report.published:
                # The registry, a policy or the index changed, a newer publication won, or the store was busy.
                # The record still names each workspace it could not check, and why.
                _record(CheckRecord.unfinished(UnfinishedReason.MUST_RUN_AGAIN, unchecked=unchecked))
                return 300.0
            # A workspace left out carries its earlier result until the ordinary hourly
            # pass; one offline workspace cannot accelerate healthy scans.
            _record(CheckRecord.checked(report.counts, unchecked, report.stuck))
            return None
        except InterruptedError:
            # An update, a stop or a manual build began: expected, not a failure, so try again soon.
            _record(CheckRecord.unfinished(UnfinishedReason.CANCELLED))
            return 300.0
        except Exception as exc:
            _record(CheckRecord.unfinished(UnfinishedReason.FAILED, detail=exception_text.type_name(exc)))
            raise
        finally:
            if store is not None:
                store.close()

    return run


def _record(record) -> None:
    """Record how a round ended, once per round, as ``CheckRecord`` describes it. Doctor reads these;
    without them a round that checked nothing looks the same as one that checked everything. Writing is
    best effort: a record that cannot be written must not fail the check."""
    from daecore.observability.event_log import append_daemon_event

    try:
        append_daemon_event(record.kind, record.level, **record.fields())
    except Exception:  # noqa: BLE001 - a record that cannot be written must not fail the check
        pass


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


def observe_names(config, *, boot_id: str, stop_event=None, registry=None, cancelled=None, clock=time.time, file_turns=None):
    """Observe registered coverage under its last published discovery policy."""
    from functools import cache

    from daecore.config import load_authority, resolve_workspace_policy
    from daecore.document_extraction.level import check_daemon_sweep
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect
    from daecore.retrieval.name_scan import (
        NameScanWalk,
        scan_with_survey,
        scan_workspace,
        unavailable_workspace,
    )
    from daecore.sqlite_space import clear_wal
    from daecore.storage.database import DB_ERRORS
    from daecore.storage.index import file_ledger, generations
    from daecore.storage.index.connections import open_db
    from daecore.storage.index.name_inventory import (
        name_inventory_faults,
        remove_workspace_inventory,
    )
    from daecore.storage.index.pointer import resolve_index_path
    from daecore.storage.index.schema import schema_version_fault
    from daecore.workspace.registry import load_registry

    require_operation_authority(Authority.INDEX_GENERATION, Effect.REPLACE)
    registry = load_registry() if registry is None else registry
    entries = () if registry is None else registry.workspaces
    if not generations.index_exists(config.index_path):
        # A scan needs the index; with no enabled project, such as on a fresh installation, there is
        # nothing to check either.
        return None if any(not entry.disabled for entry in entries) else ()
    base = Path(config.index_path)
    opened_path = resolve_index_path(base)
    authority = load_authority('ordinary')
    cancelled = cancelled or _cancellation_probe(stop_event)

    results = []
    after_survey = cache(check_daemon_sweep)
    with closing(open_db(opened_path)) as conn:
        if schema_version_fault(conn) or name_inventory_faults(conn):
            return None
        if cancelled():
            raise InterruptedError('name observation cancelled')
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
                applied = file_ledger.read_workspace(conn, entry.workspace_id)
                if applied is None or applied.policy_sha256 != policy.policy_hash or applied.policy_owed is not None:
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

            options = dict(
                root=Path(entry.root_path), workspace_id=entry.workspace_id,
                policy_hash=policy.policy_hash, boot_id=boot_id,
                declared_sources=tuple(source for source in policy.sources if source.origin == 'declared'),
                ignore_patterns=policy.ignore_patterns,
                discovery_enabled=policy.discovery.enabled,
                expected_root_identity=entry.root_identity, cancelled=cancelled, verify_current=current, clock=clock,
            )
            if file_turns is None:
                results.append(scan_workspace(conn, **options))
            else:
                from dataclasses import replace

                def shared(walk, options=options, current=current):
                    if not current():
                        raise InterruptedError('workspace changed before its name scan')
                    names, surveyed = scan_with_survey(NameScanWalk(conn, **options), walk)
                    results.append(names)
                    return surveyed

                result = file_turns.check_workspace(
                    replace(config, repo_root=Path(entry.root_path), workspace_id=entry.workspace_id),
                    trigger='names', survey_with=shared)
                if result.end not in {'complete', 'held', 'incomplete'}:
                    raise InterruptedError('the serving generation is unavailable for the name scan')
                after_survey()
        # The walk's own snapshot kept the log growing, to 194 MB for 264,000 paths. The scan is already stored.
        with suppress(*DB_ERRORS):
            clear_wal(conn)
    return tuple(results)


__all__ = ['name_observation_task', 'observe_names']
