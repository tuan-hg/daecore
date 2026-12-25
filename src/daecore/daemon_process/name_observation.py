"""The hourly code reference check, run on the existing scheduler worker."""
from __future__ import annotations

import time
from contextlib import closing, nullcontext

from daecore import exception_text
from daecore.retrieval.name_history import current_observation_epoch

NAME_SCAN_STARTUP_DELAY = 120.0
_RETRY_SECONDS = 300.0


def name_observation_task(config, *, stop_event=None):
    """A boot-bound callback; constructing it never walks a workspace."""
    boot_id = current_observation_epoch() or ''

    def run():
        from daecore.memory.code_references.check_record import CheckRecord, UnfinishedReason

        try:
            return _check(config, boot_id, _cancellation_probe(stop_event))
        except InterruptedError:
            # An update, a stop or a manual build began: expected, not a failure, so try again soon.
            _record(CheckRecord.unfinished(UnfinishedReason.CANCELLED))
            return _RETRY_SECONDS
        except Exception as exc:
            _record(CheckRecord.unfinished(UnfinishedReason.FAILED, detail=exception_text.type_name(exc)))
            raise

    return run


def _check(config, boot_id: str, cancelled) -> float | None:
    """Run one check and record how it ended. Returns the seconds until a sooner retry, or None to wait an hour.

    A check that fails or cannot run publishes nothing: readers keep the previous result.
    """
    from daecore.daemon.sync_policy import read_sync_policy
    from daecore.daemon_process import project_scans
    from daecore.memory.code_references.check_record import CheckRecord, UnfinishedReason
    from daecore.retrieval.name_history import reconcile_name_history
    from daecore.server.lifecycle import get_context
    from daecore.workspace.registry import load_registry

    with _opened_store(config) as store:
        capture = store.capture_name_targets(cancelled=cancelled) if store is not None else None
        registry = load_registry()
        turns = get_context().file_turns if read_sync_policy().automatic else None
        results = project_scans.observe_names(config, boot_id=boot_id, registry=registry, cancelled=cancelled,
                                              file_turns=turns)
        if results is None:
            _record(CheckRecord.unfinished(UnfinishedReason.INDEX_UNAVAILABLE))
            return _RETRY_SECONDS
        unchecked = []
        report = reconcile_name_history(
            store, config, results, registry=registry, boot_id=boot_id, cancelled=cancelled, capture=capture,
            unchecked=unchecked,
        )
        return _record_report(report, unchecked)


def _opened_store(config):
    """The memory store, closed after the check; None without one, when no memory exists to name anything and
    each workspace is still listed."""
    from daecore.memory.store import MemoryStore, StoreNotProvisionedError

    try:
        return closing(MemoryStore(config, create=False))
    except StoreNotProvisionedError:
        return nullcontext()


def _record_report(report, unchecked) -> float | None:
    from daecore.memory.code_references.check_record import CheckRecord, UnfinishedReason

    if report.missing or report.unexpected:
        # What it staged did not match the names it set out to check: a defect, so it published nothing,
        # and an immediate rerun would repeat it. The next hourly check tries again.
        _record(CheckRecord.unfinished(UnfinishedReason.UNACCOUNTED, missing=report.missing, unexpected=report.unexpected))
        return None
    if not report.published:
        # The registry, a policy or the index changed, a newer publication won, or the store was busy.
        # The record still names each workspace it could not check, and why.
        _record(CheckRecord.unfinished(UnfinishedReason.MUST_RUN_AGAIN, unchecked=unchecked))
        return _RETRY_SECONDS
    # A workspace left out carries its earlier result until the ordinary hourly
    # pass; one offline workspace cannot accelerate healthy scans.
    _record(CheckRecord.checked(report.counts, unchecked, report.stuck))
    return None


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
    from daecore.storage.index.generations import build_priority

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
                blocked = blocked or build_priority.manual_build_priority_requested_by_other()
            except build_priority.BuildPriorityFenceError:
                blocked = True
            next_check = now + 0.25
        return blocked

    return cancelled


__all__ = ['name_observation_task']
