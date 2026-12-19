"""Consented native-memory catch-up, file mutations and scheduled discovery."""
from __future__ import annotations

import itertools
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from daecore import exception_text, file_probe
from daecore.config import Config
from daecore.relay_support.diagnostics import stderr_note
from daecore.server.watch import events as watch_events
from daecore.server.watch import routing as watch_routing
from daecore.server.watch.change_queue import QueueOutcome
from daecore.time_utils import utc_now

NATIVE_DISCOVERY_RETRY_SECONDS = 5 * 60
# How many sync failures health shows, and how much of each.
_FAILURES_SHOWN = 5
_FAILURE_CHARS = 300


class NativeSync:
    def __init__(self, serving, stopping, *, on_reconciled=None, on_pending_removal=None):
        self._serving = serving
        self._lifecycle_stopping = stopping
        # Called after a full sync of every consented source succeeds.
        self._on_reconciled = on_reconciled
        # Called with the sources an import left a record pending removal in:
        # that record leaves only on a second readable look.
        self._on_pending_removal = on_pending_removal
        # Items refused for their own content, by file, as the latest-started import of
        # each file found them: (that import's order, its refusals). Imports
        # overlap, so finishing later does not make a judgement newer.
        self._skipped: dict[Path, tuple[int, tuple[str, ...]]] = {}
        self._skipped_lock = threading.Lock()
        self._import_order = itertools.count()
        # The order of the latest-started full sync that recorded. It judged
        # every file, so an import that started before it has nothing newer.
        self._full_sync_order = -1
        # File results by path, other failures by message. Remember a successful
        # file read until the next full pass so an older failure cannot return.
        self._failures: dict[Path | str, tuple[int, str | None]] = {}
        self._failures_full_order = -1

    def skipped_items(self) -> list[str]:
        """The refusals of files' own content that stand now, each naming its file, in file order, cut to fit
        health as failures are."""
        with self._skipped_lock:
            refusals = [item for _path, (_order, items) in sorted(self._skipped.items()) for item in items]
        return [_shortened(text) for text in refusals]

    def sync_failures(self) -> tuple[list[str], int]:
        """What the latest full sync, and the one-file imports started after it, could not import: the first
        few, each naming its file or source and why, and how many there are."""
        with self._skipped_lock:
            failures = [text for _, text in self._failures.values() if text is not None]
        return [_shortened(text) for text in failures[:_FAILURES_SHOWN]], len(failures)

    def _record_failures(self, errors, order: int, *, full: bool, file_outcomes=None) -> None:
        """Replace only what this pass judged, in start order even when imports finish out of order."""
        files = file_outcomes or {}
        paths = {error: path for path, error in files.items() if error is not None}
        found = {paths.get(error, error): error for error in errors}
        if not full:
            found.update(files)
        with self._skipped_lock:
            if order <= self._failures_full_order:
                return
            if full:
                self._failures_full_order = order
                self._failures = {key: value for key, value in self._failures.items() if value[0] > order}
            for key, text in found.items():
                previous = self._failures.get(key)
                if previous is None or previous[0] < order:
                    self._failures[key] = (order, text)

    def _record_skips(self, skipped, judged: set[Path] | None, order: int) -> None:
        """Replace the refusals of the files an import judged; ``None`` means every file."""
        found: dict[Path, list[str]] = {}
        for item in skipped:
            found.setdefault(item.path, []).append(str(item))
        with self._skipped_lock:
            files = set(self._skipped) | set(found) | (judged or set())
        # Look at the disk outside the lock, so a slow source never stalls a status read.
        deleted, unknown = set(), set()
        for path in files:
            try:
                if not file_probe.path_exists(path):
                    deleted.add(path)
            except OSError:
                # Keep the prior refusal on an inconclusive probe. A second
                # access error here must not mask the import's own failure.
                unknown.add(path)
        with self._skipped_lock:
            if order < self._full_sync_order:
                return
            if judged is None:
                self._full_sync_order = order
            examined = (set(self._skipped) if judged is None else judged) - unknown
            for path in examined | set(found) | deleted:
                held = self._skipped.get(path)
                if held is None or held[0] < order:
                    # A deleted file has nothing left to refuse, and that
                    # judgement still outranks an import that started earlier.
                    self._skipped[path] = (order, () if path in deleted else tuple(found.get(path, ())))

    def apply_event(self, abs_path: Path, sources) -> QueueOutcome:
        """Synchronize the source containing ``abs_path``. A busy source defers the event without a failed attempt."""
        from daecore.memory.consent import SourceTransitionBusy

        config = self._serving.config()
        t0 = time.perf_counter()
        order = next(self._import_order)
        one_file = False
        try:
            from datetime import timedelta
            from uuid import uuid4

            from daecore.memory.native_import import (
                NativeReconciliation,
                native_file_event,
                refresh_native_memory_source,
            )
            from daecore.sync.reattach import import_native_sources
            # Read each route's files now: a list captured when the event was
            # routed goes stale, and a file deleted since would fail every retry.
            source_group = tuple(refresh_native_memory_source(source) for source in sources)
            gone = bool(source_group) and all(source.readable for source in source_group) and not (
                file_probe.path_exists(abs_path))
            positive_paths = (abs_path,) if gone else ()
            # A change to one file refreshes that file alone; a folder, or a change the read cannot place, its
            # folders' full pass.
            one_file = native_file_event(source_group, abs_path, gone=gone)
            reconciliation = NativeReconciliation(
                epoch_id=f'native-watcher:{uuid4().hex}',
                observed_at=utc_now(),
                minimum_epoch_separation=timedelta(
                    milliseconds=max(0, config.live_reindex.quiet_window_ms)
                ),
                positive_removed_paths=positive_paths,
            )
            report = import_native_sources(
                config,
                list(source_group),
                store=self._serving.memory_store(),
                reconciliation=reconciliation,
                complete_source_set=False,
                file=abs_path if one_file else None,
            )
        except SourceTransitionBusy:
            return QueueOutcome.DEFER
        except Exception as e:  # noqa: BLE001 - watcher must never crash
            stderr_note(
                f"daecore native-memory-sync: failed for {abs_path} ({e})"
            )
            # A file event can trigger a whole folder import. Only a failure
            # confined to that file can be cleared by a later read or deletion.
            origin = abs_path if one_file else next(
                (source.path for source in sources if abs_path.is_relative_to(source.path)), abs_path)
            error = f'{origin}: {exception_text.reason(e)}'
            self._record_failures((error,), order, full=False, file_outcomes={abs_path: error} if one_file else None)
            watch_events.append_reindex_event({
                'kind': 'error',
                'source_path': str(abs_path),
                'inserted': 0,
                'deleted': 0,
                'unchanged': 0,
                'chunk_count': 0,
                'error': str(e),
            })
            return QueueOutcome.RETRY

        duration_ms = int((time.perf_counter() - t0) * 1000)
        watch_events.append_reindex_event(watch_events._native_sync_event(report, str(abs_path), duration_ms))
        if report.pending_removal_sources and self._on_pending_removal is not None:
            self._on_pending_removal([item for item in source_group if item.path in report.pending_removal_sources])
        self._record_scan(source_group)
        # The judged files: the one refreshed, or every file the folders list
        # with an observed deletion, which the refreshed lists no longer hold.
        self._record_skips(report.skipped, {abs_path} if one_file else {
            *positive_paths,
            *(
                path
                for source in source_group
                for path in (*(item.path for item in source.files), *source.blocked_files)
            ),
        }, order)
        retired, not_disconnected = self._retire_sources(report.gone_sources)
        self._record_failures((*report.errors, *not_disconnected), order, full=False, file_outcomes=report.file_outcomes)
        if retired is None:
            return QueueOutcome.DEFER
        if not retired or report.retry_helps:
            return QueueOutcome.RETRY
        # Keep the refusal visible. A new event or the next full pass can recheck it.
        return QueueOutcome.DROP if report.errors else QueueOutcome.APPLIED


    def _retire_sources(self, gone) -> tuple[bool | None, tuple[str, ...]]:
        """Disconnect gone sources and finish any stopped disconnection: False means retry, with each
        disconnection that failed; one waiting for its turn has not failed."""
        from daecore.memory.consent import SourceTransitionBusy

        errors: list[str] = []
        deferred = False
        try:
            from daecore.daemon.quiescence import background_mutation_unit
            from daecore.sync.consent import iter_disconnection_errors, unfinished_disconnections

            if not gone and not unfinished_disconnections():
                return True, ()
            with background_mutation_unit(
                'native-memory-sync', trace_routine_lifecycle=False,
            ) as admitted:
                if not admitted:
                    return None, ()
                errors.extend(iter_disconnection_errors(gone))
        except SourceTransitionBusy:
            deferred = True
        except Exception as exc:  # noqa: BLE001 - the next pass tries again
            errors.append(str(exc))
        for error in errors:
            stderr_note(f'daecore: native source not disconnected ({error})')
        return (None if deferred else not errors), tuple(
            f'agent memory that is gone could not be disconnected: {error}' for error in errors)


    def _record_scan(self, sources) -> None:
        """Save what a pass found on re-reading whole consented sources.

        Status reads the saved discovery record, so without this a scan result
        changed by an update or a repaired file would wait for the daily pass.
        """
        try:
            from daecore.daemon.quiescence import background_mutation_unit
            from daecore.sync.discovery import persist_native_discovery

            with background_mutation_unit(
                'native-memory-sync', trace_routine_lifecycle=False,
            ) as admitted:
                if admitted:
                    persist_native_discovery(sources, complete_scan=False)
        except Exception as exc:  # noqa: BLE001 - the next pass saves it again
            stderr_note(f'daecore: native discovery record not updated ({exc})')


    @contextmanager
    def _mutation_scope(self, _source, _item):
        """Wait cooperatively for one file-sized native import mutation unit."""
        from daecore.daemon.quiescence import background_mutation_unit
        from daecore.enablement import sentinel_state

        while not self._lifecycle_stopping.is_set():
            with background_mutation_unit(
                "native-memory-sync",
                trace_routine_lifecycle=False,
            ) as admitted:
                if admitted:
                    yield
                    return
            if sentinel_state(scope='user') != 'enabled':
                raise RuntimeError('native memory synchronization stopped by lifecycle state')
            self._lifecycle_stopping.wait(0.5)
        raise RuntimeError('native memory synchronization stopped with the daemon')


    def sync_sources(self, config: Config, sources, *, startup: bool = True) -> bool:
        """Return whether the next pass can wait for its regular schedule, even if a user decision is pending."""
        order = next(self._import_order)
        if not sources:
            self._record_skips((), None, order)
            retired, not_disconnected = self._retire_sources(())
            self._record_failures(not_disconnected, order, full=retired is not None)
            return bool(retired)
        t0 = time.perf_counter()
        try:
            from daecore.sync.reattach import import_native_sources
            report = import_native_sources(
                config,
                sources,
                store=self._serving.memory_store(),
                mutation_scope=self._mutation_scope,
            )
        except Exception as e:  # noqa: BLE001 - a failed sync is reported and recorded, never fatal
            stderr_note(f"daecore: native memory startup sync skipped ({e})")
            self._record_failures((f'agent memory sync: {exception_text.reason(e)}',), order, full=True)
            watch_events.append_reindex_event({
                'kind': 'error',
                'source_path': 'native-memory',
                'inserted': 0,
                'deleted': 0,
                'unchanged': 0,
                'chunk_count': 0,
                'error': str(e),
            })
            return False
        duration_ms = int((time.perf_counter() - t0) * 1000)
        event = watch_events._native_sync_event(report, 'native-memory', duration_ms)
        if startup:
            event['startup'] = True
        watch_events.append_reindex_event(event)
        # A pass judged every file only when it could read every source.
        complete = all(source.readable and source.scan_complete for source in sources)
        self._record_skips(report.skipped, None if complete else {
            path
            for source in sources
            for path in (*(item.path for item in source.files), *source.blocked_files)
        }, order)
        if report.changed_records:
            stderr_note(
                "daecore: native memory synchronized "
                f"({report.records_imported} new, {report.records_updated} updated, "
                f"{report.records_withdrawn} withdrawn)"
            )
        if report.pending_removal_sources and self._on_pending_removal is not None:
            self._on_pending_removal([item for item in sources if item.path in report.pending_removal_sources])
        retired, not_disconnected = self._retire_sources(report.gone_sources)
        # Published once the pass is over, so what it could not do lands together.
        self._record_failures((*report.errors, *not_disconnected), order, full=retired is not None,
                              file_outcomes=report.file_outcomes)
        if not retired or report.retry_helps:
            return False
        if not report.errors and self._on_reconciled is not None:
            self._on_reconciled()
        return True


    def synchronize(self, config: Config, *, startup: bool = True) -> bool | None:
        """Synchronize native memory through file-sized admission checkpoints. Return whether the next pass can
        wait for its regular schedule, or None when other work holding Daecore kept this one from starting."""
        if not watch_routing._automatic_sync_enabled():
            return False
        from daecore.sync.full_scan import FullScan

        def admission():
            from daecore.daemon.quiescence import background_mutation_unit

            return background_mutation_unit('native-memory-sync')

        scan = FullScan(admission=admission)
        try:
            from daecore.memory.native_import import refresh_consented_native_memory_sources

            if startup:
                sources = refresh_consented_native_memory_sources()
            else:
                if not scan.run():
                    return None
                sources = scan.sources
        except Exception as exc:  # noqa: BLE001 - catch-up still runs from persisted consent
            stderr_note(f'daecore: native memory discovery skipped ({exc})')
            try:
                from daecore.memory.native_import import refresh_consented_native_memory_sources

                sources = refresh_consented_native_memory_sources()
            except Exception as fallback_exc:  # noqa: BLE001 - watcher remains best-effort
                stderr_note(
                    f'daecore: consented native memory scan skipped ({fallback_exc})'
                )
                self._record_failures(
                    (f'the connected agent memory could not be read: {exception_text.reason(fallback_exc)}',),
                    next(self._import_order), full=True)
                # With no source inventory there is nothing to judge; the pass failed.
                return False
        can_wait = self.sync_sources(config, sources, startup=startup)
        if startup:
            self._record_scan(sources)
        return can_wait and (startup or scan.recorded)


    def start(self, config: Config) -> None:
        self._serving.run_background(
            'daecore-native-memory-sync', lambda: self._periodic(config), supervisor=True,
        )


    def _periodic(self, config: Config) -> None:
        """Run daily discovery, retrying a failed pass after a growing delay before reading its watermark."""
        from daecore.sync.discovery import FULL_DISCOVERY_INTERVAL_SECONDS

        while True:
            if not watch_routing._automatic_sync_enabled():
                return
            try:
                from daecore.sync.discovery import seconds_until_native_discovery

                delay = seconds_until_native_discovery()
            except Exception as e:  # noqa: BLE001 - background loop is best-effort
                stderr_note(
                    f"daecore: native discovery schedule unreadable ({e})"
                )
                delay = 0.0
            if self._lifecycle_stopping.wait(max(0.0, delay)):
                return
            if not watch_routing._automatic_sync_enabled():
                return
            # Each failed pass doubles the wait for the next, up to the daily interval, so a failure that lasts
            # costs eight retries on its first day and one a day after. A pass that other work kept from starting
            # failed nothing: it waits as long again. A finished pass starts the next failure from five minutes.
            retry = NATIVE_DISCOVERY_RETRY_SECONDS
            while True:
                try:
                    completed = self.synchronize(
                        config, startup=False,
                    )
                except Exception as e:  # noqa: BLE001 - background loop is best-effort
                    stderr_note(
                        f"daecore: periodic native memory sync skipped ({e})"
                    )
                    completed = False
                if not watch_routing._automatic_sync_enabled():
                    return
                if completed:
                    break
                if self._lifecycle_stopping.wait(retry):
                    return
                if completed is False:
                    retry = min(retry * 2, FULL_DISCOVERY_INTERVAL_SECONDS)


def _shortened(text: str) -> str:
    """A failure or refusal cut to fit health, from the middle, so it keeps the file it names and the reason it
    ends with."""
    if len(text) <= _FAILURE_CHARS:
        return text
    half = (_FAILURE_CHARS - 1) // 2
    return text[:half] + '…' + text[-half:]
