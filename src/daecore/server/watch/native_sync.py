"""Consented native-memory catch-up, file mutations and scheduled discovery."""
from __future__ import annotations

import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from daecore import exception_text, file_probe
from daecore.config import Config
from daecore.relay_support.diagnostics import stderr_note
from daecore.server.watch import event_log, update_policy
from daecore.server.watch.change_queue import QueueOutcome
from daecore.server.watch.native_findings import NativeFindings, shortened
from daecore.time_utils import utc_now

if TYPE_CHECKING:
    from daecore.memory.native_import import ImportProblem

NATIVE_DISCOVERY_RETRY_SECONDS = 5 * 60


@dataclass(frozen=True)
class _Change:
    """One changed path with its sources' files as they are now."""
    path: Path
    sources: tuple
    gone: bool  # Every source could be read and the path is not there.
    alone: bool  # Only this file is refreshed. A folder, or a change the read cannot place, takes its folders' full pass.

    @classmethod
    def read(cls, path: Path, sources) -> _Change:
        """Read each route's files now: a list captured when the event was routed goes stale, and a file deleted since
        would fail every retry."""
        from daecore.memory.native_import import native_file_event, refresh_native_memory_source

        present = tuple(refresh_native_memory_source(source) for source in sources)
        gone = bool(present) and all(source.readable for source in present) and not file_probe.path_exists(path)
        return cls(path, present, gone, native_file_event(present, path, gone=gone))

    @property
    def judged(self) -> set[Path]:
        """The one file refreshed, or every file the folders list with an observed deletion, which the refreshed
        lists no longer hold."""
        if self.alone:
            return {self.path}
        return _listed_files(self.sources) | ({self.path} if self.gone else set())


class NativeSync:
    """Import consented agent memory: every source at startup and once a day, and one source when a file in it changes.

    ``on_reconciled`` is called after a full sync of every consented source succeeds. ``on_pending_removal`` is
    called with the sources an import left a record pending removal in: that record leaves only on a second
    readable look.
    """

    def __init__(self, serving, stopping, *, on_reconciled: Callable[[], object] = lambda: None,
                 on_pending_removal: Callable[[list], object] = lambda sources: None):
        self._serving = serving
        self._stopping = stopping
        self._on_reconciled = on_reconciled
        self._on_pending_removal = on_pending_removal
        self._findings = NativeFindings()

    def skipped_items(self) -> list[str]:
        """The refusals of files' own content that stand now, each naming its file."""
        return self._findings.refusals()

    def sync_failures(self) -> tuple[list[str], int]:
        """What the latest imports could not do: the first few, each with its file or source and why, and how many.
        While the connections cannot be used no import runs, so that is the one thing to report."""
        unusable = self._unusable_connections()
        return ([unusable], 1) if unusable is not None else self._findings.failures()

    @staticmethod
    def _unusable_connections() -> str | None:
        from daecore.memory.consent import NativeConsentError, consent_state

        try:
            consent_state()
        except NativeConsentError as exc:
            return shortened(str(exc))
        return None

    def apply_event(self, abs_path: Path, sources) -> QueueOutcome:
        """Synchronize the source containing ``abs_path``. A busy source defers the event without a failed attempt."""
        from daecore.memory.consent import SourceTransitionBusy

        config = self._serving.config()
        started = time.perf_counter()
        turn = self._findings.turn()
        change = None
        try:
            change = _Change.read(abs_path, sources)
            report = self._import_change(config, change)
        except SourceTransitionBusy:
            return QueueOutcome.DEFER
        except Exception as e:  # noqa: BLE001 - watcher must never crash
            self._event_failed(abs_path, sources, e, turn, alone=change is not None and change.alone)
            return QueueOutcome.RETRY
        _log_import(report, str(abs_path), started)
        self._record_scan(change.sources)
        retired = self._take_in(report, change.sources, change.judged, turn, full=False)
        if retired is None:
            return QueueOutcome.DEFER
        if not retired or report.retry_helps:
            return QueueOutcome.RETRY
        # Keep the refusal visible. A new event or the next full pass can recheck it.
        return QueueOutcome.DROP if report.failures else QueueOutcome.APPLIED

    def _import_change(self, config: Config, change: _Change):
        from datetime import timedelta
        from uuid import uuid4

        from daecore.memory.native_import import NativeReconciliation
        from daecore.sync.reattach import import_native_sources

        reconciliation = NativeReconciliation(
            epoch_id=f'native-watcher:{uuid4().hex}',
            observed_at=utc_now(),
            minimum_epoch_separation=timedelta(
                milliseconds=max(0, config.live_reindex.quiet_window_ms)
            ),
            positive_removed_paths=(change.path,) if change.gone else (),
        )
        return import_native_sources(
            config,
            list(change.sources),
            store=self._serving.memory_store(),
            reconciliation=reconciliation,
            complete_source_set=False,
            file=change.path if change.alone else None,
        )

    def _event_failed(self, abs_path: Path, sources, failure: Exception, turn: int, *, alone: bool) -> None:
        """Record why a change was not imported. A file event can trigger a whole folder import, and only a failure
        confined to that file can be cleared by a later read or deletion."""
        stderr_note(f"daecore native-memory-sync: failed for {abs_path} ({failure})")
        origin = abs_path if alone else next(
            (source.path for source in sources if abs_path.is_relative_to(source.path)), abs_path)
        reason = exception_text.reason(failure)
        problem = _problem(reason, abs_path) if alone else _problem(f'{origin}: {reason}')
        self._findings.record_failures((problem,), turn, full=False)
        event_log.update_failed(str(abs_path), str(failure))

    def _take_in(self, report, sources, judged: set[Path] | None, turn: int, *, full: bool,
                 scan_problems: tuple[ImportProblem, ...] = ()) -> bool | None:
        """Record what an import found and disconnect the sources that are gone. The answer is whether every
        disconnection is finished: False asks for a retry, None waits for its turn."""
        self._findings.record_refusals(report.skipped, judged, turn)
        if report.pending_removal_sources:
            self._on_pending_removal([item for item in sources if item.path in report.pending_removal_sources])
        retired, not_disconnected = self._retire_sources(report.gone_sources)
        # Published once the pass is over, so what it could not do lands together.
        self._findings.record_failures((*scan_problems, *report.failures, *not_disconnected), turn,
                                       full=full and retired is not None, cleared=report.cleared)
        return retired

    def _retire_sources(self, gone) -> tuple[bool | None, tuple[ImportProblem, ...]]:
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
            _problem(f'agent memory that is gone could not be disconnected: {error}') for error in errors)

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

        while not self._stopping.is_set():
            with background_mutation_unit(
                "native-memory-sync",
                trace_routine_lifecycle=False,
            ) as admitted:
                if admitted:
                    yield
                    return
            if sentinel_state(scope='user') != 'enabled':
                raise RuntimeError('native memory synchronization stopped by lifecycle state')
            self._stopping.wait(0.5)
        raise RuntimeError('native memory synchronization stopped with the daemon')

    def sync_sources(self, config: Config, sources, *, startup: bool = True,
                     scan_problems: tuple[ImportProblem, ...] = ()) -> bool:
        """Return whether the next pass can wait for its regular schedule, even if a user decision is pending.
        ``scan_problems`` is why this pass could not look for folders, reported with what its import finds."""
        turn = self._findings.turn()
        if not sources:
            self._findings.record_refusals((), None, turn)
            retired, not_disconnected = self._retire_sources(())
            self._findings.record_failures((*scan_problems, *not_disconnected), turn, full=retired is not None)
            return bool(retired)
        started = time.perf_counter()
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
            self._findings.record_failures(
                (*scan_problems, _problem(f'agent memory sync: {exception_text.reason(e)}')), turn, full=True)
            event_log.update_failed('native-memory', str(e))
            return False
        _log_import(report, 'native-memory', started, startup=startup)
        if report.changed_records:
            stderr_note(
                "daecore: native memory synchronized "
                f"({report.records_imported} new, {report.records_updated} updated, "
                f"{report.records_withdrawn} withdrawn)"
            )
        # A pass judged every file only when it could read every source.
        complete = all(source.readable and source.scan_complete for source in sources)
        retired = self._take_in(report, sources, None if complete else _listed_files(sources), turn, full=True,
                                scan_problems=scan_problems)
        if not retired or report.retry_helps:
            return False
        if not report.failures:
            self._on_reconciled()
        return True

    def synchronize(self, config: Config, *, startup: bool = True) -> bool | None:
        """Synchronize native memory through file-sized admission checkpoints. Return whether the next pass can
        wait for its regular schedule, or None when other work holding Daecore kept this one from starting."""
        if not update_policy.automatic_sync_enabled():
            return False
        from daecore.sync.full_scan import FullScan

        scan, scan_problems = FullScan(admission=_scan_admission), ()
        try:
            from daecore.memory.native_import import refresh_consented_native_memory_sources

            if startup:
                sources = refresh_consented_native_memory_sources()
            elif scan.run():
                sources = scan.sources
            else:
                return None
        except Exception as exc:  # noqa: BLE001 - catch-up still runs from persisted consent
            stderr_note(f'daecore: native memory discovery skipped ({exc})')
            scan_problems = (_problem(f'agent memory folders could not be looked for: {exception_text.reason(exc)}'),)
            sources = self._connected_sources()
        if sources is None:
            # With no source inventory there is nothing to judge; the pass failed.
            return False
        can_wait = self.sync_sources(config, sources, startup=startup, scan_problems=scan_problems)
        if startup:
            self._record_scan(sources)
            return can_wait
        return can_wait and scan.recorded

    def _connected_sources(self):
        """The sources already consented to, when discovery could not run. None when they cannot be read either."""
        try:
            from daecore.memory.native_import import refresh_consented_native_memory_sources

            return refresh_consented_native_memory_sources()
        except Exception as exc:  # noqa: BLE001 - watcher remains best-effort
            stderr_note(f'daecore: consented native memory scan skipped ({exc})')
            if self._unusable_connections() is None:
                self._findings.record_failures(
                    (_problem(f'the connected agent memory could not be read: {exception_text.reason(exc)}'),),
                    self._findings.turn(), full=True)
            return None

    def start(self, config: Config) -> None:
        self._serving.run_background(
            'daecore-native-memory-sync', lambda: self._periodic(config), supervisor=True,
        )

    def _periodic(self, config: Config) -> None:
        """Run daily discovery until automatic sync is turned off or the service stops."""
        while update_policy.automatic_sync_enabled():
            if self._stopping.wait(_seconds_until_discovery()) or not self._discover(config):
                return

    def _discover(self, config: Config) -> bool:
        """Repeat one pass until it finishes. False once automatic sync is turned off or the service stops.

        Each failed pass doubles the wait for the next, up to the daily interval, so a failure that lasts costs
        eight retries on its first day and one a day after. A pass that other work kept from starting failed
        nothing: it waits as long again. A finished pass starts the next failure from five minutes."""
        from daecore.sync.discovery import FULL_DISCOVERY_INTERVAL_SECONDS

        retry = NATIVE_DISCOVERY_RETRY_SECONDS
        while update_policy.automatic_sync_enabled():
            try:
                completed = self.synchronize(config, startup=False)
            except Exception as e:  # noqa: BLE001 - background loop is best-effort
                stderr_note(f"daecore: periodic native memory sync skipped ({e})")
                completed = False
            if completed:
                return True
            if not update_policy.automatic_sync_enabled() or self._stopping.wait(retry):
                return False
            if completed is False:
                retry = min(retry * 2, FULL_DISCOVERY_INTERVAL_SECONDS)
        return False


def _scan_admission():
    from daecore.daemon.quiescence import background_mutation_unit

    return background_mutation_unit('native-memory-sync')


def _seconds_until_discovery() -> float:
    """The wait until the next daily discovery. An unreadable schedule runs one now."""
    try:
        from daecore.sync.discovery import seconds_until_native_discovery

        return max(0.0, seconds_until_native_discovery())
    except Exception as e:  # noqa: BLE001 - background loop is best-effort
        stderr_note(f"daecore: native discovery schedule unreadable ({e})")
        return 0.0


def _problem(reason: str, path: Path | None = None) -> ImportProblem:
    from daecore.memory.native_import import ImportProblem

    return ImportProblem(reason, path=path)


def _listed_files(sources) -> set[Path]:
    return {path for source in sources for path in (*(item.path for item in source.files), *source.blocked_files)}


def _log_import(report, source_path: str, started: float, *, startup: bool = False) -> None:
    event = event_log.native_sync_event(report, source_path, int((time.perf_counter() - started) * 1000))
    if startup:
        event['startup'] = True
    event_log.append_reindex_event(event)
