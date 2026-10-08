"""Consented native-memory catch-up, file mutations and scheduled discovery."""
from __future__ import annotations

import sys
import time
from contextlib import contextmanager
from pathlib import Path

from daecore.config import Config
from daecore.server import watch_events, watch_routing

NATIVE_DISCOVERY_RETRY_SECONDS = 5 * 60


class NativeSync:
    def __init__(self, serving, stopping):
        self._serving = serving
        self._lifecycle_stopping = stopping

    def apply_event(self, abs_path: Path, sources) -> bool:
        """Synchronize the consented native-memory source containing ``abs_path``."""
        config = self._serving.config()
        t0 = time.perf_counter()
        try:
            from datetime import UTC, datetime, timedelta
            from uuid import uuid4

            from daecore.memory.native_import import (
                NativeReconciliation,
                import_native_memory_sources,
            )
            source_group = tuple(sources)
            positive_paths = (
                (abs_path,)
                if source_group
                and all(source.readable for source in source_group)
                and not abs_path.exists()
                else ()
            )
            reconciliation = NativeReconciliation(
                epoch_id=f'native-watcher:{uuid4().hex}',
                observed_at=datetime.now(tz=UTC),
                minimum_epoch_separation=timedelta(
                    milliseconds=max(0, config.live_reindex.quiet_window_ms)
                ),
                positive_removed_paths=positive_paths,
            )
            report = import_native_memory_sources(
                config,
                list(source_group),
                store=self._serving.memory_store(),
                reconciliation=reconciliation,
                complete_source_set=False,
            )
        except Exception as e:  # noqa: BLE001 - watcher must never crash
            print(
                f"daecore native-memory-sync: failed for {abs_path} ({e})",
                file=sys.stderr,
            )
            watch_events._append_reindex_event({
                'kind': 'error',
                'source_path': str(abs_path),
                'inserted': 0,
                'deleted': 0,
                'unchanged': 0,
                'chunk_count': 0,
                'error': str(e),
            })
            return False

        duration_ms = int((time.perf_counter() - t0) * 1000)
        watch_events._append_reindex_event(watch_events._native_sync_event(report, str(abs_path), duration_ms))
        return not (report.errors or report.skipped_oversize or report.transient_unavailable_sources)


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
        if not sources:
            return True
        t0 = time.perf_counter()
        try:
            from daecore.memory.native_import import import_native_memory_sources
            report = import_native_memory_sources(
                config,
                sources,
                store=self._serving.memory_store(),
                mutation_scope=self._mutation_scope,
            )
        except Exception as e:  # noqa: BLE001 - a failed sync is reported and recorded, never fatal
            print(f"daecore: native memory startup sync skipped ({e})", file=sys.stderr)
            watch_events._append_reindex_event({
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
        watch_events._append_reindex_event(event)
        if report.changed_records:
            print(
                "daecore: native memory synchronized "
                f"({report.records_imported} new, {report.records_updated} updated, "
                f"{report.records_withdrawn} withdrawn)",
                file=sys.stderr,
            )
        return not (
            report.errors
            or report.skipped_oversize
            or report.transient_unavailable_sources
        )


    def synchronize(self, config: Config, *, startup: bool = True) -> bool:
        """Synchronize native memory through file-sized admission checkpoints."""
        if not watch_routing._automatic_sync_enabled():
            return False
        full_discovery_completed = False
        try:
            from daecore.memory.consent import consent_state
            from daecore.memory.native_import import (
                discover_native_memory_sources,
                refresh_consented_native_memory_sources,
                select_consented_native_memory_sources,
            )
            from daecore.sync.discovery import persist_native_discovery
            from daecore.workspace.registry import load_registry

            if startup:
                sources = refresh_consented_native_memory_sources()
            else:
                from daecore.daemon.quiescence import (
                    background_mutation_unit,
                )

                discovered = discover_native_memory_sources(include_empty=True)
                registry = load_registry()
                consent = consent_state()
                with background_mutation_unit('native-memory-sync') as admitted:
                    if not admitted:
                        return False
                    persist_native_discovery(
                        discovered,
                        complete_scan=True,
                        workspace_display={
                            entry.workspace_id: entry.display_name
                            for entry in (
                                registry.workspaces if registry is not None else ()
                            )
                        },
                    )
                full_discovery_completed = True
                sources = select_consented_native_memory_sources(
                    discovered,
                    state=consent,
                    include_all_consent=True,
                )
        except Exception as exc:  # noqa: BLE001 - catch-up still runs from persisted consent
            print(f'daecore: native memory discovery skipped ({exc})', file=sys.stderr)
            try:
                from daecore.memory.native_import import refresh_consented_native_memory_sources

                sources = refresh_consented_native_memory_sources()
            except Exception as fallback_exc:  # noqa: BLE001 - watcher remains best-effort
                print(
                    f'daecore: consented native memory scan skipped ({fallback_exc})',
                    file=sys.stderr,
                )
                sources = []
        synchronized = self.sync_sources(config, sources, startup=startup)
        return synchronized and (startup or full_discovery_completed)


    def start(self, config: Config) -> None:
        self._serving.run_background(
            'daecore-native-memory-sync', lambda: self._periodic(config),
        )


    def _periodic(self, config: Config) -> None:
        """Run daily discovery, retrying a failed pass before reading its watermark."""
        while True:
            if not watch_routing._automatic_sync_enabled():
                return
            try:
                from daecore.sync.discovery import seconds_until_native_discovery

                delay = seconds_until_native_discovery()
            except Exception as e:  # noqa: BLE001 - background loop is best-effort
                print(
                    f"daecore: native discovery schedule unreadable ({e})",
                    file=sys.stderr,
                )
                delay = 0.0
            if self._lifecycle_stopping.wait(max(0.0, delay)):
                return
            if not watch_routing._automatic_sync_enabled():
                return
            while True:
                try:
                    completed = self.synchronize(
                        config, startup=False,
                    )
                except Exception as e:  # noqa: BLE001 - background loop is best-effort
                    print(
                        f"daecore: periodic native memory sync skipped ({e})",
                        file=sys.stderr,
                    )
                    completed = False
                if not watch_routing._automatic_sync_enabled():
                    return
                if completed:
                    break
                if self._lifecycle_stopping.wait(NATIVE_DISCOVERY_RETRY_SECONDS):
                    return


