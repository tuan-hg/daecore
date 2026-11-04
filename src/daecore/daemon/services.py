"""Background service loops started by serve."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from daecore import envconf, exception_text


def page_breach_disproved(home: Path) -> bool:
    """Whether the daemon may close a page-check breach now.

    An update that can still roll back would return to a runtime that cannot
    read the closing, so the closing waits until the update has finished.
    """
    from daecore.daemon.update import update_in_progress
    from daecore.storage.integrity import pages_proven_intact

    return not update_in_progress() and pages_proven_intact(home)


def _replay_scheduler_if_due(scheduler) -> list[str]:
    """Run due scheduler work without tracing an idle cadence poll."""
    if not scheduler.has_overdue():
        return []

    from daecore.daemon.quiescence import background_mutation_unit

    with background_mutation_unit("daemon-scheduler") as admitted:
        return scheduler.replay_overdue() if admitted else []


# The scheduler loop wakes for its earliest due task, but never more often than
# this, so work that maintenance keeps deferring is not polled every second.
_SHORTEST_WAKE_SEC = 30.0


def start_scheduler(
    *,
    config=None,
    stop_event=None,
    wake_sec: float = 300.0,
):
    """Start daemon background task scheduling.

    Registers passive release awareness, bounded artifact hygiene and hourly
    resource observations on one worker.

    Tasks:
      ``release_notice_refresh``  — stable-release/source-revision awareness;
                                    never installs code and returns immediately
                                    after starting its worker thread.
      ``artifact_prune``          — daily bounded cleanup of ordinary recovery
                                    artifacts and managed-model cache data.
      ``released_work_prune``     — five-minute retries, runtime retirement and
                                    incremental database reclamation using the
                                    same cleanup owners.
      ``resource_observation``    — dated hardware and disk evidence for status.
      ``name_observation``        — completed workspace file/code-name scans.

    ``DAECORE_ARTIFACT_PRUNE_DISABLED`` is the emergency stop for
    ``artifact_prune``. There is no memory decay sweep: owned-memory attention
    derives from typed lifecycle events and exact deadlines, so nothing
    periodically rewrites lifecycle state and no sweep can hide or delete a
    memory.

    """
    import logging as _logging
    import threading as _threading
    import time as _time

    from daecore.config import load_daemon_config
    from daecore.daemon.quiescence import background_mutation_unit
    from daecore.daemon.scheduler import Scheduler, default_state_path
    from daecore.daemon.update import (
        DEFAULT_POLL_INTERVAL_SEC,
        start_release_notice_refresh,
    )

    if config is None:
        # Singleton-daemon scheduler: policy comes from the global daemon
        # config, never from the launch cwd's daecore.toml.
        config = load_daemon_config()

    _release_checks_enabled = config.updates.check
    _prune_enabled = not envconf.get('DAECORE_ARTIFACT_PRUNE_DISABLED')

    _log = _logging.getLogger(__name__)
    scheduler = Scheduler(default_state_path())

    def _admitted_task(name, callback):
        def _run():
            with background_mutation_unit(name) as admitted:
                if not admitted:
                    raise RuntimeError(
                        f"background operation {name!r} was deferred by maintenance"
                    )
                return callback()

        return _run

    if _release_checks_enabled:
        scheduler.register(
            'release_notice_refresh',
            DEFAULT_POLL_INTERVAL_SEC,
            _admitted_task(
                'release-notice',
                start_release_notice_refresh,
            ),
        )


    if _prune_enabled:
        def _report_cleanup(report):
            for outcome in report.get('outcomes', ()):
                if outcome.status in {'retained', 'deferred'}:
                    _log.info(
                        'daecore housekeeping [%s]: %s — %s',
                        outcome.status, outcome.path, outcome.reason,
                    )
            if report['deleted'] or report['skipped'] or report.get('cache_entries_removed'):
                _log.info(
                    "daecore housekeeping [artifact_prune]: deleted=%d "
                    "skipped=%d bytes=%d cache_entries=%d",
                    report['deleted'], report['skipped'],
                    report['bytes_removed'], report.get('cache_entries_removed', 0),
                )
            if report['errors']:
                raise RuntimeError('; '.join(report['errors']))

        def _released_work_task():
            from daecore.artifact_cleanup import incremental_cleanup_owners
            from daecore.paths import home
            from daecore.storage.janitor import collect_released_work

            index_path = getattr(config, 'index_path', None)
            _report_cleanup(collect_released_work(
                home(), index_paths=(Path(index_path),) if index_path else (),
                owner_collections=incremental_cleanup_owners(home(), index_path=Path(index_path) if index_path else None),
            ))

        scheduler.register(
            'released_work_prune', 300.0,
            _admitted_task('artifact-prune', _released_work_task),
        )

        def _prune_task():
            from daecore.artifact_cleanup import reclaim_space
            from daecore.paths import home
            index_path = getattr(config, 'index_path', None)
            _report_cleanup(reclaim_space(home(), index_path=Path(index_path) if index_path else None))

        scheduler.register(
            'artifact_prune',
            86400.0,
            _admitted_task('artifact-prune', _prune_task),
        )

    _replay_scheduler_if_due(scheduler)

    # Register after the synchronous startup pass: resource walks belong on
    # this existing worker, never on the daemon's readiness path.
    from daecore.backup.checkpoint.inventory import observe_managed
    from daecore.daemon.resource_observation import resource_observation_task
    from daecore.resources import REFRESH_SECONDS

    scheduler.register('resource_observation', REFRESH_SECONDS,
                       _admitted_task('daemon-scheduler', resource_observation_task(config, checkpoint_observer=observe_managed)))

    from daecore.daemon.name_observation import NAME_SCAN_INTERVAL, name_observation_task

    scheduler.register('name_observation', NAME_SCAN_INTERVAL,
                       _admitted_task('name-observation', name_observation_task(config, stop_event=stop_event)))

    _loop_cadence = max(1.0, min(float(wake_sec), float(DEFAULT_POLL_INTERVAL_SEC)))

    def _next_wait() -> float:
        # Wake in time for the earliest due task, such as a census follow-up,
        # but no more often than the floor while due work stays deferred.
        due_in = scheduler.seconds_until_due()
        return _loop_cadence if due_in is None else min(_loop_cadence, max(_SHORTEST_WAKE_SEC, due_in))

    def _loop():
        while True:
            if stop_event is not None and stop_event.is_set():
                return
            try:
                _replay_scheduler_if_due(scheduler)
            except Exception as exc:  # noqa: BLE001 - retry reservation/publication failures on the next cadence
                _log.error('daecore scheduler: %s', exception_text.diagnostic_text(exc))
            if stop_event is not None:
                if stop_event.wait(_next_wait()):
                    return
            else:
                _time.sleep(_next_wait())

    t = _threading.Thread(target=_loop, name='daecore-scheduler', daemon=True)
    t.start()
    return scheduler


_DRIFT_MONITOR_INITIAL_DELAY_SEC = 8.0


def start_drift_monitor(
    config,
    *,
    cadence_sec: float = 300.0,
    stop_event=None,
):
    """Start the daemon-owned drift-surfacing thread.

    Keeps drift the boot pass detected (schema / embedder / classifier)
    visible on a slow cadence while the daemon runs; execution belongs to
    `daecore update` and the exact owner commands findings name. ALWAYS
    started — drift visibility is a core lifecycle guarantee, so it must not
    sit behind ``start_scheduler``'s enablement gate. Each pass is pure
    reads plus one diagnostic event; the thread dies with the process
    (see `daecore.daemon.convergence`).
    """
    import logging as _logging
    import threading as _threading
    import time as _time

    from daecore.daemon.convergence import run_convergence_pass
    from daecore.daemon.quiescence import background_mutation_unit

    _log = _logging.getLogger(__name__)

    def _loop():
        # Let the boot drift snapshot land and warmup settle before the first
        # pass; a missed snapshot just no-ops the gate and the next cadence
        # picks it up.
        if stop_event is not None:
            if stop_event.wait(_DRIFT_MONITOR_INITIAL_DELAY_SEC):
                return
        else:
            _time.sleep(_DRIFT_MONITOR_INITIAL_DELAY_SEC)
        # The owed plan from this loop's last completed pass. An unchanged
        # plan is not re-logged or re-recorded — one line per change keeps a
        # standing migration visible without ~288 identical lines a day.
        last_pending = None
        while True:
            try:
                with background_mutation_unit("package-convergence") as admitted:
                    if admitted:
                        result = run_convergence_pass(
                            config=config, previous_pending=last_pending,
                        )
                        if result.pending and result.pending != last_pending:
                            _log.info(
                                "daecore drift: operator migration owed for %s",
                                ", ".join(result.pending),
                            )
                        if not result.deferred:
                            # A deferred pass assessed nothing; keep the last
                            # known plan so the post-update pass re-compares
                            # against real state.
                            last_pending = result.pending
            except Exception as exc:  # noqa: BLE001 — a pass hiccup never kills the loop
                _log.warning(
                    "daecore drift surfacing: pass skipped — %s",
                    exception_text.diagnostic_text(exc),
                )
            if stop_event is not None:
                if stop_event.wait(cadence_sec):
                    return
            else:
                _time.sleep(cadence_sec)

    t = _threading.Thread(target=_loop, name='daecore-convergence', daemon=True)
    t.start()
    return t


ASSURANCE_MONITOR_POLL_SECONDS = 5.0
ASSURANCE_MONITOR_UNIT = "assurance-monitor"
_MANAGED_CHECKPOINT_POLL_SECONDS = 60.0
_MANAGED_CHECKPOINT_FAILURE_BASE_SECONDS = 60.0
_MANAGED_CHECKPOINT_FAILURE_CAP_SECONDS = 3600.0


@dataclass(slots=True)
class _ManagedCheckpointSchedule:
    """Rate-limit heavy checkpoint inspection and back off persistent faults."""

    normal_interval: float
    failure_base: float
    failure_cap: float
    _next_attempt: float = 0.0
    _failure_delay: float = 0.0

    def __post_init__(self) -> None:
        if self.normal_interval <= 0 or self.failure_base <= 0:
            raise ValueError("checkpoint schedule intervals must be positive")
        if self.failure_cap < self.failure_base:
            raise ValueError("checkpoint failure cap cannot be below its base")

    def due(self, now: float) -> bool:
        return now >= self._next_attempt

    def record_success(self, now: float) -> None:
        self._failure_delay = 0.0
        self._next_attempt = now + self.normal_interval

    def record_failure(self, now: float) -> None:
        self._failure_delay = min(
            max(self.failure_base, self._failure_delay * 2),
            self.failure_cap,
        )
        self._next_attempt = now + self._failure_delay


def start_assurance_monitor(
    *,
    home,
    master_key,
    config=None,
    stop_event=None,
    poll_seconds: float = ASSURANCE_MONITOR_POLL_SECONDS,
):
    """Start the durable catalog-driven assurance monitor."""
    if master_key is None:
        return None
    if poll_seconds <= 0:
        raise ValueError("assurance monitor poll_seconds must be positive")

    import logging
    import threading
    import time

    from daecore.assurance.intent import load_validated_intent_registry
    from daecore.assurance.monitoring import AssuranceMonitor
    from daecore.assurance.repair.engine import RepairEngine
    from daecore.assurance_runtime.builtin import build_builtin_catalog
    from daecore.assurance_runtime.provider_set import (
        build_assurance_provider_set,
        load_assurance_runtime_context,
    )
    from daecore.assurance_runtime.repair import build_builtin_repair_registry
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
    from daecore.backup.checkpoint.verify import reap_stale_checkpoint_scratch
    from daecore.storage.meta_store import open_meta_store

    resolved_home = Path(home)
    log = logging.getLogger(__name__)
    meta_store = open_meta_store(resolved_home, master_key)
    try:
        ledger = meta_store.assurance_ledger()
        catalog = build_builtin_catalog()
        runtime_context = load_assurance_runtime_context(config)
        repair_registry = build_builtin_repair_registry()
        repair_engine = RepairEngine(ledger, repair_registry)
        checkpoint_engine = CanonicalCheckpointEngine(resolved_home, master_key)

        class _DaemonMaster:
            """The master the daemon already resolved and published under."""

            key = bytes(master_key)

        def _current_master():
            import hmac

            from daecore.security.key_material import resolve_master

            current = resolve_master(config=config, home=resolved_home)
            if not hmac.compare_digest(bytes(current.key), bytes(master_key)):
                raise RuntimeError("the active key no longer matches encrypted authority")
            return current

        from daecore.assurance.integrity.proof import AssuranceIntegrityOwner

        integrity_owner = AssuranceIntegrityOwner(
            home=resolved_home,
            ledger=ledger,
            meta_store=meta_store,
            master_key=bytes(master_key),
            pages_intact=lambda: page_breach_disproved(resolved_home),
        )
        provider_set = build_assurance_provider_set(
            home=resolved_home,
            config=runtime_context.config,
            master=_DaemonMaster(),
            master_supplier=_current_master,
            ledger=ledger,
            catalog=catalog,
            checkpoint_engine=checkpoint_engine,
            integrity_owner=integrity_owner,
            workspace_count=runtime_context.workspace_count,
        )
        monitor = AssuranceMonitor(
            catalog,
            provider_set.observations,
            ledger,
            intents=load_validated_intent_registry(
                resolved_home,
                catalog.capabilities.values(),
            ),
            repair_engine=repair_engine,
            integrity_owner=integrity_owner,
        )
        checkpoint_schedule = _ManagedCheckpointSchedule(
            normal_interval=_MANAGED_CHECKPOINT_POLL_SECONDS,
            failure_base=_MANAGED_CHECKPOINT_FAILURE_BASE_SECONDS,
            failure_cap=_MANAGED_CHECKPOINT_FAILURE_CAP_SECONDS,
        )

        def _loop() -> None:
            from daecore.daemon.quiescence import background_mutation_unit

            initial_pass = True
            try:
                while stop_event is None or not stop_event.is_set():
                    with background_mutation_unit(
                        ASSURANCE_MONITOR_UNIT,
                        trace_routine_lifecycle=False,
                    ) as admitted:
                        if admitted:
                            checkpoint_changed = False
                            checkpoint_due = checkpoint_schedule.due(time.monotonic())
                            if checkpoint_due:
                                checkpoint_now = time.monotonic()
                                idle = False
                                try:
                                    from daecore.daemon.quiescence import (
                                        get_quiescence_controller,
                                    )

                                    active = (
                                        get_quiescence_controller().snapshot().active_units
                                    )
                                    idle = active == ((ASSURANCE_MONITOR_UNIT, 1),)
                                    if idle:
                                        checkpoint_changed = (
                                            checkpoint_engine.maybe_create_managed(idle=True)
                                            is not None
                                        )
                                except Exception as exc:  # noqa: BLE001 - checkpoint failure records backoff and retries
                                    checkpoint_changed = bool(
                                        getattr(exc, "failure_recorded", False)
                                    )
                                    checkpoint_schedule.record_failure(checkpoint_now)
                                    log.warning(
                                        "managed checkpoint pass failed: %s",
                                        exception_text.diagnostic_text(exc),
                                    )
                                else:
                                    # A busy daemon did not attempt checkpoint work.
                                    # Keep the pass due so the first later idle poll
                                    # can act without reopening stores while busy.
                                    if idle:
                                        checkpoint_schedule.record_success(checkpoint_now)
                                if idle:
                                    try:
                                        reap_stale_checkpoint_scratch()
                                    except Exception as exc:  # noqa: BLE001 - scratch cleanup must not invalidate a completed checkpoint
                                        log.warning(
                                            "checkpoint scratch janitor failed: %s",
                                            exception_text.diagnostic_text(exc),
                                        )
                            if checkpoint_changed:
                                monitor.record_event("canonical.changed")
                            try:
                                monitor.reconcile_all_freshness()
                                # Seed every missing/stale proof before startup can
                                # claim readiness. Later cadence boundaries are
                                # spread across ticks so model, store, and host
                                # probes do not form a periodic CPU burst.
                                monitor.run_due(
                                    max_checks=None if initial_pass else 1,
                                )
                                initial_pass = False
                                repair_engine.run_queued()
                            except Exception as exc:  # noqa: BLE001 - monitor failures retry on the next poll
                                log.warning(
                                    "assurance monitor pass failed: %s",
                                    exception_text.diagnostic_text(exc),
                                )
                    if stop_event is not None:
                        if stop_event.wait(poll_seconds):
                            return
                    else:
                        time.sleep(poll_seconds)
            finally:
                meta_store.close()

        thread = threading.Thread(
            target=_loop,
            name="daecore-assurance-monitor",
            daemon=True,
        )
        thread.start()
        return monitor
    except BaseException:  # close startup ownership before propagating failure or cancellation
        meta_store.close()
        raise
