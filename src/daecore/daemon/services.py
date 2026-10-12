"""Background service loops started by serve."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from daecore import envconf


def _replay_scheduler_if_due(scheduler) -> list[str]:
    """Run due scheduler work without tracing an idle cadence poll."""
    if not scheduler.has_overdue():
        return []

    from daecore.daemon.quiescence import background_mutation_unit

    with background_mutation_unit("daemon-scheduler") as admitted:
        return scheduler.replay_overdue() if admitted else []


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
      ``resource_observation``    — dated hardware and disk evidence for status.

    The maintenance tasks resolve their ``MemoryStore`` lazily at each fire
    rather than constructing one at registration time, mirroring the pattern
    used by the rest of the daemon (no store singleton in ``cmd_serve``).
    Each maintenance callback is also wrapped fail-soft: any exception is
    logged and re-raised so the scheduler's own retry logic sets a near-term
    retry_ts rather than scheduling a full-interval wait.
    """
    import logging as _logging
    import threading as _threading
    import time as _time

    from daecore.config import load_daemon_config
    from daecore.daemon.quiescence import background_mutation_unit
    from daecore.daemon.scheduler import Scheduler, default_state_path
    from daecore.daemon.update import (
        DEFAULT_POLL_INTERVAL_SEC,
        passive_update_checks_enabled,
        start_release_notice_refresh,
    )

    if config is None:
        # Singleton-daemon scheduler: policy comes from the global daemon
        # config, never from the launch cwd's daecore.toml.
        config = load_daemon_config()

    _release_checks_enabled = passive_update_checks_enabled()
    _maint = getattr(config, 'maintenance', None)
    _prune_enabled = (
        getattr(_maint, 'artifact_prune_enabled', True)
        and not envconf.get('DAECORE_ARTIFACT_PRUNE_DISABLED')
    )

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
        def _released_work_task():
            from daecore.paths import home
            from daecore.storage.janitor import collect_released_work

            index_path = getattr(config, 'index_path', None)
            report = collect_released_work(home(), index_paths=(Path(index_path),) if index_path else ())
            if report['errors']:
                raise RuntimeError('; '.join(report['errors']))

        scheduler.register(
            'released_work_prune', 300.0,
            _admitted_task('artifact-prune', _released_work_task),
        )

        def _prune_task():
            from daecore.artifact_cleanup import artifact_cleanup_owners
            from daecore.inference.model.cache import collect_model_cache
            from daecore.memory.canonical.access_lock import store_access
            from daecore.paths import home
            from daecore.storage.janitor import collect_disposable
            failures = []
            try:
                index_path = getattr(config, 'index_path', None)
                owner_home = home()
                report = collect_disposable(
                    owner_home, index_paths=(Path(index_path),) if index_path else (),
                    backup_lease=store_access,
                    owner_collections=artifact_cleanup_owners(owner_home, index_path=Path(index_path) if index_path else None),
                )
                if report.get('errors'):
                    failures.append(RuntimeError('; '.join(report['errors'])))
                    _log.error('daecore housekeeping [artifact_prune]: %s', report['errors'])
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
                        report['bytes_reclaimed'], report.get('cache_entries_removed', 0),
                    )
            except Exception as exc:  # noqa: BLE001 - run model cleanup too
                failures.append(exc)
                _log.error(
                    "daecore housekeeping [artifact_prune]: failed — %s: %s",
                    type(exc).__name__, exc,
                )
            try:
                model_report = collect_model_cache()
                if model_report.errors:
                    failures.append(RuntimeError('; '.join(model_report.errors)))
                if (
                    model_report.deleted
                    or model_report.skipped
                    or model_report.errors
                ):
                    _log.info(
                        "daecore housekeeping [model_cache]: deleted=%d "
                        "skipped=%d bytes=%d errors=%d",
                        model_report.deleted,
                        model_report.skipped,
                        model_report.bytes_removed,
                        len(model_report.errors),
                    )
            except Exception as exc:  # noqa: BLE001 - scheduler owns retry
                failures.append(exc)
                _log.error(
                    "daecore housekeeping [model_cache]: failed — %s: %s",
                    type(exc).__name__, exc,
                )
            if failures:
                raise RuntimeError(
                    f"{len(failures)} daily cleanup owner(s) failed"
                ) from failures[0]

        scheduler.register(
            'artifact_prune',
            86400.0,
            _admitted_task('artifact-prune', _prune_task),
        )

    _replay_scheduler_if_due(scheduler)

    # Register after the synchronous startup pass: resource walks belong on
    # this existing worker, never on the daemon's readiness path.
    from daecore.status.resources import REFRESH_SECONDS, refresh_resources

    scheduler.register('resource_observation', REFRESH_SECONDS,
                       _admitted_task('daemon-scheduler', lambda: refresh_resources(config)))

    _loop_cadence = max(1.0, min(float(wake_sec), float(DEFAULT_POLL_INTERVAL_SEC)))

    def _loop():
        while True:
            if stop_event is not None and stop_event.is_set():
                return
            try:
                _replay_scheduler_if_due(scheduler)
            except Exception as exc:  # noqa: BLE001 - retry reservation/publication failures on the next cadence
                _log.error('daecore scheduler: %s: %s', type(exc).__name__, exc)
            if stop_event is not None:
                if stop_event.wait(_loop_cadence):
                    return
            else:
                _time.sleep(_loop_cadence)

    t = _threading.Thread(target=_loop, name='daecore-scheduler', daemon=True)
    t.start()
    return scheduler


def start_drift_monitor(
    config,
    *,
    initial_delay_sec: float = 8.0,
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
            if stop_event.wait(initial_delay_sec):
                return
        else:
            _time.sleep(initial_delay_sec)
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
                    "daecore drift surfacing: pass skipped — %s: %s",
                    type(exc).__name__, exc,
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
                                            checkpoint_engine.maybe_create_managed(
                                                changed=True,
                                                idle=True,
                                            )
                                            is not None
                                        )
                                except Exception as exc:  # noqa: BLE001 - checkpoint failure records backoff and retries
                                    checkpoint_changed = bool(
                                        getattr(exc, "failure_recorded", False)
                                    )
                                    checkpoint_schedule.record_failure(checkpoint_now)
                                    log.warning(
                                        "managed checkpoint pass failed: %s: %s",
                                        type(exc).__name__,
                                        exc,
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
                                            "checkpoint scratch janitor failed: %s: %s",
                                            type(exc).__name__,
                                            exc,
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
                                    "assurance monitor pass failed: %s: %s",
                                    type(exc).__name__,
                                    exc,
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
