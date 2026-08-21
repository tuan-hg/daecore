"""Background service loops started by serve."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from daecore import envconf


def _replay_scheduler_if_due(scheduler) -> list[str]:
    """Run due scheduler work without tracing an idle cadence poll."""
    if not scheduler.has_overdue():
        return []

    from daecore.daemon.maintenance.quiescence import background_mutation_unit

    with background_mutation_unit("daemon-scheduler") as admitted:
        return scheduler.replay_overdue() if admitted else []


def _start_scheduler(
    *,
    config=None,
    stop_event=None,
    wake_sec: float = 300.0,
):
    """Start daemon background task scheduling.

    Registers passive release awareness plus optional maintenance work; starts
    the loop thread when at least one task is registered.

    Tasks:
      ``release_notice_refresh``  — stable-release/source-revision awareness;
                                    never installs code and returns immediately
                                    after starting its worker thread.
      ``coactivation_synthesis``  — gated on ``maintenance.synthesis_enabled``
                                    (DEFAULT-OFF); calls
                                    ``synthesize_coactivations``.
      ``artifact_prune``          — daily bounded cleanup of ordinary recovery
                                    artifacts and managed-model cache data.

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

    import daecore.cli.daemon_commands as _pkg
    from daecore.daemon.maintenance.quiescence import background_mutation_unit
    from daecore.daemon.scheduler import Scheduler, default_state_path
    from daecore.daemon.update import (
        DEFAULT_POLL_INTERVAL_SEC,
        passive_update_checks_enabled,
        start_release_notice_refresh,
    )

    if config is None:
        # Singleton-daemon scheduler: policy comes from the global daemon
        # config, never from the launch cwd's daecore.toml.
        config = _pkg._load_daemon_config()

    _release_checks_enabled = passive_update_checks_enabled()
    _maint = getattr(config, 'maintenance', None)
    _synthesis_enabled = getattr(_maint, 'synthesis_enabled', False)
    _interval_sec = getattr(_maint, 'interval_sec', 86400)
    _prune_enabled = (
        getattr(_maint, 'artifact_prune_enabled', True)
        and not envconf.get('DAECORE_ARTIFACT_PRUNE_DISABLED')
    )

    # Nothing to do — return None, no thread started.
    if not (_release_checks_enabled or _synthesis_enabled or _prune_enabled):
        return None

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
        def _prune_task():
            from daecore.inference.model.cache import collect_model_cache
            from daecore.paths import home
            from daecore.storage.janitor import execute_prune, plan_prune
            failures = []
            try:
                report = execute_prune(plan_prune(home()))
                if report['deleted'] or report['skipped']:
                    _log.info(
                        "daecore maintenance [artifact_prune]: deleted=%d "
                        "skipped=%d bytes=%d",
                        report['deleted'], report['skipped'],
                        report['bytes_reclaimed'],
                    )
            except Exception as exc:  # noqa: BLE001 - run model cleanup too
                failures.append(exc)
                _log.error(
                    "daecore maintenance [artifact_prune]: failed — %s: %s",
                    type(exc).__name__, exc,
                )
            try:
                model_report = collect_model_cache()
                if (
                    model_report.deleted
                    or model_report.skipped
                    or model_report.errors
                ):
                    _log.info(
                        "daecore maintenance [model_cache]: deleted=%d "
                        "skipped=%d bytes=%d errors=%d",
                        model_report.deleted,
                        model_report.skipped,
                        model_report.bytes_removed,
                        len(model_report.errors),
                    )
            except Exception as exc:  # noqa: BLE001 - scheduler owns retry
                failures.append(exc)
                _log.error(
                    "daecore maintenance [model_cache]: failed — %s: %s",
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

    if _synthesis_enabled:
        def _synthesis_task():
            from daecore.memory.store import MemoryStore
            from daecore.memory.synthesis import synthesize_coactivations
            try:
                store = MemoryStore(config)
                created = synthesize_coactivations(store, apply=True)
                _log.info(
                    "daecore maintenance [coactivation_synthesis]: created=%d",
                    len(created),
                )
            except Exception as exc:
                _log.error(
                    "daecore maintenance [coactivation_synthesis]: failed — %s: %s",
                    type(exc).__name__, exc,
                )
                raise

        scheduler.register(
            'coactivation_synthesis',
            float(_interval_sec),
            _admitted_task('coactivation-synthesis', _synthesis_task),
        )

    _replay_scheduler_if_due(scheduler)

    _loop_cadence = max(1.0, min(float(wake_sec), float(DEFAULT_POLL_INTERVAL_SEC)))

    def _loop():
        while True:
            if stop_event is not None and stop_event.is_set():
                return
            _time.sleep(_loop_cadence)
            if stop_event is not None and stop_event.is_set():
                return
            _replay_scheduler_if_due(scheduler)

    t = _threading.Thread(target=_loop, name='daecore-scheduler', daemon=True)
    t.start()
    return scheduler


def _start_convergence_executor(
    args,
    config,
    *,
    initial_delay_sec: float = 8.0,
    cadence_sec: float = 300.0,
    stop_event=None,
):
    """Start the daemon-owned auto-reconcile executor thread.

    Converges drift the boot pass detected (schema / embedder / classifier)
    and retries backed-off rules on a slow cadence. ALWAYS started —
    convergence is a core lifecycle guarantee, not a maintenance opt-in like
    coactivation synthesis, so it must not sit behind ``_start_scheduler``'s
    enablement gate. A DEDICATED thread rather than a scheduler task: the
    per-rule backoff state (`reconcile-failures.json`) already owns retry
    timing, so a scheduler `last_run` would be a second, conflicting source of
    truth. Each pass is drain-aware and serialized by `reconcile.lock`; the
    thread dies with the process (a force-close drain kills it mid-rule
    safely — see `daecore.daemon.convergence`).
    """
    import logging as _logging
    import threading as _threading
    import time as _time

    from daecore.daemon.convergence import run_convergence_pass
    from daecore.daemon.maintenance.quiescence import background_mutation_unit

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
        while True:
            try:
                with background_mutation_unit("package-convergence") as admitted:
                    if admitted:
                        result = run_convergence_pass(args, config=config)
                        if result.ran:
                            _log.info(
                                "daecore convergence: reconciled %s",
                                ", ".join(result.ran),
                            )
            except Exception as exc:  # noqa: BLE001 — a pass hiccup never kills the loop
                _log.warning(
                    "daecore convergence: pass skipped — %s: %s",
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
    _failure_count: int = 0

    def __post_init__(self) -> None:
        if self.normal_interval <= 0 or self.failure_base <= 0:
            raise ValueError("checkpoint schedule intervals must be positive")
        if self.failure_cap < self.failure_base:
            raise ValueError("checkpoint failure cap cannot be below its base")

    def due(self, now: float) -> bool:
        return now >= self._next_attempt

    def record_success(self, now: float) -> None:
        self._failure_count = 0
        self._next_attempt = now + self.normal_interval

    def record_failure(self, now: float) -> None:
        self._failure_count += 1
        delay = min(
            self.failure_base * (2 ** (self._failure_count - 1)),
            self.failure_cap,
        )
        self._next_attempt = now + delay


def _start_assurance_monitor_loop(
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

    from daecore.assurance.builtin import build_builtin_catalog
    from daecore.assurance.intent import load_validated_intent_registry
    from daecore.assurance.monitoring import AssuranceMonitor
    from daecore.assurance.provider_set import (
        build_assurance_provider_set,
        load_assurance_runtime_context,
    )
    from daecore.assurance.repair.builtin import build_builtin_repair_registry
    from daecore.assurance.repair.engine import RepairEngine, RepairSource
    from daecore.backup.checkpoint import (
        CanonicalCheckpointEngine,
        reap_stale_checkpoint_scratch,
    )
    from daecore.storage.meta_store import open_meta_store

    resolved_home = Path(home)
    log = logging.getLogger(__name__)
    meta_store = open_meta_store(resolved_home, master_key)
    ledger = meta_store.assurance_ledger()
    catalog = build_builtin_catalog()
    runtime_context = load_assurance_runtime_context(config)
    repair_registry = build_builtin_repair_registry()
    repair_engine = RepairEngine(ledger, repair_registry)
    checkpoint_engine = CanonicalCheckpointEngine(resolved_home, master_key)

    class _DaemonKeyVerdict:
        key = bytes(master_key)

    def _current_key_verdict():
        import hmac

        from daecore.security.sqlcipher_keystore import resolve_key

        verdict = resolve_key(
            config=runtime_context.config,
            encryption_required=False,
            create=False,
            existing_store=True,
        )
        if verdict.key is None or not hmac.compare_digest(
            bytes(verdict.key), bytes(master_key)
        ):
            raise RuntimeError("the active key no longer matches encrypted authority")
        return verdict

    provider_set = build_assurance_provider_set(
        home=resolved_home,
        config=runtime_context.config,
        key_verdict=_DaemonKeyVerdict(),
        key_verdict_supplier=_current_key_verdict,
        ledger=ledger,
        catalog=catalog,
        repair_registry=repair_registry,
        checkpoint_engine=checkpoint_engine,
        workspace_roots=runtime_context.workspace_roots,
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
        repair_source=RepairSource.MONITOR,
    )
    checkpoint_schedule = _ManagedCheckpointSchedule(
        normal_interval=_MANAGED_CHECKPOINT_POLL_SECONDS,
        failure_base=_MANAGED_CHECKPOINT_FAILURE_BASE_SECONDS,
        failure_cap=_MANAGED_CHECKPOINT_FAILURE_CAP_SECONDS,
    )
    try:
        from daecore import server as _server

        _server._assurance_monitor = monitor
        _server._assurance_repair_engine = repair_engine
        _server._canonical_checkpoint_engine = checkpoint_engine
    except Exception:
        pass

    def _loop() -> None:
        from daecore.daemon.maintenance.quiescence import background_mutation_unit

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
                                from daecore.daemon.maintenance.quiescence import (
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
                            except Exception as exc:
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
                                except Exception as exc:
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
                        except Exception as exc:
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
