"""Background service loops started by serve."""
from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daecore import envconf, exception_text

_log = logging.getLogger(__name__)


def page_breach_disproved(home: Path) -> bool:
    """Whether the daemon may close a page-check breach now.

    An update that can still roll back would return to a runtime that cannot
    read the closing, so the closing waits until the update has finished.
    """
    from daecore.daemon.update.ownership import update_in_progress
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
      ``name_observation``        — completed workspace file listings.

    ``DAECORE_ARTIFACT_PRUNE_DISABLED`` is the emergency stop for
    ``artifact_prune``. There is no memory decay sweep: nothing periodically
    rewrites a memory, and no sweep can hide or delete one.

    """
    from daecore.config import load_daemon_config
    from daecore.daemon.release_notices import (
        DEFAULT_POLL_INTERVAL_SEC,
        start_release_notice_refresh,
    )
    from daecore.daemon.scheduler import Scheduler, default_state_path

    if config is None:
        # Singleton-daemon scheduler: policy comes from the global daemon
        # config, never from the launch cwd's daecore.toml.
        config = load_daemon_config()

    release_checks_enabled = config.updates.check
    prune_enabled = not envconf.get('DAECORE_ARTIFACT_PRUNE_DISABLED')

    scheduler = Scheduler(default_state_path())
    if release_checks_enabled:
        scheduler.register(
            'release_notice_refresh',
            DEFAULT_POLL_INTERVAL_SEC,
            _admitted_task(
                'release-notice',
                start_release_notice_refresh,
            ),
        )
    if prune_enabled:
        scheduler.register(
            'released_work_prune', 300.0,
            _admitted_task('artifact-prune', lambda: _collect_released_work(config)),
        )
        scheduler.register(
            'artifact_prune',
            86400.0,
            _admitted_task('artifact-prune', lambda: _reclaim_space(config)),
        )

    _replay_scheduler_if_due(scheduler)

    # Register after the synchronous startup pass: resource walks belong on
    # this existing worker, never on the daemon's readiness path.
    from daecore.backup.checkpoint.inventory import observe_managed
    from daecore.daemon_process.resource_observation import resource_observation_task
    from daecore.resources import REFRESH_SECONDS

    scheduler.register('resource_observation', REFRESH_SECONDS,
                       _admitted_task('daemon-scheduler', resource_observation_task(config, checkpoint_observer=observe_managed)))

    from daecore.daemon_process.name_observation import (
        NAME_SCAN_STARTUP_DELAY,
        name_observation_task,
    )
    from daecore.memory.code_references.limits import NAME_SCAN_INTERVAL

    scheduler.register('name_observation', NAME_SCAN_INTERVAL,
                       _admitted_task('name-observation', name_observation_task(config, stop_event=stop_event)),
                       startup_delay_sec=NAME_SCAN_STARTUP_DELAY)

    cadence = max(1.0, min(float(wake_sec), float(DEFAULT_POLL_INTERVAL_SEC)))
    t = threading.Thread(
        target=lambda: _run_scheduler(scheduler, stop_event=stop_event, cadence=cadence),
        name='daecore-scheduler', daemon=True,
    )
    t.start()
    return scheduler


def start_idle_model_unload(idle_seconds: float, *, stop_event):
    """Unload the models of a computer that runs them on its processor once nothing has used them for a while.

    An agent can stay connected all day, and its models would hold their memory all that time. The thread sleeps
    until they can be due, so it does not wake a quiet service.
    """
    if idle_seconds <= 0:
        return None

    def watch():
        wait = idle_seconds
        while not stop_event.wait(wait):
            wait = idle_seconds
            try:
                wait = _unload_models_when_unused(idle_seconds)
            except Exception as exc:  # noqa: BLE001 - models that stay loaded are looked at again
                _log.warning('daecore idle models: %s', exception_text.diagnostic_text(exc))

    thread = threading.Thread(target=watch, name='daecore-idle-models', daemon=True)
    thread.start()
    return thread


def _unload_models_when_unused(idle_seconds: float) -> float:
    """Unload them if they are due and return the seconds until the next look."""
    from daecore.daemon.quiescence import background_mutation_unit
    from daecore.inference.hardware import CPU_PROVIDER
    from daecore.inference.profile import active_profile
    from daecore.inference.sessions.model_worker import (
        cpu_models_unused_for,
        unload_unused_cpu_models,
    )

    unused = cpu_models_unused_for()
    if unused is not None and unused < idle_seconds:
        return idle_seconds - unused
    # On a GPU profile the CPU models only stand in for a failed device and are released when it works again.
    if unused is None or any(role.provider != CPU_PROVIDER for role in active_profile().profile.placements):
        return idle_seconds
    # Not admitted during maintenance, whose frozen reads need the models that are loaded.
    with background_mutation_unit('daemon-scheduler', trace_routine_lifecycle=False) as admitted:
        if admitted and unload_unused_cpu_models(idle_seconds):
            _log.info('daecore idle models: unloaded after %.0f minutes without use', unused / 60)
            return idle_seconds
    return min(_SHORTEST_WAKE_SEC, idle_seconds)


def _admitted_task(unit, callback):
    """Wrap a task so it runs only while background work is admitted, and stays due otherwise."""
    from daecore.daemon.quiescence import background_mutation_unit
    from daecore.daemon.scheduler import DEFERRED

    def run():
        with background_mutation_unit(unit) as admitted:
            return callback() if admitted else DEFERRED

    return run


def _report_cleanup(report) -> None:
    """Log what a cleanup kept or removed, and fail the task when the cleanup reported errors."""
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


def _collect_released_work(config) -> None:
    """The five-minute pass: retry releases, retire runtimes, reclaim database space in steps."""
    from daecore.artifact_cleanup import incremental_cleanup_owners
    from daecore.paths import home
    from daecore.storage.janitor import collect_released_work

    index_path = getattr(config, 'index_path', None)
    _report_cleanup(collect_released_work(
        home(), index_paths=(Path(index_path),) if index_path else (),
        owner_collections=incremental_cleanup_owners(home(), index_path=Path(index_path) if index_path else None),
    ))


def _reclaim_space(config) -> None:
    """The daily pass: bounded cleanup of recovery artifacts and managed-model cache data."""
    from daecore.artifact_cleanup import reclaim_space
    from daecore.paths import home

    index_path = getattr(config, 'index_path', None)
    _report_cleanup(reclaim_space(home(), index_path=Path(index_path) if index_path else None))


def _run_scheduler(scheduler, *, stop_event, cadence: float) -> None:
    """Replay due tasks until stopped, waking for the earliest due one."""
    def next_wait() -> float:
        # Wake in time for the earliest due task, such as a census follow-up,
        # but no more often than the floor while due work stays deferred.
        due_in = scheduler.seconds_until_due()
        return cadence if due_in is None else min(cadence, max(_SHORTEST_WAKE_SEC, due_in))

    while True:
        if stop_event is not None and stop_event.is_set():
            return
        try:
            _replay_scheduler_if_due(scheduler)
        except Exception as exc:  # noqa: BLE001 - retry reservation/publication failures on the next cadence
            _log.error('daecore scheduler: %s', exception_text.diagnostic_text(exc))
        if stop_event is not None:
            if stop_event.wait(next_wait()):
                return
        else:
            time.sleep(next_wait())


_DRIFT_MONITOR_INITIAL_DELAY_SEC = 8.0


def start_drift_monitor(
    config,
    *,
    cadence_sec: float = 300.0,
    stop_event=None,
):
    """Start the daemon-owned drift-surfacing thread.

    Keeps drift the boot pass detected (schema / embedder)
    visible on a slow cadence while the daemon runs; execution belongs to
    `daecore update` and the exact owner commands findings name. ALWAYS
    started — drift visibility is a core lifecycle guarantee, so it must not
    sit behind ``start_scheduler``'s enablement gate. Each pass is pure
    reads plus one diagnostic event; the thread dies with the process
    (see `daecore.daemon_process.convergence`).
    """
    import logging as _logging
    import threading as _threading
    import time as _time

    from daecore.daemon.quiescence import background_mutation_unit
    from daecore.daemon_process.convergence import run_convergence_pass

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
# After the first pass, each pass starts due checks until it has run this
# long: quick checks share a pass, and a slow probe takes one to itself, so
# the monitor neither falls behind nor bursts beside live requests.
ASSURANCE_MONITOR_PASS_BUDGET_SECONDS = 1.0
ASSURANCE_MONITOR_UNIT = "assurance-monitor"
_MANAGED_CHECKPOINT_POLL_SECONDS = 60.0
_MANAGED_CHECKPOINT_FAILURE_BASE_SECONDS = 60.0
_MANAGED_CHECKPOINT_FAILURE_CAP_SECONDS = 3600.0
# A gap between calls in a conversation can be shorter than a checkpoint.
# After detachment leave enough of the 30 s shutdown grace to get a turn.
_SESSION_QUIET_SECONDS = 60.0
_DETACHED_QUIET_SECONDS = 10.0
_CHECKPOINT_MAX_DEFERRAL_SECONDS = 300.0


@dataclass(slots=True)
class _ManagedCheckpointSchedule:
    """Rate-limit heavy checkpoint inspection and back off persistent faults."""

    normal_interval: float
    failure_base: float
    failure_cap: float
    _next_attempt: float = 0.0
    _failure_delay: float = 0.0
    _deferred_since: float | None = None

    def __post_init__(self) -> None:
        if self.normal_interval <= 0 or self.failure_base <= 0:
            raise ValueError("checkpoint schedule intervals must be positive")
        if self.failure_cap < self.failure_base:
            raise ValueError("checkpoint failure cap cannot be below its base")

    def due(self, now: float) -> bool:
        return now >= self._next_attempt

    def quiet_enough(self, now: float, demand: tuple[float, bool] | None) -> bool:
        """After a bounded wait accept the next idle gap, never an active call."""
        if self._deferred_since is None:
            self._deferred_since = now
        if demand is None:
            return False
        seconds, attached = demand
        minimum = _SESSION_QUIET_SECONDS if attached else _DETACHED_QUIET_SECONDS
        return seconds >= minimum or now - self._deferred_since >= _CHECKPOINT_MAX_DEFERRAL_SECONDS

    def record_success(self, now: float) -> None:
        self._deferred_since = None
        self._failure_delay = 0.0
        self._next_attempt = now + self.normal_interval

    def record_failure(self, now: float) -> None:
        self._deferred_since = None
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
        passes = _AssurancePasses(
            monitor=monitor,
            repair_engine=repair_engine,
            checkpoint_engine=checkpoint_engine,
            checkpoint_schedule=_ManagedCheckpointSchedule(
                normal_interval=_MANAGED_CHECKPOINT_POLL_SECONDS,
                failure_base=_MANAGED_CHECKPOINT_FAILURE_BASE_SECONDS,
                failure_cap=_MANAGED_CHECKPOINT_FAILURE_CAP_SECONDS,
            ),
            reap_scratch=reap_stale_checkpoint_scratch,
            meta_store=meta_store,
        )
        thread = threading.Thread(
            target=lambda: passes.run(stop_event=stop_event, poll_seconds=poll_seconds),
            name="daecore-assurance-monitor",
            daemon=True,
        )
        thread.start()
        return monitor
    except BaseException:  # close startup ownership before propagating failure or cancellation
        meta_store.close()
        raise


@dataclass(slots=True)
class _AssurancePasses:
    """The assurance monitor's worker: one admitted pass per poll, until stopped."""

    monitor: Any
    repair_engine: Any
    checkpoint_engine: Any
    checkpoint_schedule: _ManagedCheckpointSchedule
    reap_scratch: Callable[[], Any]
    meta_store: Any
    _initial_pass: bool = True

    def run(self, *, stop_event, poll_seconds: float) -> None:
        from daecore.daemon.quiescence import background_mutation_unit

        try:
            while stop_event is None or not stop_event.is_set():
                with background_mutation_unit(
                    ASSURANCE_MONITOR_UNIT,
                    trace_routine_lifecycle=False,
                ) as admitted:
                    if admitted:
                        self._one_pass()
                if stop_event is not None:
                    if stop_event.wait(poll_seconds):
                        return
                else:
                    time.sleep(poll_seconds)
        finally:
            self.meta_store.close()

    def _one_pass(self) -> None:
        if self._checkpoint_when_due_and_idle():
            self.monitor.record_event("canonical.changed")
        try:
            self.monitor.catch_up()
            self.monitor.reconcile_all_freshness()
            # Seed every missing/stale proof before startup can
            # claim readiness. Later passes are budgeted, so
            # model, store, and host probes do not form a
            # periodic CPU burst.
            self.monitor.run_due(
                budget_seconds=None if self._initial_pass else ASSURANCE_MONITOR_PASS_BUDGET_SECONDS,
            )
            self._initial_pass = False
            self.repair_engine.run_queued()
        except Exception as exc:  # noqa: BLE001 - monitor failures retry on the next poll
            _log.warning(
                "assurance monitor pass failed: %s",
                exception_text.diagnostic_text(exc),
            )

    def _checkpoint_when_due_and_idle(self) -> bool:
        """Make the managed checkpoint when one is due and nothing else is running; whether it changed anything."""
        checkpoint_now = time.monotonic()
        if not self.checkpoint_schedule.due(checkpoint_now):
            return False
        changed = False
        idle = False
        try:
            from daecore.daemon.attachments import get_registry
            from daecore.daemon.quiescence import get_quiescence_controller

            registry = get_registry()
            quiet = registry is None or self.checkpoint_schedule.quiet_enough(
                checkpoint_now, registry.request_quiet())
            active = get_quiescence_controller().snapshot().active_units
            idle = quiet and active == ((ASSURANCE_MONITOR_UNIT, 1),)
            if idle:
                changed = (
                    self.checkpoint_engine.maybe_create_managed(idle=True)
                    is not None
                )
        except Exception as exc:  # noqa: BLE001 - checkpoint failure records backoff and retries
            changed = bool(
                getattr(exc, "failure_recorded", False)
            )
            self.checkpoint_schedule.record_failure(checkpoint_now)
            _log.warning(
                "managed checkpoint pass failed: %s",
                exception_text.diagnostic_text(exc),
            )
        else:
            # A busy daemon did not attempt checkpoint work.
            # Keep the pass due so the first later idle poll
            # can act without reopening stores while busy.
            if idle:
                self.checkpoint_schedule.record_success(checkpoint_now)
        if idle:
            try:
                self.reap_scratch()
            except Exception as exc:  # noqa: BLE001 - scratch cleanup must not invalidate a completed checkpoint
                _log.warning(
                    "checkpoint scratch janitor failed: %s",
                    exception_text.diagnostic_text(exc),
                )
        return changed
