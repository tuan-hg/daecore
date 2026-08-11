"""Background service loops started by serve: the maintenance scheduler,
the package-convergence executor, and the archon reconciler loop."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from daecore import envconf
from daecore.security.keys import derive_project_key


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
      ``memory_decay``            — gated on ``maintenance.decay_enabled``
                                    (DEFAULT-OFF); calls ``apply_decay``.
      ``coactivation_synthesis``  — gated on ``maintenance.synthesis_enabled``
                                    (DEFAULT-OFF); calls
                                    ``synthesize_coactivations``.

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
    _decay_enabled = getattr(_maint, 'decay_enabled', False)
    _synthesis_enabled = getattr(_maint, 'synthesis_enabled', False)
    _interval_sec = getattr(_maint, 'interval_sec', 86400)

    # Nothing to do — return None, no thread started.
    if not (_release_checks_enabled or _decay_enabled or _synthesis_enabled):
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

    if _decay_enabled:
        def _decay_task():
            from daecore.memory.decay import apply_decay
            from daecore.memory.store import MemoryStore
            try:
                store = MemoryStore(config)
                result = apply_decay(store, apply=True)
                _log.info(
                    "daecore maintenance [memory_decay]: checked=%d decayed=%d applied=%s",
                    result['checked'], result['decayed'], result['applied'],
                )
            except Exception as exc:
                _log.error(
                    "daecore maintenance [memory_decay]: failed — %s: %s",
                    type(exc).__name__, exc,
                )
                raise

        scheduler.register(
            'memory_decay',
            float(_interval_sec),
            _admitted_task('memory-decay', _decay_task),
        )

    if not envconf.get('DAECORE_ARTIFACT_PRUNE_DISABLED'):
        def _prune_task():
            from daecore.paths import home
            from daecore.storage.janitor import execute_prune, plan_prune
            try:
                report = execute_prune(plan_prune(home()))
                if report['deleted'] or report['skipped']:
                    _log.info(
                        "daecore maintenance [artifact_prune]: deleted=%d "
                        "skipped=%d bytes=%d",
                        report['deleted'], report['skipped'],
                        report['bytes_reclaimed'],
                    )
            except Exception as exc:
                _log.error(
                    "daecore maintenance [artifact_prune]: failed — %s: %s",
                    type(exc).__name__, exc,
                )
                raise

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
    decay/synthesis, so it must not sit behind ``_start_scheduler``'s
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


RECONCILER_LOOP_DEFAULT_CADENCE_SEC: float = 60.0
"""How often the reconciler loop runs ``evaluate_all()``.

Sixty seconds is the contract: every reconciler evaluates at least
once per minute under steady state. Tests override via the
``cadence_sec`` parameter; operators override via the
``DAECORE_RECONCILER_CADENCE_SEC`` env var.
"""

RECONCILER_STATE_SNAPSHOT_FILENAME: str = 'reconciler_state.json'
"""Per-iteration snapshot file written under ``<home>/.archon/``.

``daecore report inspect reconcilers`` reads this file to surface the live
state of every registered reconciler without crossing a process
boundary. The file is rewritten atomically each iteration.
"""


def _write_reconciler_snapshot(home, registry):
    """Write the latest state of every registered reconciler to a JSON file.

    Best-effort: write failures are logged once but do not interrupt the
    loop. The file is the operator-facing read surface for ``daecore
    inspect reconcilers``; staleness of the file (mtime gap) is itself
    operator-observable.
    """
    from datetime import UTC, datetime
    archon_dir = Path(home) / '.archon'
    try:
        archon_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return
    snapshot = {
        'snapshot_at': datetime.now(UTC).isoformat().replace('+00:00', 'Z'),
        'reconcilers': {},
    }
    # The registry tracks evaluations in append-order; pick the latest
    # per reconciler_id so the snapshot reflects current state, not
    # history.
    latest_by_id: dict[str, Any] = {}
    for evaluation in registry.recent_evaluations():
        latest_by_id[evaluation.reconciler_id] = evaluation
    # Include all registered reconcilers so the snapshot lists known
    # reconcilers with no evaluation yet as ``state: PENDING``.
    for reconciler in registry.all():
        rid = reconciler.reconciler_id
        evaluation = latest_by_id.get(rid)
        if evaluation is None:
            snapshot['reconcilers'][rid] = {
                'state': 'PENDING',
                'catalog_categories': list(reconciler.catalog_categories),
                'cadence': str(reconciler.cadence.value),
                'evaluated_at': None,
                'correlation_id': None,
                'detail': 'no evaluation yet',
                'drift_evidence': None,
            }
            continue
        snapshot['reconcilers'][rid] = {
            'state': evaluation.state.value,
            'catalog_categories': list(evaluation.catalog_categories),
            'cadence': str(reconciler.cadence.value),
            'evaluated_at': evaluation.timestamp.isoformat().replace('+00:00', 'Z'),
            'correlation_id': evaluation.correlation_id,
            'detail': evaluation.detail,
            'drift_evidence': evaluation.drift_evidence,
        }
    target = archon_dir / RECONCILER_STATE_SNAPSHOT_FILENAME
    tmp = target.with_suffix('.tmp')
    try:
        tmp.write_text(json.dumps(snapshot, indent=2, sort_keys=True), encoding='utf-8')
        tmp.replace(target)
    except OSError:
        pass


def _drain_archon_bus_if_pending(bus) -> int:
    """Drain queued Archon events without tracing empty one-second polls."""
    if bus.pending_count <= 0:
        return 0

    from daecore.daemon.maintenance.quiescence import background_mutation_unit

    with background_mutation_unit("archon-bus-drain") as admitted:
        return bus.drain() if admitted else 0


def _start_reconciler_loop(
    *,
    home,
    master_key,
    cadence_sec: float | None = None,
    stop_event=None,
    snapshot_each_iteration: bool = True,
):
    """Spawn the periodic reconciler-evaluation thread.

    Builds the default registry and dispatches ``evaluate_all()`` every
    ``cadence_sec``. When ``master_key`` is supplied, attaches the
    ``BreachWatcher`` + ``meta_store`` + every per-project backend to
    :class:`ChainIntegrityReconciler` so chain breaks detected by the
    loop persist the breach sentinel (the recall gate reads it).

    Returns the registry on success, ``None`` if startup failed. The
    returned registry is also stashed on the daemon-side server module
    (``daecore.server._reconciler_registry``) so in-process inspection
    works for tests; out-of-process operators read the snapshot file
    written each iteration.

    Failure modes:
      - encryption opted out (master_key is None): registry runs but
        chain integrity reconciler operates without storage attachments
        (still surfaces process-level signals like crash-mid-evaluation).
      - meta.enc / project store open fails: attach is best-effort; the
        loop runs without storage, retries opportunistically on next
        iteration.
      - evaluate_all() raises: caught per-iteration; loop continues.
    """
    import threading as _threading
    import time as _time

    import daecore.cli.daemon_commands as _pkg
    from daecore.archon.breach import BreachWatcher
    from daecore.archon.bus import ArchonBus
    from daecore.archon.reconcilers import (
        ChainIntegrityReconciler,
        build_default_registry,
        subscribe_reconciler_audit,
    )

    home = Path(home)
    cadence = float(cadence_sec) if cadence_sec is not None else _resolve_reconciler_cadence()

    # Bus drives reconciler-state event flow + decision-audit
    # subscription. Without the Bus the reconcilers run but no
    # subscriber sees their evaluations and no decision audit is
    # wired, the documented audit guarantees are not exercised.
    bus = ArchonBus()

    registry = build_default_registry(bus=bus)

    # Attach storage + breach watcher to ChainIntegrityReconciler when
    # encryption-at-rest is enabled. Without these attachments the
    # reconciler runs but cannot detect chain breaks — the loop still
    # exercises the framework, but its breach-detection contract is
    # only fulfilled when storage is reachable.
    chain_reconciler = None
    for reconciler in registry.all():
        if isinstance(reconciler, ChainIntegrityReconciler):
            chain_reconciler = reconciler
            break
    meta_store_ref = None
    decision_audit_subscribed = False

    def _subscribe_decision_audit_once(meta_store) -> None:
        nonlocal decision_audit_subscribed
        if decision_audit_subscribed or meta_store is None:
            return
        try:
            from daecore.archon.decisions import DecisionLog, subscribe_decision_audit
            decision_log = DecisionLog(meta_store)
            subscribe_decision_audit(bus, decision_log)
            decision_audit_subscribed = True
        except Exception:
            # Bus stays attached even if audit-log construction fails;
            # later storage-retry iterations can try again.
            pass

    if chain_reconciler is not None:
        chain_reconciler.attach_breach_watcher(BreachWatcher(home))
        if master_key is not None:
            meta_store_ref = _pkg._attach_chain_storage(
                chain_reconciler, home=home, master_key=master_key
            )

    # Wire the decision-audit subscriber when the meta-store is
    # reachable. Subscribed before the drain thread starts so events
    # published during startup land in the audit log.
    recent_reconciler_evaluations: list = []
    _subscribe_decision_audit_once(meta_store_ref)

    # In-process reconciler-state sink. Bounded to recent N for
    # `daecore status --live` and tests; durable audit of state
    # transitions lives in the DecisionLog above when transitions
    # publish DECISION events.
    _MAX_RECENT_EVALUATIONS = 256

    def _record_recent(evaluation):
        recent_reconciler_evaluations.append(evaluation)
        # Bound the buffer so a long-running daemon doesn't grow it
        # without bound; oldest first.
        while len(recent_reconciler_evaluations) > _MAX_RECENT_EVALUATIONS:
            recent_reconciler_evaluations.pop(0)

    subscribe_reconciler_audit(bus, _record_recent)

    # Persisted Doctor-finding lifecycle has not shipped, so do not attach an
    # empty supplier: that would turn absence of evidence into false-green
    # IN_SYNC. The reconciler honestly remains NOT_OBSERVING until the durable
    # supplier exists. Its peer-state feed is still populated so that evidence
    # is ready when the lifecycle side is implemented: forward every
    # RECONCILER_STATE event into
    #      record_reconciler_state, EXCEPT the DoctorSignalReconciler's own
    #      events — feeding its own state back would let the state-drift loop
    #      diverge against itself.
    from daecore.archon.reconcilers.doctor_signal import DoctorSignalReconciler
    doctor_signal_reconciler = None
    for _reconciler in registry.all():
        if isinstance(_reconciler, DoctorSignalReconciler):
            doctor_signal_reconciler = _reconciler
            break
    if doctor_signal_reconciler is not None:
        def _feed_peer_state(evaluation):
            rid = getattr(evaluation, 'reconciler_id', None)
            if not rid or rid == DoctorSignalReconciler.reconciler_id:
                return
            doctor_signal_reconciler.record_reconciler_state(rid, evaluation.state)

        subscribe_reconciler_audit(bus, _feed_peer_state)

    # Wire the two wrapper reconcilers to their live evidence sources so they
    # observe for real instead of self-reporting NOT_OBSERVING forever:
    #   * EncryptionReconciler — the encrypted-store doctor battery (the
    #     F-encstore failure modes; breach/external/drift classification).
    #   * EventSchemaReconciler — the SemConv event-log verifier report.
    # Both suppliers are TTL-cached: the loop evaluates every cadence tick
    # (~60s), but the underlying probes — an encrypted-DB page read and a
    # full event-log lint — are too heavy to rerun each tick. Five minutes
    # bounds the worst-case detection lag while keeping an idle daemon cheap.
    _SUPPLIER_TTL_SEC = 300.0

    def _ttl_cached(fn):
        state: dict = {'at': None, 'value': None}

        def wrapped():
            now = _time.monotonic()
            if state['at'] is None or (now - state['at']) > _SUPPLIER_TTL_SEC:
                state['value'] = fn()
                state['at'] = now
            return state['value']

        return wrapped

    def _ecs_findings():
        # Late import: the battery pulls security/keystore modules, which
        # must not load unless the loop actually evaluates. Each check
        # resolves the effective home itself (config=None) and never mints key
        # material.
        from daecore.doctor.checks.encryption import (
            _check_keychain_unreachable_at_startup,
            _check_machine_derived_tier_refused,
            _check_page_checksum_mismatch,
            _check_project_key_decrypt_fail,
            _check_tpm_unavailable_after_opt_in,
        )
        battery = (
            lambda: _check_keychain_unreachable_at_startup(None),
            lambda: _check_project_key_decrypt_fail(None),
            _check_page_checksum_mismatch,
            _check_tpm_unavailable_after_opt_in,
            lambda: _check_machine_derived_tier_refused(None),
        )
        findings = []
        for probe in battery:
            try:
                finding = probe()
            except Exception:  # noqa: BLE001 — one broken probe must not blind the rest
                continue
            # FAIL included: page-checksum breaches, the machine-derived-tier
            # refusal, and the broken-content keystore findings all emit FAIL,
            # and EncryptionReconciler routes them (breach / external / drift)
            # — a WARN-only feed would blind it to exactly the loud cases.
            if getattr(finding, 'status', None) in ('ACTIVATION', 'WARN', 'FAIL'):
                findings.append(finding)
        return findings

    def _event_schema_report():
        from daecore.observability.semconv import verify_event_logs
        return verify_event_logs(home)

    from daecore.archon.reconcilers import (
        EncryptionReconciler,
        EventSchemaReconciler,
    )
    for _wrapper in registry.all():
        if isinstance(_wrapper, EncryptionReconciler):
            _wrapper.set_supplier(_ttl_cached(_ecs_findings))
        elif isinstance(_wrapper, EventSchemaReconciler):
            _wrapper.set_supplier(_ttl_cached(_event_schema_report))

    # Stash the registry + bus + recent-evaluations buffer where the
    # in-process inspect helpers can read them. Cross-process operators
    # get the snapshot file written by the loop.
    try:
        from daecore import server as _server
        _server._reconciler_registry = registry
        _server._archon_bus = bus
        _server._recent_reconciler_evaluations = recent_reconciler_evaluations
    except Exception:
        pass

    def _loop():
        nonlocal meta_store_ref
        from daecore.daemon.maintenance.quiescence import background_mutation_unit

        while True:
            if stop_event is not None and stop_event.is_set():
                return
            with background_mutation_unit("archon-reconcilers") as admitted:
                if admitted:
                    try:
                        if chain_reconciler is not None and master_key is not None:
                            refreshed_meta = _pkg._attach_chain_storage(
                                chain_reconciler, home=home, master_key=master_key,
                            )
                            if refreshed_meta is not None and meta_store_ref is None:
                                meta_store_ref = refreshed_meta
                            _subscribe_decision_audit_once(meta_store_ref)
                        registry.evaluate_all()
                    except Exception:
                        # Per-iteration exception never kills the loop.
                        pass
                if admitted and snapshot_each_iteration:
                    try:
                        _write_reconciler_snapshot(home, registry)
                    except Exception:
                        pass
            for _ in range(max(1, int(cadence * 10))):
                if stop_event is not None and stop_event.is_set():
                    return
                _time.sleep(0.1)

    def _drain_loop():
        """Drive Bus drain so subscribers receive published events.

        Without a drain thread the routine deque grows to maxlen and
        the uncapped critical lane grows unbounded — a slow memory
        leak proportional to reconciler-cycle BREACH_SIGNAL emissions.
        Drain cadence is shorter than the reconciler cadence so events
        flow within ~1s of publish on a healthy daemon.
        """
        drain_interval = 1.0
        while True:
            if stop_event is not None and stop_event.is_set():
                return
            try:
                _drain_archon_bus_if_pending(bus)
            except Exception:
                # Subscriber crashes are absorbed inside drain itself
                # (per ArchonBus.drain contract); a thrown exception
                # here would only come from Bus-internal corruption.
                pass
            _time.sleep(drain_interval)

    t = _threading.Thread(target=_loop, name='daecore-reconcilers', daemon=True)
    t.start()
    drain_t = _threading.Thread(target=_drain_loop, name='daecore-bus-drain', daemon=True)
    drain_t.start()
    return registry


def _resolve_reconciler_cadence() -> float:
    """Read ``DAECORE_RECONCILER_CADENCE_SEC`` env override or default."""
    import os as _os
    raw = _os.environ.get('DAECORE_RECONCILER_CADENCE_SEC')
    if not raw:
        return RECONCILER_LOOP_DEFAULT_CADENCE_SEC
    try:
        return max(1.0, float(raw))
    except (TypeError, ValueError):
        return RECONCILER_LOOP_DEFAULT_CADENCE_SEC


def _attach_chain_storage(chain_reconciler, *, home: Path, master_key: bytes):
    """Best-effort attach meta_store + per-project backends.

    Per-store failures are isolated: one corrupt project store does not
    prevent the others from attaching, and a missing ``meta.enc`` simply
    skips the global attachment. The reconciler is robust to None
    attachments (treats them as "nothing to validate").

    Returns the opened meta-store handle (or ``None`` when meta.enc is
    not reachable). The daemon uses this handle to wire the
    ``subscribe_decision_audit`` subscriber so DECISION events on the
    Bus land in the audit log.
    """
    meta = None
    try:
        from daecore.storage.meta_store import open_meta_store
        meta = getattr(chain_reconciler, '_meta', None)
        if meta is None and (home / 'meta.enc').exists():
            meta = open_meta_store(home, master_key)
            chain_reconciler.attach_meta(meta)
    except Exception:
        # meta.enc unreachable — chain reconciler runs with no global
        # attachment; next iteration retries.
        return None
    try:
        from daecore.memory.sqlcipher_backend import SqlcipherBackend
        projects_root = home / 'projects'
        if not projects_root.is_dir():
            return meta
        for project_dir in sorted(projects_root.iterdir()):
            if not project_dir.is_dir():
                continue
            store_enc = project_dir / 'store.enc'
            if not store_enc.is_file():
                continue
            project_id = project_dir.name
            try:
                if project_id in getattr(chain_reconciler, '_projects', {}):
                    continue
                project_key = derive_project_key(master_key, project_id)
                backend = SqlcipherBackend(project_dir, project_key)
                chain_reconciler.attach_project_backend(project_id, backend)
            except Exception:
                # Per-project attach failure does not block other
                # projects from attaching.
                continue
    except Exception:
        # Projects-root traversal failure: skip per-project attaches.
        return meta
    return meta
