"""The classifier install/remove transition and its startup convergence.

The managed choice is published only after a successful install probe, or
before a removal purge. That negative choice fences every old label writer;
an interrupted removal is completed before serving the absent contract.
"""
from __future__ import annotations

import sys
import time
from contextlib import closing
from pathlib import Path

from daecore import exception_text, exit_codes, term
from daecore.classifier import installation


def label_count(config) -> int:
    from daecore.memory.store import MemoryStore, StoreNotProvisionedError

    try:
        store = MemoryStore(config, create=False, recovery_ro=True)
    except StoreNotProvisionedError:
        return 0
    with closing(store):
        return store.database.facet_label_count()


def reconcile_absence(config):
    """Purge active derived data; finish any removal interrupted after its choice was recorded.

    The purge must finish before the absent contract serves. Model files need
    not: cleanup that fails stays pending and comes back in the returned report.
    """
    from daecore.inference.model.cache import (
        CacheCollectionReport,
        collect_model_cache,
        release_runtime_bundle_family,
    )
    from daecore.inference.roles.classifier_artifacts import CLASSIFIER_BUNDLE
    from daecore.memory.store import MemoryStore, StoreNotProvisionedError

    state = installation.read_installation()
    if state.installed:
        return 0, None
    removed = 0
    try:
        store = MemoryStore(config, create=False)
    except StoreNotProvisionedError:
        store = None
    if store is not None:
        with closing(store):
            removed = store.purge_facet_labels()
    cache = None
    if state.cleanup_pending:
        from daecore.daemon.runtime import lease_runtime_targets

        try:
            family = CLASSIFIER_BUNDLE.managed_bundle().bundle
            release_runtime_bundle_family(family)
            cache = collect_model_cache(runtime_targets=lease_runtime_targets, grace_seconds=0,
                                        only_bundles=frozenset({family}))
        except Exception as exc:  # noqa: BLE001 - leftover model files must not stop a service that no longer uses them
            cache = CacheCollectionReport(errors=(exception_text.reason(exc),))
        if not cache.errors:
            installation.complete_cleanup(state.generation)
    return removed, cache


def _report_labeling_pause(snapshot) -> int:
    reason = snapshot.get('health_error')
    if reason or snapshot.get('starting'):
        detail = f'Daecore health check failed ({reason})' if reason else 'Daecore is starting'
        term.step('warn', 'Labeling progress could not be verified', detail=detail,
                  fix='daecore status', stream=sys.stderr)
    else:
        term.step('warn', 'Labeling paused', detail='Daecore is not running',
                  fix='daecore restart', stream=sys.stderr)
    return exit_codes.PARTIAL


def wait_for_labels(config) -> int:
    """Observe the daemon's committed progress; interrupting this observer leaves labeling running."""
    from daecore.daemon.labeler import Labeler, LabelingDeferred, LabelingUnavailable
    from daecore.daemon.spawning import spawn_timeout
    from daecore.daemon.status import build_snapshot
    from daecore.memory.store import MemoryStore

    try:
        with closing(MemoryStore(config, create=False, recovery_ro=True)) as store:
            counter = Labeler(config, None, store.database)
            previous = None
            snapshot = None
            deadline = None
            while True:
                try:
                    owed = counter.owed(defer_on_index_contention=True)
                except LabelingDeferred:
                    pass  # The generation lease is busy. Keep polling while the daemon is alive.
                else:
                    if owed.inputs == 0:
                        term.summary('Classifier installed; all current text is labeled', stream=sys.stdout)
                        return exit_codes.OK
                    if owed.inputs is None or not owed.due:
                        term.step('warn', 'Labeling remains incomplete',
                                  detail='documents could not be counted' if owed.inputs is None
                                  else f'{owed.inputs} texts are waiting to retry', stream=sys.stdout)
                        return exit_codes.PARTIAL
                    if owed.inputs != previous:
                        term.step('info', 'Labeling in the background',
                                  detail=f'{owed.inputs} texts remain', stream=sys.stdout)
                        if previous is not None and owed.inputs < previous:
                            deadline = None
                        previous = owed.inputs
                # Count committed work after every probe. A cold daemon gets
                # its startup window while neither health nor the count advances.
                if snapshot is not None:
                    delay = 1.0
                    if snapshot.get('alive'):
                        deadline = None
                    else:
                        reason = snapshot.get('health_error')
                        awaiting_proof = reason == 'daemon_credential_unproven' or (not reason and snapshot.get('starting'))
                        if not awaiting_proof:
                            return _report_labeling_pause(snapshot)
                        now = time.monotonic()
                        if deadline is None:
                            deadline = now + spawn_timeout()
                        delay = min(delay, deadline - now)
                        if delay <= 0:
                            return _report_labeling_pause(snapshot)
                    time.sleep(delay)
                snapshot = build_snapshot()
    except KeyboardInterrupt:
        term.cancelled('labeling continues in the background', stream=sys.stderr)
        return exit_codes.INTERRUPTED
    except LabelingUnavailable as exc:
        term.step('warn', 'Labeling unavailable', detail=str(exc), stream=sys.stderr)
        return exit_codes.PARTIAL


def configure_classifier(action: str, *, assume_yes: bool = False) -> int:
    """Run under update's existing lock and operation authority."""
    from daecore import envconf
    from daecore.approval import approve_binary
    from daecore.config import load_daemon_config
    from daecore.daemon.activation import request_daemon_stop
    from daecore.daemon.runtime import current_target
    from daecore.daemon.runtime_switch import restart_runtime_daemon
    from daecore.daemon.status import build_snapshot
    from daecore.enablement import is_disabled
    from daecore.inference.model_preparation import prepare_classifier
    from daecore.lifecycle_gate import LifecycleMode, acquire_lifecycle_lease
    from daecore.package_install import runtime_executable

    if action not in {'install', 'remove'}:
        raise ValueError('classifier action must be install or remove')
    config = load_daemon_config()
    if action == 'remove':
        count = label_count(config)
        decision = approve_binary(
            prompt=f'Remove the classifier and {count} derived labels? Saved text and backups stay unchanged.',
            assume_yes=assume_yes, dry_run=False, stream=sys.stderr,
        )
        if not decision.approved:
            return exit_codes.USAGE
    attempt = acquire_lifecycle_lease(
        LifecycleMode.MAINTENANCE, operation='classifier installation',
        timeout_sec=float(envconf.get('DAECORE_LAUNCHER_SPAWN_BUDGET_SEC')),
    )
    if attempt.lease is None:
        term.step('fail', 'Classifier change could not start', detail=attempt.decision.reason, stream=sys.stderr)
        return exit_codes.FAILED
    running = changed = False
    rc = exit_codes.FAILED
    try:
        # A stop may raise after the process exited. Remember whether this
        # command must restore the service before attempting that boundary.
        running = bool(build_snapshot().get('alive'))
        running = request_daemon_stop() or running
        if action == 'install':
            reconcile_absence(config)
            term.step('info', 'Preparing the classifier', detail='downloading, verifying and probing', stream=sys.stdout)
            prepare_classifier()
            installation.publish_installation(True)
        else:
            installation.publish_installation(False, cleanup_pending=True)
            removed, cache = reconcile_absence(config)
            term.step('ok', 'Classifier removed', detail=f'{removed} derived labels removed', stream=sys.stdout)
            if cache is not None:
                term.step('info', 'Model files', detail=f'{term.format_bytes(cache.bytes_removed)} addressed bytes removed',
                          stream=sys.stdout)
                for reason in (*cache.blockers, *cache.errors):
                    term.step('warn', 'Model files retained', detail=reason, stream=sys.stdout)
                if cache.errors:
                    rc = exit_codes.PARTIAL
        changed = True
        if rc != exit_codes.PARTIAL:
            rc = exit_codes.OK
    except Exception as exc:  # noqa: BLE001 -- the command reports the failed transition and retains its durable choice
        term.step('fail', 'Classifier change incomplete', detail=str(exc), stream=sys.stderr)
    finally:
        attempt.lease.release()
        if (running or changed) and not is_disabled(scope='user'):
            target = current_target() or Path(sys.prefix)
            if not restart_runtime_daemon(str(runtime_executable(target, 'daecore'))):
                term.step('fail', 'Restarting Daecore', fix='daecore restart', stream=sys.stderr)
                rc = exit_codes.FAILED
    if action == 'install' and rc == exit_codes.OK:
        if is_disabled(scope='user'):
            term.step('info', 'Classifier installed', detail='labeling starts when Daecore next starts', stream=sys.stdout)
        else:
            return wait_for_labels(config)
    return rc


__all__ = ['configure_classifier', 'label_count', 'reconcile_absence', 'wait_for_labels']
