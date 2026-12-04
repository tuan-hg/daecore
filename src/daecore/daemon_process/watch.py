"""What runs beside the daemon process: the heartbeat and the one-second watcher that stops it when its
listener fails or its lifecycle is fenced."""
from __future__ import annotations

import logging
from pathlib import Path

from daecore.daemon_process import stop
from daecore.exception_text import type_name


def default_last_seen_path():
    """Heartbeat file: $DAECORE_HOME/daemon.last_seen or ~/.daecore/daemon.last_seen."""
    from daecore.paths import home
    return home() / 'daemon.last_seen'


def effective_config_identity():
    """Config identity for the daemon pidfile + singleton-attach check.

    The singleton belongs to one installation home, not to one revision or
    registry state. Always naming the authority path keeps the identity stable
    across valid edits and the first absorb while still distinguishing two
    installations that contend for the same port.
    """
    from daecore.config import authority_config_path

    return str(authority_config_path())


def start_heartbeat(last_seen_path: Path, cadence_sec: int = 60, stop_event=None) -> None:
    """Spawn a daemon thread that writes wall-clock time to last_seen_path every cadence_sec.

    The file contains a single float (seconds since epoch) written atomically
    via rename. Downstream tooling computes offline duration as
    `time.time() - float(last_seen_path.read_text())`.
    """
    import threading as _threading
    import time as _time

    def _beat():
        while True:
            if stop_event is not None and stop_event.is_set():
                break
            try:
                # Full-suffix staging (daemon.last_seen.tmp) so this writer
                # can never share a staging file with the pidfile's.
                tmp = last_seen_path.with_suffix(last_seen_path.suffix + '.tmp')
                tmp.write_text(str(_time.time()), encoding='utf-8')
                tmp.replace(last_seen_path)
            except OSError:
                pass
            for _ in range(cadence_sec * 10):
                if stop_event is not None and stop_event.is_set():
                    return
                _time.sleep(0.1)

    t = _threading.Thread(target=_beat, name='daecore-heartbeat', daemon=True)
    t.start()


_OBSERVER_UNSTARTED = object()


class _WatcherObservation:
    """Retry each watcher independently and report the first failure until it recovers."""

    def __init__(self, serving, baseline_doc):
        self.serving = serving
        self.baseline_doc = baseline_doc
        self._observer = _OBSERVER_UNSTARTED
        self._failed: set[str] = set()

    def _reconcile_corpus(self):
        dispatch = None if self._observer is _OBSERVER_UNSTARTED or self._observer is None else self._observer.dispatch_scope
        self.serving.watchers.reconcile_corpus(on_available=dispatch)

    def _reconcile_native(self):
        self.serving.watchers.reconcile_native_coverage()

    def _observe_config(self):
        if self._observer is _OBSERVER_UNSTARTED:
            from daecore.server.config_observer import start_config_observer

            self._observer = start_config_observer(serving=self.serving, baseline_doc=self.baseline_doc)
        if self._observer is not None:
            self._observer.poll()

    def poll(self):
        for name, observe in (('corpus', self._reconcile_corpus), ('native sources', self._reconcile_native),
                              ('configuration', self._observe_config)):
            try:
                observe()
            except Exception as exc:  # noqa: BLE001 - the failed observation remains owed next tick
                if name not in self._failed:
                    logging.getLogger(__name__).warning('Could not observe %s (%s). Will retry.', name, type_name(exc))
                    self._failed.add(name)
            else:
                self._failed.discard(name)


def start_lifecycle_watcher(pidfile, *, listener_failed, baseline_doc=None):
    """Observe the durable user sentinel for the lifetime of the daemon."""
    import threading as _threading

    from daecore.server.lifecycle import get_context
    from daecore.server.work import ServingClosed

    serving = get_context()
    stop_event = _threading.Event()
    observation = _WatcherObservation(serving, baseline_doc)

    def _watch() -> None:
        while not stop_event.is_set():
            if listener_failed.is_set():

                if stop.drain_and_exit(pidfile, reason='listener failed'):
                    return
                # Admitted work still owns a safe shutdown boundary. Keep the
                # failure latched and retry through the existing drain path.
                stop_event.wait(1.0)
                continue
            if stop.shutdown_daemon_if_lifecycle_fenced(pidfile):
                return
            try:
                with serving.request():
                    # Publish completed root probes and poll the stable-save
                    # observer. The boot path owns the runtime-config stamp.
                    observation.poll()
            except ServingClosed:
                return
            stop_event.wait(1.0)

    _threading.Thread(
        target=_watch,
        name='daecore-lifecycle-watcher',
        daemon=True,
    ).start()
    return stop_event
