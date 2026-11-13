"""What runs beside the daemon process: the heartbeat and the one-second watcher that stops it when its
listener fails or its lifecycle is fenced."""
from __future__ import annotations

from pathlib import Path

from daecore.daemon_process import stop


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


class _ConfigurationObservation:
    """Retry failed construction while retaining a successfully disabled observer."""

    def __init__(self, serving, baseline_doc):
        self.serving = serving
        self.baseline_doc = baseline_doc
        self._observer = _OBSERVER_UNSTARTED

    @property
    def dispatch_scope(self):
        if self._observer is _OBSERVER_UNSTARTED or self._observer is None:
            return None
        return self._observer.dispatch_scope

    def poll(self):
        if self._observer is _OBSERVER_UNSTARTED:
            try:
                from daecore.server.config_observer import start_config_observer

                self._observer = start_config_observer(serving=self.serving, baseline_doc=self.baseline_doc)
            except Exception:  # noqa: BLE001 - failed construction remains owed next tick
                return
        if self._observer is None:
            return
        try:
            self._observer.poll()
        except Exception:  # noqa: BLE001 - retain the stable-save baseline after a failed poll
            pass


def start_lifecycle_watcher(pidfile, *, listener_failed, baseline_doc=None):
    """Observe the durable user sentinel for the lifetime of the daemon."""
    import threading as _threading

    from daecore.server.lifecycle import get_context
    from daecore.server.work import ServingClosed

    serving = get_context()
    stop_event = _threading.Event()
    observation = _ConfigurationObservation(serving, baseline_doc)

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
                    # Root probes run in bounded helper processes, independent of
                    # automatic sync. This tick only publishes completed samples
                    # and dispatches work; it never visits workspace filesystems.
                    try:
                        watcher = serving.watchers
                        watcher.reconcile_corpus(
                            on_available=observation.dispatch_scope,
                        )
                        watcher.reconcile_native_coverage()
                    except Exception:  # noqa: BLE001 - reconciliation must not kill the poller
                        pass
                    # The configuration authority rides the same one-second tick:
                    # stable saves classify and reconcile, invalid saves pause,
                    # absence restores from the recovery copy. A failed construction
                    # retries on the next tick, while a poll failure keeps the observer
                    # (and its stable-save baseline) alive. The boot path alone owns
                    # the runtime-config stamp.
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
