"""One daemon process from startup to exit: start and publish it, watch beside it, stop it.

`daecore.daemon.serve` decides whether this process may become the daemon.
From there this module owns it: the startup checks, the master key, the
listener and the pidfile that publishes it; the heartbeat and the one-second
watcher that run beside it; and the one shutdown routine every planned stop
goes through. It is the daemon package's one place that reaches into the
serving side, which it does from inside functions.
"""
from __future__ import annotations

import sys
from pathlib import Path

import daecore
from daecore import config as configuration
from daecore import exit_codes, term
from daecore.daemon import services
from daecore.daemon.identity import runtime_fingerprint
from daecore.relay_support.diagnostics import stderr_note
from daecore.relay_support.spawn_tracking import relinquish_spawn_outcome
from daecore.security import key_material
from daecore.security.key_material import validate_master
from daecore.storage.database import read_virtualization_ack
from daecore.term import diagnostic_text


def daemon_note(status: str, label: str, *, detail=None) -> None:
    """Daemon diagnostics are best-effort notes, never terminal command results.
    Each starts with the mark a command step shows for its status."""
    text = f'{label}: {detail}' if detail else label
    stderr_note(f'{term.status_mark(status, sys.stderr)} {text}', bounded=True)


def _invalid_boolean_environment() -> str | None:
    """The first boolean variable this process cannot read, as its refusal."""
    from daecore import envconf
    from daecore.testing.launch import admitted

    for name, spec in envconf.REGISTRY.items():
        if spec.type_ is bool and (spec.category is not envconf.EnvCategory.TEST or admitted()):
            try:
                envconf.get(name)
            except envconf.EnvironmentValueError as exc:
                return str(exc)
    return None


def _ensure_daemon_store_filesystems(_config) -> None:
    """Guard the installation home before daemon store use."""
    from daecore.paths import home
    from daecore.storage.database import ensure_active_store_fs

    ack_present = read_virtualization_ack() is not None
    ensure_active_store_fs(home(), ack_present=ack_present)


def _start_noncritical_daemon_services(
    *,
    config,
    master_key,
    stop_event,
) -> None:
    """Construct daemon housekeeping only after the listener is published.

    Scheduler replay and assurance assembly can touch disk and model-cache
    state. They are useful background services, not prerequisites for health,
    attachment, or recall readiness, so none may delay the demand-start bind.
    """

    if stop_event.is_set():
        return
    try:
        services.start_scheduler(config=config, stop_event=stop_event)
    except Exception as exc:  # noqa: BLE001 — background tasks fail independently
        daemon_note(
            'warn', 'scheduler startup skipped', detail=str(exc),
        )

    if stop_event.is_set():
        return
    try:
        from daecore.assurance.access import resolve_assurance_home

        services.start_assurance_monitor(
            home=resolve_assurance_home(config_override=config),
            master_key=master_key,
            config=config,
            stop_event=stop_event,
        )
    except Exception as exc:  # noqa: BLE001 — background tasks fail independently
        daemon_note(
            'warn', 'assurance monitor startup skipped',
            detail=str(exc),
        )

    if stop_event.is_set():
        return
    try:
        services.start_drift_monitor(
            config,
            stop_event=stop_event,
        )
    except Exception as exc:  # noqa: BLE001 — background tasks fail independently
        daemon_note(
            'warn', 'convergence executor startup skipped',
            detail=str(exc),
        )


def _launch_noncritical_daemon_services(**kwargs):
    """Launch post-bind services without adding work to the listener path."""
    import threading

    thread = threading.Thread(
        target=_start_noncritical_daemon_services,
        kwargs=kwargs,
        name='daecore-services-start',
        daemon=True,
    )
    thread.start()
    return thread


class DaemonStartup:
    """Own one process startup, publication worker and transport cleanup.

    ServingContext still owns models, stores and request workers. This owner
    keeps process admission, credential publication and their stop signals together.
    """

    def __init__(self, host, port, pidfile, startup_lease):
        self.host = host
        self.port = port
        self.pidfile = pidfile
        self.startup_lease = startup_lease
        self.config_pinned = False

    def pin_configuration(self):
        # Pin accepted authority once so scheduler, serving and publication
        # share operator intent even while the requested file needs repair.
        try:
            from daecore.config import pin_daemon_config

            self.config, self.authority_doc = (
                configuration.resolve_daemon_authority()
            )
            from daecore.inference.memory_budget import pin_gpu_reserve_mb

            pin_gpu_reserve_mb(self.config.resources.gpu_reserve_mb)
            pin_daemon_config(self.config)
            self.config_pinned = True
            # The daemon is a cross-workspace singleton; its lifetime
            # policy comes from the installation authority alone.
            self.keep_running = bool(self.config.daemon.keep_running)
        except Exception as exc:  # noqa: BLE001 - any configuration failure refuses daemon startup
            daemon_note(
                'fail', 'could not load the configuration authority',
                detail=diagnostic_text(exc),
            )
            return False
        return True

    def unpin_configuration(self):
        if self.config_pinned:
            from daecore.config import pin_daemon_config

            pin_daemon_config(None)

    def serve(self, allow_remote):
        import os as _os
        # Background services read boolean switches only after the listener
        # is published, where a refusal would just skip them; refuse now.
        invalid = _invalid_boolean_environment()
        if invalid is not None:
            daemon_note('fail', 'invalid environment variable', detail=invalid)
            return exit_codes.FAILED
        from daecore.storage.database import StoreFsUnsafeError
        try:
            _ensure_daemon_store_filesystems(self.config)
        except StoreFsUnsafeError as exc:
            daemon_note(
                'fail', 'daemon store filesystem is unsafe', detail=str(exc),
            )
            raise SystemExit(exit_codes.USAGE) from None
        self._observe_home_privacy()
        self._bootstrap_key()
        if not self._configuration_ready():
            return exit_codes.FAILED
        self._check_remote_bind(allow_remote)
        self._probe_bind()
        from daecore.relay_support.protocol import http_url as _http_url

        daemon_note(
            'info', 'starting Daecore daemon',
            detail=(
                f'pid={_os.getpid()} bind={_http_url(self.host, self.port, "/mcp")} '
                f'keep_running={self.keep_running} pidfile={self.pidfile}'
            ),
        )

        return self._run_transport()

    def _observe_home_privacy(self):
        # POSIX modes can be repaired here. Windows ACLs need the managed-host
        # principals planned later; health and Doctor read that same judgment.
        import os as _os

        from daecore.paths import home as _daecore_home
        from daecore.security.posture import inspect_posture
        if _os.name != 'nt':
            try:
                posture_report = inspect_posture(_daecore_home(), enforce=True)
            except Exception as exc:  # noqa: BLE001 - posture is observed; boot never depends on it
                daemon_note(
                    'warn', 'home posture unverified',
                    detail=diagnostic_text(exc),
                )
            else:
                if not posture_report.private:
                    # A path another user owns cannot be repaired from
                    # here: say so at boot rather than serving silently.
                    daemon_note(
                        'warn', 'home posture not private',
                        detail=posture_report.concerns,
                    )

    def _bootstrap_key(self):
        from daecore.security import lock_state as _lock_state
        from daecore.security.key_material import KeyMaterialUnavailableError
        _lock_state.clear_locked()
        try:
            self.master_key = key_material.bootstrap_master(config=self.config).key
            validate_master(self.master_key, self.config)
        except KeyMaterialUnavailableError as exc:
            from daecore.security.key_material import (
                encrypted_artifacts_present_for_config,
            )
            _encrypted_existing = encrypted_artifacts_present_for_config(
                self.config
            )
            if not _encrypted_existing:
                daemon_note(
                    'fail', 'daemon keystore is unavailable', detail=str(exc),
                )
                raise SystemExit(exit_codes.USAGE) from None
            self.master_key = None
            _lock_state.set_locked(str(exc))
            daemon_note(
                'warn', 'daemon started in locked diagnostic mode',
                detail=(
                    'master key unavailable; health remains available, '
                    'content tools are refused. Check this home\'s key '
                    'provider, then run `daecore doctor`'
                ),
            )

    def _configuration_ready(self):
        from daecore.security import lock_state as _lock_state
        if not _lock_state.snapshot().locked:
            from daecore.config import startup_refresh_required
            from daecore.workspace.registry import load_registry

            if (
                load_registry().enabled_workspaces()
                and startup_refresh_required(self.config)
            ):
                daemon_note(
                    'fail', 'requested index/model configuration is not published',
                    detail='run `daecore refresh` before starting the daemon',
                )
                return False
        from daecore.config import write_runtime_config_stamp

        if not write_runtime_config_stamp(self.authority_doc):
            daemon_note(
                'fail', 'could not record the daemon configuration authority',
            )
            return False
        return True

    def _check_remote_bind(self, allow_remote):
        if self.host not in ('127.0.0.1', 'localhost', '::1'):
            if not allow_remote:
                daemon_note(
                    'fail', 'remote daemon bind refused',
                    detail=(
                        f'{self.host} is outside localhost; the daemon uses '
                        'local-user trust; remote access needs explicit authorization'
                    ),
                )
                stderr_note('    fix: daecore serve', bounded=True)
                raise SystemExit(exit_codes.USAGE)
            daemon_note(
                'warn', 'remote daemon bind',
                detail=(
                    f'{self.host}; pinned TLS and local-user tickets do not provide multi-user isolation'
                ),
            )

    def _probe_bind(self):
        import socket as _socket
        # Fail-fast bind check — otherwise MCPServer can surface OSError deep
        # in uvicorn and leave a stale pidfile pointing at a dead daemon.
        probe_family = _socket.AF_INET6 if self.host == '::1' else _socket.AF_INET
        probe = _socket.socket(probe_family, _socket.SOCK_STREAM)
        probe.setsockopt(_socket.SOL_SOCKET, _socket.SO_REUSEADDR, 1)
        try:
            probe.bind((self.host, self.port))
        except OSError as e:
            daemon_note(
                'fail', f'cannot bind {self.host}:{self.port}',
                detail=(
                    f'{e}; another daemon or program may already use this port. '
                    'Check the pidfile before stopping any process, or set a free '
                    '[setup.daemon] port in daecore.toml and run `daecore setup`'
                ),
            )
            raise SystemExit(exit_codes.USAGE) from None
        finally:
            probe.close()

    def _run_transport(self):
        # Readiness owns model warmup after binding. Publication must not wait
        # for a cold model load or first-run index construction.
        if not self._prepare_listener():
            return exit_codes.FAILED
        try:
            self._start_publication_workers()
            from daecore.server.transport import run_http

            run_http(host=self.host, port=self.port, listener_failed=self.listener_failed,
                     certificate=self.certificate, private_key=self.private_key)
        finally:
            self._stop_publication_workers()

    def _prepare_listener(self):
        # The pidfile grants attachment authority, so establish its readers
        # before creating and publishing this process-specific credential.
        import os as _os

        from daecore.daemon.attachments import (
            AttachmentRegistry,
            install_registry,
        )
        from daecore.daemon.pidfile import mint_attach_token
        from daecore.daemon.tls import generate_identity
        from daecore.security.posture import configured_trusted_principals, publication_readers

        try:
            sandboxes = ()
            if _os.name == 'nt':
                from daecore.setup.assurance_provider import managed_host_sandboxes

                sandboxes = tuple((item.principal, item.label) for item in managed_host_sandboxes())
            self.readers = publication_readers(
                trusted_principals=configured_trusted_principals(self.config), host_sandboxes=sandboxes,
            )
        except (OSError, RuntimeError) as exc:
            daemon_note('fail', 'credential privacy could not be established', detail=str(exc))
            return False

        self.certificate, self.private_key = generate_identity()
        self.attach_token = mint_attach_token()
        self.attachments = install_registry(
            AttachmentRegistry(keep_running=self.keep_running)
        )
        self.attachments.install_attach_token(self.attach_token)

        # Bind the actual pidfile for transport-side state transitions:
        # a `--pidfile` override must carry the draining/running states
        # too, not just the initial publication.
        from daecore.server import maintenance as server_maintenance

        server_maintenance.set_pidfile_path(self.pidfile, readers=self.readers)

        import threading as _threading

        self.service_stop = _threading.Event()
        self.startup_cancel = _threading.Event()
        self.listener_failed = _threading.Event()

        self.lifecycle_watcher_stop = None
        return True

    def _start_publication_workers(self):
        import os as _os
        import threading as _threading
        import time as _time
        # Heartbeat thread — writes wall-clock timestamp every 60s so downstream
        # tooling can compute offline duration without querying the daemon.
        last_seen_path = _default_last_seen_path()
        last_seen_path.parent.mkdir(parents=True, exist_ok=True)
        _start_heartbeat(last_seen_path, stop_event=self.service_stop)
        self.lifecycle_watcher_stop = _start_lifecycle_watcher(
            self.pidfile,
            baseline_doc=self.authority_doc,
            listener_failed=self.listener_failed,
        )
        # Pidfile is written inside a startup thread that polls until the port is
        # actually bound. This ensures the launcher never reads a pidfile pointing
        # at a daemon that hasn't finished booting — process control's
        # `daemon_trusted` only succeeds after the port is live.
        # `config` records the stable installation authority path — the
        # singleton-attach key both this daemon and the launcher compare.
        _config_path = effective_config_identity()
        _runtime_python = _os.environ.get('__PYVENV_LAUNCHER__') or sys.executable
        from daecore.daemon.pidfile import running_record
        from daecore.relay_support.processes import process_start_token
        self.pidfile_data = running_record(
            pid=_os.getpid(),
            host=self.host,
            port=self.port,
            started_at=_time.time(),
            version=daecore.__version__,
            runtime_fingerprint=runtime_fingerprint(),
            python_executable=_runtime_python,
            config=_config_path,
            attach_token=self.attach_token,
            tls_certificate=self.certificate,
            process_start_token=process_start_token(_os.getpid()),
            process_executable=(
                sys.executable if _runtime_python != sys.executable else None
            ),
        )

        _threading.Thread(
            target=self.publish,
            name='daecore-pidfile-writer',
            daemon=True,
        ).start()

    def _stop_publication_workers(self):
        import os as _os
        self.startup_cancel.set()
        self.service_stop.set()
        if self.lifecycle_watcher_stop is not None:
            self.lifecycle_watcher_stop.set()
        try:
            from daecore.daemon.pidfile import remove_pidfile

            remove_pidfile(self.pidfile, expected_pid=_os.getpid())
        except OSError:
            pass

    def publish(self):
        try:
            owned_listener = self._wait_for_listener()
            if self.startup_cancel.is_set():
                return
            if owned_listener:
                published = self._publish_pidfile()
            else:
                published = False
                daemon_note('warn', f'{self.host}:{self.port} was not live within 30s',
                             detail='skipping pidfile write')
            # Even an unpublished listener needs an exit path. Arm lifetime
            # accounting before noncritical workers can exhaust thread capacity.
            if self._start_lifetime(published):
                self._start_services(published)
        finally:
            # Maintenance waits for publication to settle, not process lifetime.
            self.startup_lease.release()

    def _wait_for_listener(self):
        import os as _os
        import time as _time
        deadline = _time.monotonic() + 30.0
        owned_listener = False
        while (
            _time.monotonic() < deadline
            and not self.startup_cancel.is_set()
        ):
            if _daemon_listener_owned(
                self.host, self.port, expected_pid=_os.getpid(), certificate=self.certificate,
            ):
                owned_listener = True
                break
            self.startup_cancel.wait(0.1)
        return owned_listener

    def _publish_pidfile(self):
        import os as _os

        from daecore.daemon.pidfile import write_pidfile
        published = False
        try:
            # Atomic publication — a launcher reading the pidfile
            # mid-write must never see a partial JSON document.
            write_pidfile(self.pidfile, self.pidfile_data, readers=self.readers)
        except OSError as e:
            daemon_note(
                'warn', f'cannot write pidfile {self.pidfile}', detail=str(e),
            )
        else:
            published = True
            # Startup is confirmed. This private channel must
            # not follow background children or be written by
            # the entrypoint's failure fallback at shutdown.
            relinquish_spawn_outcome()
            # A drain requested before publication (an early
            # /admin/replace or maintenance quiesce) must not
            # be erased by this later 'running' write.
            try:
                from daecore.daemon.drain import get_controller
                from daecore.daemon.pidfile import (
                    STATE_DRAINING,
                    transition_state,
                )
                if not get_controller().is_accepting_requests():
                    transition_state(
                        self.pidfile, STATE_DRAINING, pid=_os.getpid(), readers=self.readers,
                    )
            except Exception:  # noqa: BLE001 — advisory state only
                pass
        return published

    def _start_lifetime(self, published):
        import os as _os
        try:
            from daecore.observability.event_log import append_daemon_event

            append_daemon_event(
                'lifecycle.demand_started', 'info',
                pid=_os.getpid(),
                version=str(daecore.__version__),
                runtime_fingerprint=str(runtime_fingerprint()),
                keep_running=bool(self.keep_running),
                published=bool(published),
            )
        except Exception:  # noqa: BLE001 - telemetry never blocks startup
            pass
        try:
            self.attachments.install_shutdown(
                lambda reason, adopt=False: _drain_and_exit(
                    self.pidfile, reason=reason, adopt=adopt,
                )
            )
            self.attachments.mark_service_started(
                force_nonresident=not published,
            )
        except RuntimeError as exc:
            # The listener is already live, so abandoning this
            # worker would leave no owner for lease expiry or the
            # final-detach grace. Reuse the pidfile-publication
            # thread as the evaluator; it needs no new resource.
            daemon_note(
                'warn', 'lifetime evaluator thread unavailable',
                detail=f'{exc}; supervising on the startup worker',
            )
            self.attachments.supervise_in_current_thread(
                force_nonresident=not published,
            )
            return False
        return True

    def _start_services(self, published):
        from daecore.security import lock_state as _lock_state
        if published and not _lock_state.snapshot().locked:
            try:
                _launch_noncritical_daemon_services(
                    config=self.config,
                    master_key=self.master_key,
                    stop_event=self.service_stop,
                )
            except RuntimeError as exc:
                daemon_note(
                    'warn', 'background service launch skipped',
                    detail=str(exc),
                )


def _daemon_listener_owned(host: str, port: int, *, expected_pid: int, certificate: str) -> bool:
    """True only when the live Daecore health endpoint names this process.

    A TCP connect is not listener ownership: another process can bind between
    singleton preflight and uvicorn startup. Pidfile publication therefore
    waits for the actual `/health` route and binds it to this process PID.
    """
    import http.client
    import json
    from urllib.error import HTTPError, URLError
    from urllib.request import Request

    from daecore.relay_support.identity import health_identifies_daecore, urlopen
    from daecore.relay_support.protocol import HEALTH_ROUTE, http_url

    request = Request(http_url(host, port, HEALTH_ROUTE), method='GET')
    try:
        with urlopen(request, timeout=1.0, certificate=certificate) as response:
            payload = json.loads(response.read(65536).decode('utf-8'))
        return (
            health_identifies_daecore(payload)
            and payload['pid'] == int(expected_pid)
        )
    except (
        HTTPError,
        OSError,
        TimeoutError,
        URLError,
        http.client.HTTPException,
        TypeError,
        ValueError,
    ):
        return False


def _default_last_seen_path():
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


def _start_heartbeat(last_seen_path: Path, cadence_sec: int = 60, stop_event=None) -> None:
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


def _start_lifecycle_watcher(pidfile, *, listener_failed, baseline_doc=None):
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

                if _drain_and_exit(pidfile, reason='listener failed'):
                    return
                # Admitted work still owns a safe shutdown boundary. Keep the
                # failure latched and retry through the existing drain path.
                stop_event.wait(1.0)
                continue
            if _shutdown_daemon_if_lifecycle_fenced(pidfile):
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


class _ShutdownAdmission:
    """One shutdown attempt owns its provisional drain and quiescence fences.

    An adopted drain belongs to its caller. Both deferral paths restore only
    this attempt's admission, in quiescence-before-drain order.
    """

    def __init__(self, controller):
        self.controller = controller
        self.owned = False
        self.quiescence = None
        self.quiescence_error = None

    def begin(self, adopt):
        self.owned = self.controller.request_drain()
        if not self.owned:
            return adopt
        self._publish_state(draining=True)
        return True

    def drained(self):
        from daecore.daemon.drain import DrainState

        return self.controller.wait_for_drain() is DrainState.DRAINED

    def quiesce(self, reason):
        try:
            from daecore.daemon.quiescence import get_quiescence_controller

            self.quiescence = get_quiescence_controller()
            self.quiescence.request_quiescence(f'daemon shutdown: {reason}')
            return self.quiescence.wait_for_quiescence(timeout_sec=30.0)
        except Exception as exc:  # noqa: BLE001 - restore admission after a failed attempt
            self.quiescence_error = term.reason(exc)
            return False

    def active_work(self):
        try:
            active_units = self.quiescence.snapshot().active_units if self.quiescence is not None else ()
        except Exception:  # noqa: BLE001 - diagnostics must not block restoration
            active_units = ()
        active = ', '.join(f'{name}={count}' for name, count in active_units)
        return active or self.quiescence_error or 'unknown work'

    def defer(self, detail):
        # Demand shutdown is not an emergency kill. Leave a retryable process
        # after admitted work misses its budget, without taking another owner's drain.
        self._restore_admission()
        daemon_note('warn', 'daemon shutdown deferred', detail=detail)
        return False

    def _restore_admission(self):
        if not self.owned:
            return
        if self.quiescence is not None:
            try:
                self.quiescence.reopen_after_failed_maintenance()
            except Exception:  # noqa: BLE001 - drain restoration still must run
                pass
        if self.controller.reopen_after_failed_maintenance():
            self._publish_state(draining=False)

    @staticmethod
    def _publish_state(*, draining):
        try:
            from daecore.server import maintenance

            publish = maintenance.publish_pidfile_state_draining if draining else maintenance.publish_pidfile_state_running
            publish()
        except Exception:  # noqa: BLE001 - advisory publication cannot block shutdown or restoration
            pass


def _drain_and_exit(pidfile, *, reason: str, exit_process=None, adopt: bool = False) -> bool:
    """One shutdown routine: drain, stop watchers, unpublish, exit.

    Every planned self-stop — the final-detach expiry, the lifecycle fence
    and an authenticated stop request — routes here so shutdown always passes
    through the ordinary drain/quiescence machinery. In-flight tool requests
    drain first (the drain gate refuses new public work with a structured
    retryable result, which a client resolves by demand-starting a
    successor), then the file watchers and their change queues stop so no
    queue worker dies mid-delta, then the pidfile is unpublished.
    ``os._exit`` is last because resident non-daemon threads (the uvicorn
    loop included) cannot be joined from a watcher thread; every side effect
    that matters happens before it.

    ``adopt`` completes a drain the authenticated caller already holds. Such
    an attempt restores only what it started; the caller owns the rest.
    """
    import os as _os

    from daecore.daemon.drain import get_controller

    successor = (
        '; a new attachment will demand-start a successor'
        if reason == 'final-detach' else ''
    )
    daemon_note(
        'info', 'daemon shutting down',
        detail=f'{reason}{successor}',
    )
    admission = _ShutdownAdmission(get_controller())
    if not admission.begin(adopt):
        return False
    if not admission.drained():
        return admission.defer('an admitted request did not finish inside the drain budget')
    if not admission.quiesce(reason):
        return admission.defer(admission.active_work())
    started_mono = None
    try:
        from daecore.server.lifecycle import close_serving, existing_context

        serving = existing_context()
        if serving is not None:
            started_mono = serving.snapshot().started_mono
        close_serving()
    except Exception as exc:  # noqa: BLE001 - quiescence already protected writes; report cleanup and finish exit
        daemon_note('warn', 'daemon resource cleanup incomplete', detail=str(exc))
    try:
        from daecore.daemon.pidfile import remove_pidfile

        remove_pidfile(pidfile, expected_pid=_os.getpid())
    except OSError:
        pass
    _record_daemon_stopped(reason, started_mono=started_mono)
    (exit_process or _os._exit)(0)
    return True


def _record_daemon_stopped(reason: str, *, started_mono: float | None = None) -> None:
    """One content-free ``lifecycle.stopped`` record before the process exits.

    Carries the stop reason, how long demand had been at zero when the stop
    fired (the detached duration the final-detach grace measures), the
    process uptime, and the runtime identity. Telemetry only; every failure
    here is swallowed so shutdown always reaches the exit.
    """
    import os as _os
    import time as _time


    try:
        from daecore.observability.event_log import append_daemon_event

        fields: dict = {
            'pid': _os.getpid(),
            'reason': str(reason),
            'version': str(daecore.__version__),
            'runtime_fingerprint': str(runtime_fingerprint()),
        }
        try:
            from daecore.daemon.attachments import get_registry

            detached = get_registry().detached_duration_sec()
        except Exception:  # noqa: BLE001 - no registry outside a serve context
            detached = None
        if detached is not None:
            fields['detached_duration_ms'] = round(detached * 1000.0, 1)
        if isinstance(started_mono, int | float) and not isinstance(started_mono, bool):
            fields['uptime_ms'] = round((_time.monotonic() - started_mono) * 1000.0, 1)
        append_daemon_event('lifecycle.stopped', 'info', **fields)
    except Exception:  # noqa: BLE001 - telemetry never blocks shutdown
        pass


_lifecycle_indeterminate_warned = False


def _shutdown_daemon_if_lifecycle_fenced(pidfile, *, exit_process=None) -> bool:
    """Drain and exit a running singleton when the user kill switch appears.

    Returns ``False`` while the daemon should keep serving. Only a positively
    observed ``disabled`` sentinel terminates: in-flight tool operations are
    drained, the file watchers and their change queues are stopped (their
    drain runs the queue callbacks, which DROP under the disabled sentinel —
    the documented dropped-admission behavior), the diagnostic pidfile is
    removed, and the whole process exits so resident watcher threads cannot
    survive as an untracked headless process.

    ``indeterminate`` (a transient sentinel read failure — an antivirus file
    lock, a briefly unavailable network home) keeps the daemon up in a
    degraded posture: every background mutation unit already refuses admission
    while the state is unreadable, so the fence holds without an ``os._exit``
    that would discard buffered watcher work over a one-poll blip.
    """
    from daecore.enablement import sentinel_state

    global _lifecycle_indeterminate_warned
    try:
        state = sentinel_state(scope='user')
    except Exception:  # noqa: BLE001 - an unreadable lifecycle fence reads as indeterminate
        state = 'indeterminate'
    if state != 'disabled':
        if state == 'indeterminate':
            if not _lifecycle_indeterminate_warned:
                _lifecycle_indeterminate_warned = True
                daemon_note(
                    'warn', 'lifecycle sentinel unreadable',
                    detail='background mutations stay fenced until it can be read',
                )
        else:
            _lifecycle_indeterminate_warned = False
        return False


    return _drain_and_exit(
        pidfile, reason='user disable sentinel', exit_process=exit_process,
    )
