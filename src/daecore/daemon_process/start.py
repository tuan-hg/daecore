"""Starting the daemon process: the startup checks, the master key, the listener and the pidfile that
publishes it, and the services started once it is published.

`daecore.daemon_process.serve` decides whether this process may become the daemon. Startup, like the
watcher and the shutdown routine, imports the serving side only inside the functions that need it.
"""
from __future__ import annotations

import sys
import time

import daecore
from daecore import config as configuration
from daecore import exit_codes
from daecore.daemon.identity import runtime_fingerprint
from daecore.daemon_process import services, session_end, stop, watch
from daecore.daemon_process.notes import daemon_note
from daecore.relay_support.diagnostics import stderr_note
from daecore.relay_support.spawn_tracking import relinquish_spawn_outcome
from daecore.security import key_material
from daecore.security.key_material import validate_master
from daecore.storage.database import read_virtualization_ack
from daecore.term import diagnostic_text

# How long a file that another program holds may keep Daecore from checking its key.
KEY_FILES_BUSY_SEC = 5.0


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
    """Start the housekeeping once the listener is published. It reads disk and models, so it must not delay the bind."""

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
        services.start_idle_model_unload(config.resources.model_idle_minutes * 60, stop_event=stop_event)
    except Exception as exc:  # noqa: BLE001 — background tasks fail independently
        daemon_note('warn', 'idle model unload startup skipped', detail=str(exc))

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
    """One start of the process: its admission, its published credentials and their stop signals.

    ServingContext owns the models, stores and request workers.
    """

    def __init__(self, host, port, pidfile, startup_lease):
        import time as _time

        # The clock `listener_live` reports against: from here to the first /health answer.
        self.started_at = _time.perf_counter()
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
        from daecore.server import boot_profile
        from daecore.storage.database import StoreFsUnsafeError
        try:
            with boot_profile.timed('store_filesystems'):
                _ensure_daemon_store_filesystems(self.config)
        except StoreFsUnsafeError as exc:
            daemon_note(
                'fail', 'daemon store filesystem is unsafe', detail=str(exc),
            )
            raise SystemExit(exit_codes.USAGE) from None
        self._observe_home_privacy()
        with boot_profile.timed('key_bootstrap'):
            self._bootstrap_key()
        with boot_profile.timed('configuration_ready'):
            ready = self._configuration_ready()
        if not ready:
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

    def _proven_key(self):
        """This home's key, once its files confirm it. A file that another program holds gets a moment to come free."""
        from daecore.security.key_material import KeyMaterialBusyError

        deadline = time.monotonic() + KEY_FILES_BUSY_SEC
        while True:
            try:
                master = key_material.bootstrap_master(config=self.config).key
                validate_master(master, self.config)
                return master
            except KeyMaterialBusyError:
                if time.monotonic() >= deadline:
                    raise
            time.sleep(0.25)

    def _bootstrap_key(self):
        from daecore.security import lock_state as _lock_state
        from daecore.security.key_material import (
            KeyMaterialBusyError,
            KeyMaterialUnavailableError,
        )
        _lock_state.clear_locked()
        try:
            self.master_key = self._proven_key()
        except KeyMaterialBusyError as exc:
            # Locked mode would last until a restart. The next request starts Daecore again and may find the file free.
            daemon_note('fail', 'Daecore cannot read its encrypted files yet', detail=str(exc))
            raise SystemExit(exit_codes.FAILED) from None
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
            from daecore.retrieval.damaged_index import is_damaged
            from daecore.workspace.registry import load_registry

            if (
                load_registry().enabled_workspaces()
                and startup_refresh_required(self.config)
                # A damaged index fits no settings. Every tool names its repair, once Daecore runs.
                and not is_damaged(self.config, every_page=False)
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
        from daecore.server import boot_profile

        # Readiness owns model warmup after binding. Publication must not wait
        # for a cold model load or first-run index construction.
        with boot_profile.timed('listener_identity'):
            prepared = self._prepare_listener()
        if not prepared:
            return exit_codes.FAILED
        with boot_profile.timed('code_load'):
            # Load the code before starting any threads, because a busy thread can slow this down many times over.
            from daecore.server.transport import run_http
        try:
            with boot_profile.timed('publication_start'):
                self._start_publication_workers()
            run_http(host=self.host, port=self.port, listener_failed=self.listener_failed,
                     certificate=self.certificate, private_key=self.private_key,
                     session_end=session_end.heard(lambda: stop.end_with_session(self.pidfile)))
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

        # A `--pidfile` override must carry the later draining and running states too.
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
        last_seen_path = watch.default_last_seen_path()
        last_seen_path.parent.mkdir(parents=True, exist_ok=True)
        watch.start_heartbeat(last_seen_path, stop_event=self.service_stop)
        self.lifecycle_watcher_stop = watch.start_lifecycle_watcher(
            self.pidfile,
            baseline_doc=self.authority_doc,
            listener_failed=self.listener_failed,
        )
        # A thread writes the pidfile once the port is bound, so the launcher never reads one of a daemon that is
        # still starting. `config` is the installation's path, which this daemon and the launcher compare.
        _config_path = watch.effective_config_identity()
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
            from daecore.relay_support.spawn_records import start_allowance

            # Connections may wait for this start until its time is over, so do not give up before that.
            window = start_allowance()
            owned_listener = self._wait_for_listener(window)
            if self.startup_cancel.is_set():
                return
            if owned_listener:
                import time as _time

                from daecore.server import boot_profile

                boot_profile.stage('listener_live', (_time.perf_counter() - self.started_at) * 1000)
                published = self._publish_pidfile()
            else:
                published = False
                daemon_note('warn', f'{self.host}:{self.port} was not live within {window:g}s',
                             detail='skipping pidfile write')
            # Even an unpublished listener needs an exit path. Arm lifetime
            # accounting before noncritical workers can exhaust thread capacity.
            if self._start_lifetime(published):
                self._start_services(published)
        finally:
            # Maintenance waits for publication to settle, not process lifetime.
            self.startup_lease.release()

    def _wait_for_listener(self, window):
        import os as _os
        import time as _time
        deadline = _time.monotonic() + window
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
            # The start is confirmed, so neither a child nor the shutdown may still write to this channel.
            relinquish_spawn_outcome()
            # This write of 'running' must not erase a drain that was requested before it.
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
                lambda reason, adopt=False: stop.drain_and_exit(
                    self.pidfile, reason=reason, adopt=adopt,
                )
            )
            self.attachments.mark_service_started(
                force_nonresident=not published,
            )
        except RuntimeError as exc:
            # The listener is live, and something must end expired leases. This thread takes the job over.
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
    """Whether Daecore's health route answers with this process id.

    An open port proves nothing: another process can take it between the first check and the bind.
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
