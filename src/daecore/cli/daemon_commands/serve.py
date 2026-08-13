"""The serve command: singleton admission, master-key bootstrap, warmup,
heartbeat, and the idle watcher."""
from __future__ import annotations

import sys
from pathlib import Path

from daecore import term
from daecore.cli import data, exit_codes
from daecore.cli.daemon_commands.doctor import _resolve_doctor_home
from daecore.cli.daemon_commands.key_cache import _PROJECT_KEY_CACHE
from daecore.daemon.identity import runtime_fingerprint
from daecore.security.keys import validate_master_key_against_existing_artifacts


def _resolve_idle_timeout(argparse_default: int, *, config=None) -> int:
    """Resolve the shared daemon's install-global idle-timeout policy.

    Precedence (highest to lowest):
      1. DAECORE_IDLE_TIMEOUT_SEC environment variable
      2. [daemon].idle_timeout_sec in ~/.daecore/daecore.toml
      3. argparse default (28800 = 8h)
    Value 0 disables idle shutdown regardless of source.
    """
    import os as _os

    import daecore.cli.daemon_commands as _pkg
    # Env presence wins, but only when actually set — envconf returns
    # the registry default for unset, which would collapse the precedence
    # chain (env > toml > argparse). Read the raw env directly for the
    # presence check + isolate coercion errors so the warning message
    # surfaces the invalid value verbatim.
    if 'DAECORE_IDLE_TIMEOUT_SEC' in _os.environ:
        raw = _os.environ['DAECORE_IDLE_TIMEOUT_SEC']
        try:
            return int(raw)
        except ValueError:
            term.step(
                'warn', f'DAECORE_IDLE_TIMEOUT_SEC={raw!r} is not an integer',
                detail='falling back to the global config or command default',
                stream=sys.stderr,
            )
    try:
        # The daemon is a cross-workspace singleton. Its idle budget cannot
        # come from whichever workspace happened to launch it.
        cfg = config if config is not None else _pkg._load_daemon_config()
        if cfg.daemon.idle_timeout_sec is not None:
            return cfg.daemon.idle_timeout_sec
    except Exception:
        pass
    return argparse_default


def _preflight_embed_warmup() -> None:
    """Fire a synthetic embed call to amortize ONNX InferenceSession init.

    Deferred import of daecore.server keeps this helper patchable from
    tests without forcing server module-level code to run at import time.
    Best-effort: any exception logs a single warning and returns.
    """
    try:
        from daecore.server import _embed as _server_embed
        _server_embed("warmup")
    except Exception as exc:
        term.step(
            'warn', 'pre-flight embedder warmup skipped', detail=str(exc),
            stream=sys.stderr,
        )


def _preflight_warmup() -> None:
    """Warm both inference engines on one startup thread, before traffic.

    Embedder first, then the write-classifier, so both ONNX sessions are
    constructed sequentially in the quiet pre-traffic window — not lazily on
    the WAL drainer under concurrent recall load, the native heap-corruption
    window. Sequential construction on this single thread also avoids the two
    sessions racing each other's build. Both steps are individually fail-soft.
    """
    import daecore.cli.daemon_commands as _pkg
    _pkg._preflight_embed_warmup()
    try:
        from daecore.memory.engine import warm_write_classifier
        warm_write_classifier()
    except Exception as exc:  # noqa: BLE001 — classifier warmup is best-effort
        term.step(
            'warn', 'pre-flight classifier warmup skipped', detail=str(exc),
            stream=sys.stderr,
        )


def _ensure_daemon_store_filesystems(_config) -> None:
    """Guard the installation home before daemon store use."""
    import daecore.cli.daemon_commands as _pkg
    from daecore.paths import home
    from daecore.storage.fs_safety import ensure_active_store_fs

    ack_present = _pkg.read_virtualization_ack() is not None
    ensure_active_store_fs(home(), ack_present=ack_present)


def cmd_serve(args):
    """Acquire the external startup lease, then enter the daemon lifecycle."""
    import json
    import os

    import daecore.cli.daemon_commands as _pkg
    from daecore.daemon.lifecycle_gate import (
        LifecycleGateError,
        LifecycleMode,
        acquire_lifecycle_lease,
    )
    from daecore.daemon.spawn_guard import (
        hand_off_serve_to_current,
        maintenance_artifact_spawn_refusal,
        outdated_runtime_spawn_divergence,
        render_daemon_spawn_refusal,
        user_disabled_spawn_refusal,
    )
    from daecore.daemon.uninstall_transaction import (
        INSTALL_TRANSACTION_ENV_VAR,
        RecoveryStatus,
        completed_uninstall_allows_install_start,
        recover_uninstall_transaction,
    )
    from daecore.paths import home

    # A crashed committed full uninstall owns startup semantically even after
    # its process-scoped OS lease is released. Recover it before competing for
    # startup; a verified full-uninstall tombstone returns ``uninstalled`` and
    # deliberately does not revive the daemon. Scoped recovery never fences
    # startup because it leaves the shared daemon intact.
    install_transaction_id = os.environ.pop(INSTALL_TRANSACTION_ENV_VAR, None)
    recovery = recover_uninstall_transaction()
    install_start_allowed = completed_uninstall_allows_install_start(
        install_transaction_id,
        require_home=home(),
    )
    if not recovery.spawn_allowed and not install_start_allowed:
        data.emit(json.dumps(recovery.as_dict(), sort_keys=True), stream=sys.stderr)
        return (
            exit_codes.OK
            if recovery.status is RecoveryStatus.UNINSTALLED
            else exit_codes.FAILED
        )

    durable_maintenance = maintenance_artifact_spawn_refusal()
    if durable_maintenance is not None:
        render_daemon_spawn_refusal(durable_maintenance)
        return exit_codes.FAILED

    disabled = user_disabled_spawn_refusal()
    if disabled is not None:
        render_daemon_spawn_refusal(disabled)
        return exit_codes.OK

    # A managed installation that is not the promoted runtime must never
    # become the daemon: it hands the port to the current runtime and exits,
    # before competing for the startup lease. Whoever spawned this process is
    # already waiting on the port, so the successor satisfies them. A process
    # that IS a handoff successor and still diverges refuses instead of
    # hopping again.
    divergence = outdated_runtime_spawn_divergence()
    if divergence is not None:
        from daecore import envconf

        already_handed_off = (
            str(envconf.get('DAECORE_SERVE_HANDOFF') or '').strip() == '1'
        )
        handed_off = False
        if not already_handed_off:
            handed_off = hand_off_serve_to_current(
                divergence,
                host=getattr(args, 'host', '127.0.0.1'),
                port=int(getattr(args, 'port', 7424)),
                idle_timeout_sec=getattr(args, 'idle_timeout_sec', None),
                pidfile=getattr(args, 'pidfile', None),
                allow_remote=bool(getattr(args, 'allow_remote', False)),
            )
        data.emit(json.dumps({
            'kind': 'daecore.serve.outdated_runtime',
            'running_fingerprint': divergence.running_fingerprint,
            'current_fingerprint': divergence.current_fingerprint,
            'current_target': str(divergence.current_target),
            'handed_off': handed_off,
        }, sort_keys=True), stream=sys.stderr)
        return exit_codes.OK if handed_off else exit_codes.FAILED

    try:
        attempt = acquire_lifecycle_lease(
            LifecycleMode.STARTUP,
            operation='serve',
        )
    except (LifecycleGateError, OSError) as exc:
        data.emit(json.dumps({
            'kind': 'daecore.lifecycle.maintenance',
            'active': True,
            'mode': None,
            'operation': 'serve',
            'retryable': True,
            'reason': f'lifecycle control unavailable: {type(exc).__name__}: {exc}',
        }, sort_keys=True), stream=sys.stderr)
        return exit_codes.FAILED
    if attempt.lease is None:
        payload = {
            'kind': 'daecore.lifecycle.maintenance',
            **attempt.decision.as_dict(),
        }
        data.emit(json.dumps(payload, sort_keys=True), stream=sys.stderr)
        # A peer startup is equivalent to the existing daemon.lock race: the
        # launcher waits for that peer's pidfile. Destructive maintenance is a
        # real refusal and must stay non-zero.
        return (
            exit_codes.OK
            if attempt.decision.mode is LifecycleMode.STARTUP
            else exit_codes.FAILED
        )
    try:
        # The startup lease closes the check-to-start race. A durable intent
        # left by a dead coordinator has no live lease, so it must be checked
        # again after startup ownership is acquired and before daemon state is
        # touched.
        durable_maintenance = maintenance_artifact_spawn_refusal()
        if durable_maintenance is not None:
            render_daemon_spawn_refusal(durable_maintenance)
            return exit_codes.FAILED
        return _pkg._cmd_serve_with_lifecycle_lease(args, startup_lease=attempt.lease)
    finally:
        # The pidfile writer normally releases this immediately after
        # publication. This idempotent fallback covers every earlier return,
        # SystemExit, bind failure, and server-start exception.
        attempt.lease.release()


def _cmd_serve_with_lifecycle_lease(args, *, startup_lease):
    """`daecore serve` — run the MCP server as a singleton HTTP daemon.

    Localhost-bind is enforced unless `--allow-remote` is explicit:
    the daemon has no auth/CSRF and exposes the full write surface
    (`remember`, conflict tools), so a non-loopback bind on an
    untrusted network leaks durable agent memory.

    Idle shutdown: self-exits after `--idle-timeout-sec` with no
    in-flight requests so the host doesn't hold an idle ONNX model.
    The auto-spawn launcher resurrects on the next client call.

    Transport is `streamable-http`; clients reach the same MCP tool
    surface via `http://<host>:<port>/mcp` (see MCPServer's
    `streamable_http_path`).
    """
    import json as _json
    import os as _os
    import socket as _socket
    import time as _time

    import daecore.cli.daemon_commands as _pkg

    # A crashed workspace intake may still hold the configuration authority
    # and registry apart. Serving against an ambiguous pair would make recall
    # and later writes disagree, so startup stops when recovery cannot prove a
    # converged state.
    try:
        from daecore.workspace.config_transaction import (
            recover_config_transaction,
        )

        config_recovery = recover_config_transaction()
    except Exception as exc:  # noqa: BLE001 - render one fail-closed boundary
        term.step(
            'fail',
            'configuration transaction recovery failed',
            detail=f'{type(exc).__name__}: {exc}',
            stream=sys.stderr,
        )
        return exit_codes.FAILED
    if config_recovery.status == 'corrupt':
        term.step(
            'fail',
            'configuration transaction needs repair',
            detail=config_recovery.detail,
            stream=sys.stderr,
        )
        return exit_codes.FAILED

    host = args.host
    port = args.port

    pidfile = Path(args.pidfile).expanduser() if args.pidfile else _pkg._default_pidfile_path()

    # Singleton guard — must run before the bind probe so that a pre-existing
    # daemon owning the port produces a clean exit rather than an OSError.
    rc = _pkg._check_singleton(host, port, pidfile)
    if rc is not None:
        return rc

    # Acquire the daemon.lock contention primitive. This is what `runtime.health()`
    # reads to distinguish UP / STARTING / ORPHAN. Without acquisition, a live
    # daemon registers as ORPHAN (pid file present, no lock holder) and the
    # state machine is meaningless. Acquire BEFORE the bind probe so a racing
    # second-daemon start that beats the pidfile write still fails fast here.
    # The `with` block guarantees release on every exit path — including the
    # SystemExit branches below — so the docstring contract in
    # `daemon/lock.py` ("held for entire lifetime") holds in every scenario,
    # not only when the process dies.
    from daecore.daemon.lock import LockHeldError, acquire_exclusive
    from daecore.paths import home as _daecore_home_fn
    _lock_path = _daecore_home_fn() / 'daemon.lock'
    _daemon_config_pinned = False
    try:
        with acquire_exclusive(_lock_path):
            # Master key bootstrap — runs before the bind probe so a
            # keystore-unreachable failure short-circuits the daemon
            # start with the operator-visible
            # F-encstore-keychain-unreachable-at-startup error before
            # any pidfile or socket allocation.
            # Load the installation authority once. Startup cannot use a
            # fallback document: that would let the scheduler, serving layer,
            # and publication identity disagree about operator intent.
            try:
                from daecore.config.loader import _pin_daemon_config

                _daemon_cfg, _daemon_authority_doc = (
                    _pkg._load_daemon_boot_state()
                )
                _pin_daemon_config(_daemon_cfg)
                _daemon_config_pinned = True
                idle_timeout = _pkg._resolve_idle_timeout(
                    args.idle_timeout_sec,
                    config=_daemon_cfg,
                )
            except Exception as exc:  # noqa: BLE001
                term.step(
                    'fail', 'could not load the configuration authority',
                    detail=f'{type(exc).__name__}: {exc}',
                    stream=sys.stderr,
                )
                return exit_codes.FAILED
            from daecore.storage.fs_safety import StoreFsUnsafeError
            try:
                _pkg._ensure_daemon_store_filesystems(_daemon_cfg)
            except StoreFsUnsafeError as exc:
                term.step(
                    'fail', 'daemon store filesystem is unsafe', detail=str(exc),
                    stream=sys.stderr,
                )
                raise SystemExit(exit_codes.USAGE) from None
            _bootstrap_cfg = _daemon_cfg
            from daecore.security import lock_state as _lock_state
            from daecore.security.sqlcipher_keystore import KeystoreUnavailableError
            _lock_state.clear_locked()
            try:
                _master_key = _pkg.bootstrap_master_key(_bootstrap_cfg)
                if _master_key is not None:
                    validate_master_key_against_existing_artifacts(
                        _bootstrap_cfg,
                        _master_key,
                    )
            except KeystoreUnavailableError as exc:
                from daecore.security.keys import (
                    encrypted_artifacts_present_for_config,
                )
                _encrypted_existing = encrypted_artifacts_present_for_config(
                    _bootstrap_cfg
                )
                if not _encrypted_existing:
                    term.step(
                        'fail', 'daemon keystore is unavailable', detail=str(exc),
                        stream=sys.stderr,
                    )
                    raise SystemExit(exit_codes.USAGE) from None
                _master_key = None
                _lock_state.set_locked(str(exc))
                term.step(
                    'warn', 'daemon started in locked diagnostic mode',
                    detail=(
                        'master key unavailable; health remains available, '
                        'content tools are refused. Check the OS keychain, then '
                        'run `daecore doctor`'
                    ),
                    stream=sys.stderr,
                )
            # In-process cache; per-project keys derive lazily on first
            # access. A None master means locked diagnostic mode; content
            # dispatch is refused before a backend can be selected.
            _PROJECT_KEY_CACHE.set_master(_master_key)
            if not _lock_state.snapshot().locked:
                from daecore.config.application import hard_refresh_required
                from daecore.workspace.registry import load_registry

                if (
                    load_registry().enabled_workspaces()
                    and hard_refresh_required(_daemon_cfg)
                ):
                    term.step(
                        'fail',
                        'requested index/model configuration is not published',
                        detail='run `daecore refresh` before starting the daemon',
                        stream=sys.stderr,
                    )
                    return exit_codes.FAILED
            from daecore.config.application import write_runtime_config_stamp

            if not write_runtime_config_stamp(_daemon_authority_doc):
                term.step(
                    'fail',
                    'could not record the daemon configuration authority',
                    stream=sys.stderr,
                )
                return exit_codes.FAILED
            # NOTE: the serving config (searcher, embedder, recall tools, and the
            # intent instructions) is resolved by server.lifecycle._get_config(),
            # which now loads daecore's own global config via _load_daemon_config.
            # No explicit _state._config seed is needed here — and importing
            # daecore.server this early would pull the heavy server package in
            # before the bind/warmup path.

            if host not in ('127.0.0.1', 'localhost', '::1'):
                if not getattr(args, 'allow_remote', False):
                    term.step(
                        'fail', 'remote daemon bind refused',
                        detail=(
                            f'{host} is outside localhost; the daemon has no auth or '
                            'CSRF protection and exposes memory writes'
                        ),
                        stream=sys.stderr,
                    )
                    term.fix_hint('daecore serve', stream=sys.stderr)
                    raise SystemExit(exit_codes.USAGE)
                term.step(
                    'warn', 'remote daemon bind',
                    detail=(
                        f'{host}; Daecore is single-user and has no auth or CSRF '
                        'protection'
                    ),
                    stream=sys.stderr,
                )

            # Fail-fast bind check — otherwise MCPServer can surface OSError deep
            # in uvicorn and leave a stale pidfile pointing at a dead daemon.
            probe = _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM)
            probe.setsockopt(_socket.SOL_SOCKET, _socket.SO_REUSEADDR, 1)
            try:
                probe.bind((host, port))
            except OSError as e:
                term.step(
                    'fail', f'cannot bind {host}:{port}',
                    detail=(
                        f'{e}; another daemon may already be running. Check the '
                        'pidfile before stopping any process'
                    ),
                    stream=sys.stderr,
                )
                raise SystemExit(exit_codes.USAGE) from None
            finally:
                probe.close()

            term.step(
                'info', 'starting Daecore daemon',
                detail=(
                    f'pid={_os.getpid()} bind=http://{host}:{port}/mcp '
                    f'idle_timeout={idle_timeout}s pidfile={pidfile}'
                ),
                stream=sys.stderr,
            )

            # Inference warmup (embedder, then write-classifier) runs on a
            # background thread so it cannot block the bind-and-pidfile
            # readiness path. The launcher's TCP+pidfile probe has a fixed
            # budget; a cold ONNX model load (especially first-run download)
            # can exceed it and would otherwise fail auto-start hard. First
            # real recall/write may briefly wait on a model lock if warmup
            # hasn't finished — acceptable; orphan-proc accumulation from a
            # failed launcher is the worse outcome.
            if not _lock_state.snapshot().locked:
                import threading as _warmup_threading
                _warmup_threading.Thread(
                    target=_pkg._preflight_warmup,
                    name='daecore-warmup',
                    daemon=True,
                ).start()

            # Idle-shutdown watcher — wakes every 60s, calls `os._exit(0)` when
            # `(now - last_request_at) > idle_timeout` AND no in-flight requests.
            # The server module exposes `_last_request_at` + `_active_request_count`
            # for this purpose (added in the same commit as `run_http`).
            if idle_timeout > 0:
                _pkg._start_idle_watcher(idle_timeout, pidfile)

            # Heartbeat thread — writes wall-clock timestamp every 60s so downstream
            # tooling can compute offline duration without querying the daemon.
            last_seen_path = _default_last_seen_path()
            last_seen_path.parent.mkdir(parents=True, exist_ok=True)
            _pkg._start_heartbeat(last_seen_path)
            lifecycle_watcher_stop = _pkg._start_lifecycle_watcher(
                pidfile,
                baseline_doc=_daemon_authority_doc,
            )
            if not _lock_state.snapshot().locked:
                try:
                    _pkg._start_scheduler(config=_daemon_cfg or _pkg._load_config(args))
                except Exception as exc:  # noqa: BLE001 — background tasks must not block serve
                    term.step(
                        'warn', 'scheduler startup skipped', detail=str(exc),
                        stream=sys.stderr,
                    )

            # Reconciler loop — dispatches every registered reconciler
            # at the cadence resolved from env or default. The chain
            # integrity reconciler routes through BreachWatcher so any
            # detected break persists the recall-refuse sentinel; the
            # recall path reads the sentinel on every request, so the
            # writer side must run in production for the breach gate to
            # carry meaning. Startup failure must not block serve.
            if not _lock_state.snapshot().locked:
                try:
                    from daecore.paths import home as _resolve_daecore_home
                    _reconciler_home = (
                        _resolve_doctor_home(_daemon_cfg or _pkg._load_config(args))
                        or _resolve_daecore_home()
                    )
                    _pkg._start_reconciler_loop(
                        home=_reconciler_home,
                        master_key=_master_key,
                    )
                except Exception as exc:  # noqa: BLE001 — background tasks must not block serve
                    term.step(
                        'warn', 'reconciler loop startup skipped', detail=str(exc),
                        stream=sys.stderr,
                    )

            # Auto-reconcile executor — converges drift the boot pass detected
            # (schema/embedder/classifier), daemon-side and serialized under
            # `reconcile.lock`. Always-on (a core lifecycle guarantee, not a
            # maintenance opt-in); best-effort startup like the loops above.
            if not _lock_state.snapshot().locked:
                try:
                    _pkg._start_convergence_executor(args, _daemon_cfg or _pkg._load_config(args))
                except Exception as exc:  # noqa: BLE001 — background tasks must not block serve
                    term.step(
                        'warn', 'convergence executor startup skipped', detail=str(exc),
                        stream=sys.stderr,
                    )

            # Pidfile is written inside a startup thread that polls until the port is
            # actually bound. This ensures the launcher never reads a pidfile pointing
            # at a daemon that hasn't finished booting — the ownership check in
            # `_daemon_alive_and_trusted` only succeeds after the port is live.
            # `config` records the daemon's effective config IDENTITY (the global
            # registry path when registered, else the authority content hash) —
            # the singleton-attach key both this daemon and the launcher compare
            # against.
            _config_path = _effective_config_identity()
            _runtime_python = _os.environ.get('__PYVENV_LAUNCHER__') or sys.executable
            # Publish the daemon's EFFECTIVE per-tool timeout (env > config >
            # default) so the native-free relay can size its HTTP read timeout a
            # buffer ABOVE it. The relay imports zero daecore and cannot read the
            # config itself; without this field it falls back to env/default and
            # a config-only timeout bump would make a long-but-alive tool trip
            # the relay's unreachable path. Resolved via the SAME function the
            # tool runtime uses, so the two can never diverge.
            try:
                from daecore.server.tool_runtime import _resolve_timeout_seconds
                _tool_timeout = _resolve_timeout_seconds()
            except Exception:  # noqa: BLE001 — pidfile must stay best-effort
                _tool_timeout = None
            pidfile_data = {
                'pid': _os.getpid(),
                'host': host,
                'port': port,
                'started_at': _time.time(),
                'idle_timeout_sec': idle_timeout,
                'tool_timeout_sec': _tool_timeout,
                'version': _pkg._daecore_version(),
                'runtime_fingerprint': runtime_fingerprint(),
                'python_executable': _runtime_python,
                'config': _config_path,
            }
            if _runtime_python != sys.executable:
                pidfile_data['process_executable'] = sys.executable

            def _write_pidfile_after_bind():
                import socket as _sock
                import time as _t
                try:
                    deadline = _t.monotonic() + 30.0
                    bound = False
                    while _t.monotonic() < deadline:
                        try:
                            with _sock.create_connection((host, port), timeout=1.0):
                                bound = True
                                break
                        except OSError:
                            _t.sleep(0.1)
                    if not bound:
                        # The port never came live within the bind window — the daemon
                        # is non-functional. Publishing a pidfile here would advertise a
                        # daemon that isn't serving; consumers already treat a TCP-dead
                        # pidfile as stale, but not writing one is strictly cleaner.
                        term.step(
                            'warn', f'{host}:{port} was not live within 30s',
                            detail='skipping pidfile write', stream=sys.stderr,
                        )
                        return
                    pidfile.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        # Write-then-rename for atomicity — a launcher reading the
                        # pidfile mid-write must never see a partial JSON document.
                        tmp = pidfile.with_suffix('.tmp')
                        tmp.write_text(_json.dumps(pidfile_data, indent=2, default=str))
                        tmp.replace(pidfile)
                    except OSError as e:
                        term.step(
                            'warn', f'cannot write pidfile {pidfile}', detail=str(e),
                            stream=sys.stderr,
                        )
                finally:
                    # This closes the startup-vs-uninstall race: maintenance
                    # cannot begin until bind/pidfile publication settles, and
                    # the running daemon does not hold this external lease for
                    # its lifetime.
                    startup_lease.release()

            import threading as _threading
            _threading.Thread(
                target=_write_pidfile_after_bind,
                name='daecore-pidfile-writer',
                daemon=True,
            ).start()

            try:
                from daecore.server import run_http
                run_http(host=host, port=port)
            finally:
                try:
                    lifecycle_watcher_stop.set()
                except (AttributeError, TypeError):
                    pass
                try:
                    pidfile.unlink(missing_ok=True)
                except OSError:
                    pass
    except LockHeldError:
        # Another daemon is in the bind/startup window. Exit cleanly so the
        # launcher's wait-for-pidfile retry resolves against the live daemon
        # without producing a confusing OSError.
        term.step(
            'info', 'another daemon instance owns startup',
            detail=f'{_lock_path} is held; exiting', stream=sys.stderr,
        )
        return exit_codes.OK
    finally:
        if _daemon_config_pinned:
            from daecore.config.loader import _pin_daemon_config

            _pin_daemon_config(None)


def _default_pidfile_path():
    """Default daemon pidfile: $DAECORE_HOME/daemon.pid or ~/.daecore/daemon.pid.

    Co-locates with the queries.jsonl / memory store written by the
    server, so a `cat ~/.daecore/daemon.pid` doctor check just works.
    """
    from daecore.paths import home
    return home() / 'daemon.pid'


def _default_last_seen_path():
    """Heartbeat file: $DAECORE_HOME/daemon.last_seen or ~/.daecore/daemon.last_seen."""
    from daecore.paths import home
    return home() / 'daemon.last_seen'


def _effective_config_identity():
    """Config identity for the daemon pidfile + singleton-attach check.

    The singleton belongs to one installation home, not to one revision or
    registry state. Always naming the authority path keeps the identity stable
    across valid edits and the first absorb while still distinguishing two
    installations that contend for the same port.
    """
    from daecore.config.authority import authority_config_path

    return str(authority_config_path())


def _check_singleton(host: str, port: int, pidfile: Path) -> int | None:
    """Check whether a daemon is already running on host:port.

    Reads the pidfile and validates the running daemon's ownership.
    Returns an exit code to short-circuit `cmd_serve`, or None to continue.

    Exit codes:
      0 — daemon already running with matching interpreter + config; nothing to do.
      2 — pidfile claims a different interpreter or config; manual intervention needed.
      None — no valid daemon found; proceed with clean start.
    """
    import json as _json
    import os as _os
    import socket as _socket

    try:
        data = _json.loads(pidfile.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None  # absent or corrupt — clean start

    try:
        pid = int(data['pid'])
        claimed_host = str(data['host'])
        claimed_port = int(data['port'])
    except (KeyError, TypeError, ValueError):
        return None  # unreadable shape — treat as stale

    # Check process liveness
    alive = False
    if pid > 0:
        if _os.name == 'nt':
            import ctypes as _ctypes
            kernel32 = _ctypes.WinDLL('kernel32', use_last_error=True)
            handle = kernel32.OpenProcess(0x1000, False, pid)
            if handle:
                kernel32.CloseHandle(handle)
                alive = True
            elif _ctypes.get_last_error() == 5:
                alive = True
        else:
            try:
                _os.kill(pid, 0)
                alive = True
            except PermissionError:
                alive = True
            except OSError:
                pass

    if not alive:
        return None  # stale pidfile — clean start

    # Check interpreter match
    claimed_python = data.get('python_executable')
    if claimed_python:
        try:
            same_env = Path(claimed_python).expanduser().resolve() == Path(sys.executable).expanduser().resolve()
            if not same_env and _os.name == 'nt':
                # pythonw.exe vs python.exe in same dir counts as same env
                cp = Path(claimed_python).expanduser()
                lp = Path(sys.executable).expanduser()
                python_bins = {'python.exe', 'pythonw.exe'}
                if cp.name.lower() in python_bins and lp.name.lower() in python_bins:
                    try:
                        same_env = cp.resolve().parent == lp.resolve().parent
                    except OSError:
                        same_env = cp.parent == lp.parent
        except OSError:
            same_env = False
    else:
        same_env = True  # no executable recorded — treat as match

    # Check installation-authority path, not revision: the running observer
    # owns live saves, so an edit must not make the same home look foreign.
    claimed_config = data.get('config')
    expected_config = _effective_config_identity()
    if expected_config and claimed_config:
        try:
            config_match = (
                Path(claimed_config).expanduser().resolve()
                == Path(expected_config).expanduser().resolve()
            )
        except OSError:
            config_match = str(claimed_config) == str(expected_config)
    else:
        config_match = True  # one or both absent — no conflict to declare

    if not same_env or not config_match:
        term.step(
            'fail', 'pidfile claims a different interpreter or config',
            detail=f'refusing to start; manually clear {pidfile} to override',
            stream=sys.stderr,
        )
        return 2

    # Check TCP liveness — is the daemon actually serving?
    tcp_alive = False
    try:
        with _socket.create_connection((claimed_host, claimed_port), timeout=2.0):
            tcp_alive = True
    except OSError:
        pass

    if tcp_alive and claimed_host == host and claimed_port == port:
        term.step(
            'info', 'daemon already running',
            detail=f'{claimed_host}:{claimed_port} (pid {pid}); exiting',
            stream=sys.stdout,
        )
        return 0

    # Pidfile present but TCP dead — stale; proceed
    return None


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
                tmp = last_seen_path.with_suffix('.tmp')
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


def _start_idle_watcher(idle_timeout_sec, pidfile):
    """Spawn the daemon idle-shutdown watcher thread.

    Reads `daecore.server._last_request_at` / `_active_request_count`
    every 60s; calls `os._exit(0)` when idle past the timeout AND no
    in-flight requests remain. `os._exit` bypasses `try/finally`, so
    the watcher unlinks the pidfile itself — a stale pidfile would
    fool the launcher's TCP probe into proxying to a dead port.
    """
    import os as _os
    import threading as _threading
    import time as _time

    from daecore import server as _server

    def _watch():
        _time.sleep(max(60, idle_timeout_sec // 6))
        while True:
            now = _time.monotonic()
            last = getattr(_server, '_last_request_at', None) or 0.0
            active = getattr(_server, '_active_request_count', 0)
            idle_for = now - last if last else now
            if idle_for >= idle_timeout_sec and active == 0:
                term.step(
                    'info', 'daemon idle timeout reached',
                    detail=(
                        f'{idle_for:.0f}s > {idle_timeout_sec}s; exiting. The '
                        'launcher will respawn on the next client call'
                    ),
                    stream=sys.stderr,
                )
                try:
                    pidfile.unlink(missing_ok=True)
                except OSError:
                    pass
                _os._exit(0)
            _time.sleep(60)

    t = _threading.Thread(target=_watch, name='daecore-idle-watcher', daemon=True)
    t.start()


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
    import os as _os

    from daecore.daemon.drain import get_controller
    from daecore.sentinel.lifecycle import sentinel_state

    global _lifecycle_indeterminate_warned
    try:
        state = sentinel_state(scope='user')
    except Exception:  # noqa: BLE001 - an unreadable lifecycle fence reads as indeterminate
        state = 'indeterminate'
    if state != 'disabled':
        if state == 'indeterminate':
            if not _lifecycle_indeterminate_warned:
                _lifecycle_indeterminate_warned = True
                term.step(
                    'warn',
                    'lifecycle sentinel unreadable',
                    detail='background mutations stay fenced until it can be read',
                    stream=sys.stderr,
                )
        else:
            _lifecycle_indeterminate_warned = False
        return False

    controller = get_controller()
    controller.request_drain()
    controller.wait_for_drain()
    # ``os._exit`` skips ``run_http``'s ``finally``, so the watchers and
    # change queues must be stopped here — otherwise a queue worker can die
    # mid-delta under ``_rebuild_lock`` with its buffered work unaccounted.
    try:
        from daecore.server.watcher import _stop_file_watchers

        _stop_file_watchers()
    except Exception:  # noqa: BLE001 - shutdown must reach the exit either way
        pass
    try:
        pidfile.unlink(missing_ok=True)
    except OSError:
        pass
    (exit_process or _os._exit)(0)
    return True


def _start_lifecycle_watcher(pidfile, *, baseline_doc=None):
    """Observe the durable user sentinel for the lifetime of the daemon."""
    import threading as _threading

    stop_event = _threading.Event()
    observer_slot: list = []

    def _watch() -> None:
        while not stop_event.is_set():
            if _shutdown_daemon_if_lifecycle_fenced(pidfile):
                return
            # Workspace availability reconciliation rides the same poll: a
            # `daecore enable <workspace>` or a previously offline root
            # returning schedules its watch and queues the canonical cached
            # rebuild without a daemon restart. The quiet cost is one registry
            # stat plus one directory-presence stat per enabled workspace.
            try:
                from daecore.server.watcher import (
                    reconcile_workspace_availability,
                )

                reconcile_workspace_availability(
                    on_available=(
                        observer_slot[0].dispatch_scope
                        if observer_slot and observer_slot[0] is not None
                        else None
                    ),
                )
            except Exception:  # noqa: BLE001 - reconciliation must not kill the poller
                pass
            # The configuration authority rides the same one-second tick:
            # stable saves classify and reconcile, invalid saves pause,
            # absence restores from the recovery copy. A failed construction
            # retries on the next tick, while a poll failure keeps the observer
            # (and its stable-save baseline) alive. The boot path alone owns
            # the runtime-config stamp.
            if not observer_slot:
                try:
                    from daecore.server.config_observer import (
                        start_config_observer,
                    )

                    observer_slot.append(
                        start_config_observer(baseline_doc=baseline_doc)
                    )
                except Exception:  # noqa: BLE001 - construction retries next tick
                    pass
            if observer_slot and observer_slot[0] is not None:
                try:
                    observer_slot[0].poll()
                except Exception:  # noqa: BLE001 - observation must not kill the poller
                    pass
            stop_event.wait(1.0)

    _threading.Thread(
        target=_watch,
        name='daecore-lifecycle-watcher',
        daemon=True,
    ).start()
    return stop_event
