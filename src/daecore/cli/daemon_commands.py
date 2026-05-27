"""Daemon, lifecycle, status, update, and doctor CLI commands."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from daecore import envconf
from daecore.cli.common import _load_config
from daecore.daemon.identity import runtime_fingerprint


def _render_lifecycle_results(label: str, results) -> int:
    """Pretty-print SentinelResult rows; return exit code."""
    if not results:
        print(f'{label}: no scope applied (project scope skipped because no project root was supplied)')
        return 0
    print(label)
    errors = 0
    for r in results:
        print(f'  [{r.status:18s}] {r.scope:8s} {r.target_path}  — {r.detail}')
        if r.status == 'error':
            errors += 1
    return 1 if errors else 0


def cmd_disable(args):
    """Toggle Daecore hook + MCP activity OFF without removing files.

    Durable disable sentinel file at `~/.daecore/disabled` (user scope) or
    `<project>/.daecore/disabled` (project scope). Memory store untouched.
    Reverse with `daecore enable`.
    """
    from daecore.sentinel.lifecycle import disable as lifecycle_disable

    project_root = Path(getattr(args, 'project_root', None) or Path.cwd()).resolve()
    scope = getattr(args, 'scope', 'user')
    dry_run = bool(getattr(args, 'dry_run', False))
    reason = getattr(args, 'reason', None)

    results = lifecycle_disable(
        scope=scope,
        project_root=project_root,
        reason=reason,
        dry_run=dry_run,
    )
    label = 'daecore disable (dry-run)' if dry_run else 'daecore disable'
    return _render_lifecycle_results(label, results)


def cmd_enable(args):
    """Re-enable Daecore hooks + MCP server by removing the disable sentinel.

    Inverse of `daecore disable`. Idempotent on already-enabled scopes.
    """
    from daecore.sentinel.lifecycle import enable as lifecycle_enable

    project_root = Path(getattr(args, 'project_root', None) or Path.cwd()).resolve()
    scope = getattr(args, 'scope', 'user')
    dry_run = bool(getattr(args, 'dry_run', False))

    results = lifecycle_enable(
        scope=scope,
        project_root=project_root,
        dry_run=dry_run,
    )
    label = 'daecore enable (dry-run)' if dry_run else 'daecore enable'
    return _render_lifecycle_results(label, results)


def cmd_version(args):
    """Print the daecore version + last N hot-swap upgrades.

    Reads upgrade events from ``~/.daecore/daemon_events.jsonl`` so the
    operator can see which side-by-side venvs landed and when, without
    chasing pipx logs.  Doctor stays silent on healthy upgrades; this
    surface is the explicit "what happened recently" view.
    """
    from daecore.daemon.auto_update import read_upgrade_history

    print(f'daecore {_daecore_version()}')
    limit = int(getattr(args, 'limit', 5) or 5)
    history = read_upgrade_history(limit=limit)
    if not history:
        print('  no auto-update events recorded')
        return 0
    print('  recent upgrades (newest first):')
    for record in history:
        ts = record.get('timestamp', '?')
        ver = record.get('target_version', '?')
        print(f'    {ts}  →  {ver}')
    return 0


def cmd_update(args):
    """Toggle auto-update on or off by writing ``[update].auto`` to daecore.toml.

    `--disable` writes ``auto = false``; `--enable` writes ``auto = true``.
    The env var ``DAECORE_AUTO_UPDATE`` always wins over this config value
    so an operator can temporarily disable mid-session without rewriting
    the file.
    """
    from daecore.daemon.update_config import set_auto_update

    project_root = Path(getattr(args, 'project_root', None) or Path.cwd()).resolve()
    if getattr(args, 'enable', False):
        enabled = True
    elif getattr(args, 'disable', False):
        enabled = False
    else:
        print('ERROR: daecore update requires --enable or --disable', file=sys.stderr)
        return 2
    changed_path = set_auto_update(project_root=project_root, enabled=enabled)
    state = 'enabled' if enabled else 'disabled'
    print(f'daecore update: auto-update {state} ({changed_path})')
    return 0


def cmd_status(args):
    """Report per-scope enabled/disabled state + memory-store presence.

    Read-only.  `--live` switches to an htop-style refresh-every-1s view
    of the daemon's operational surface sourced from `/health` plus
    on-disk fallback artifacts.  Plain `daecore status` keeps the
    lifecycle disabled/enabled view; `--json` emits the same shape
    machine-readably.
    """
    if getattr(args, 'live', False):
        from daecore.doctor.live_status import run_live
        refresh_sec = float(getattr(args, 'refresh', 1.0) or 1.0)
        return run_live(refresh_sec=refresh_sec)

    from daecore.sentinel.lifecycle import status as lifecycle_status

    project_root = Path(getattr(args, 'project_root', None) or Path.cwd()).resolve()
    report = lifecycle_status(project_root=project_root)

    if getattr(args, 'json', False):
        import json as _json
        payload = {
            'user': {
                'disabled': report.user_disabled,
                'sentinel_path': str(report.user_sentinel),
            },
            'project': {
                'disabled': report.project_disabled,
                'sentinel_path': str(report.project_sentinel) if report.project_sentinel else None,
                'project_root': str(project_root),
            },
            'daecore_home': str(report.daecore_home),
            'memory_store_present': report.memory_store_present,
            'notes': report.notes,
        }
        print(_json.dumps(payload, indent=2))
        return 0

    print('daecore status')
    print(f'  daecore_home:           {report.daecore_home}')
    print(f'  memory_store_present: {report.memory_store_present}')
    user_label = 'DISABLED' if report.user_disabled else 'enabled'
    print(f'  user scope:           {user_label}  ({report.user_sentinel})')
    if report.project_sentinel is not None:
        project_label = 'DISABLED' if report.project_disabled else 'enabled'
        print(f'  project scope:        {project_label}  ({report.project_sentinel})')
    for note in report.notes:
        print(f'  note: {note}')
    return 0

def _resolve_idle_timeout(argparse_default: int) -> int:
    """Resolve idle-timeout with env > daecore.toml [daemon] > argparse default.

    Precedence (highest to lowest):
      1. DAECORE_IDLE_TIMEOUT_SEC environment variable
      2. [daemon].idle_timeout_sec in daecore.toml
      3. argparse default (28800 = 8h)
    Value 0 disables idle shutdown regardless of source.
    """
    import os as _os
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
            print(
                f"WARN: DAECORE_IDLE_TIMEOUT_SEC={raw!r} is not an integer; "
                f"falling back to daecore.toml / argparse default.",
                file=sys.stderr,
            )
    try:
        cfg = _load_config(None)
        if cfg.daemon.idle_timeout_sec is not None:
            return cfg.daemon.idle_timeout_sec
    except Exception:
        pass
    return argparse_default


def bootstrap_master_key(config) -> bytes | None:
    """Resolve the operator master key at daemon startup.

    Returns the raw 32-byte master key on success, or ``None`` when
    encryption-at-rest is disabled (the default until the operator opts
    in). Raises :class:`KeystoreUnavailableError` when encryption is
    enabled but no keystore backend can deliver a key — daemon must
    refuse to start in that branch.

    The returned bytes live in the daemon's process RSS only; they are
    NEVER written to disk by this function (the keychain entry is the
    only durable copy). Per-project keys derive lazily on first access
    via :func:`derive_project_key`.

    Separating this helper out of ``cmd_serve`` makes the test surface
    legible — test_serve_master_key_bootstrap.py exercises this directly
    rather than spinning up the whole daemon.
    """
    # Import the module (not the symbols) so monkeypatching
    # ``sqlcipher_keystore.resolve_key`` in tests intercepts the call —
    # ``from X import resolve_key`` would rebind the local name and
    # bypass the patch.
    from daecore.security import sqlcipher_keystore as _keystore

    required = _keystore.encryption_enabled(config=config)
    if not required:
        # Encryption-at-rest opt-out path: daemon starts with no master
        # key. JSONL backend remains the default; no SqlcipherBackend
        # is constructed.
        return None
    verdict = _keystore.resolve_key(
        config=config, encryption_required=required,
    )
    # resolve_key raises KeystoreUnavailableError on the machine-derived
    # tier when encryption is required and the operator has not enabled
    # the explicit weak override; let it propagate so cmd_serve fails
    # fast with the operator-visible message.
    if verdict.key is None:
        from daecore.security.sqlcipher_keystore import KeystoreUnavailableError
        raise KeystoreUnavailableError(
            'daemon refuses to start: keystore returned no key. '
            f'verdict.backend={verdict.backend.value}; '
            f'warning={verdict.warning!r}'
        )
    return verdict.key


def derive_project_key(master_key: bytes, project_id: str) -> bytes:
    """Derive a per-project SQLCipher key from the master via HKDF.

    Salt is the project id (ASCII bytes); info string pins the protocol
    version. Deterministic: same (master, project_id) pair always
    yields the same 32-byte project key, so the daemon can re-derive
    on restart without persisting any intermediary.
    """
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF

    if not isinstance(master_key, bytes | bytearray):
        raise TypeError('master_key must be bytes-like')
    if len(master_key) != 32:
        raise ValueError(
            f'master_key must be 32 bytes; got {len(master_key)}'
        )
    if not project_id:
        raise ValueError('project_id must be a non-empty string')
    hkdf = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=project_id.encode('utf-8'),
        info=b'daecore-ecs-project-key-v1',
    )
    return hkdf.derive(bytes(master_key))


class _ProjectKeyCache:
    """Thread-safe lazy cache of derived project keys for daemon lifetime.

    Cache is in-process only; the keys never persist to disk. Held in
    a module-level singleton so the daemon hot path (recall, remember)
    can derive once per process-life per project.
    """

    def __init__(self) -> None:
        self._master_key: bytes | None = None
        self._cache: dict[str, bytes] = {}
        self._lock = __import__('threading').RLock()

    def set_master(self, master_key: bytes | None) -> None:
        with self._lock:
            self._master_key = master_key
            # Master rotation MUST invalidate per-project derivations.
            self._cache.clear()

    def get_project_key(self, project_id: str) -> bytes:
        with self._lock:
            if self._master_key is None:
                raise RuntimeError(
                    'project key requested before master key bootstrap; '
                    'call bootstrap_master_key(config) first.'
                )
            cached = self._cache.get(project_id)
            if cached is not None:
                return cached
            derived = derive_project_key(self._master_key, project_id)
            self._cache[project_id] = derived
            return derived

    def has_master(self) -> bool:
        with self._lock:
            return self._master_key is not None

    def clear(self) -> None:
        with self._lock:
            self._master_key = None
            self._cache.clear()


# Module-level singleton — accessed by the daemon hot path; tests rely
# on the explicit clear() handle.
_PROJECT_KEY_CACHE = _ProjectKeyCache()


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
        print(
            f"daecore daemon: pre-flight embedder warmup skipped ({exc})",
            file=sys.stderr,
        )


def cmd_serve(args):
    """`daecore serve` — run the MCP server as a singleton HTTP daemon.

    Localhost-bind is enforced unless `--allow-remote` is explicit:
    the daemon has no auth/CSRF and exposes the full write surface
    (`remember`, conflict tools), so a non-loopback bind on an
    untrusted network leaks durable agent memory.

    Idle shutdown: self-exits after `--idle-timeout-sec` with no
    in-flight requests so the host doesn't hold an idle ONNX model.
    The auto-spawn launcher resurrects on the next client call.

    Transport is `streamable-http`; clients reach the same MCP tool
    surface via `http://<host>:<port>/mcp` (see FastMCP settings
    `streamable_http_path`).
    """
    import json as _json
    import os as _os
    import socket as _socket
    import time as _time

    host = args.host
    port = args.port
    idle_timeout = _resolve_idle_timeout(args.idle_timeout_sec)

    pidfile = Path(args.pidfile).expanduser() if args.pidfile else _default_pidfile_path()

    # Singleton guard — must run before the bind probe so that a pre-existing
    # daemon owning the port produces a clean exit rather than an OSError.
    rc = _check_singleton(host, port, pidfile)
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
    try:
        with acquire_exclusive(_lock_path):
            # Master key bootstrap — runs before the bind probe so a
            # keystore-unreachable failure short-circuits the daemon
            # start with the operator-visible
            # F-encstore-keychain-unreachable-at-startup error before
            # any pidfile or socket allocation.
            try:
                _bootstrap_cfg = _load_config(args)
            except Exception:
                _bootstrap_cfg = None
            from daecore.security.sqlcipher_keystore import KeystoreUnavailableError
            try:
                _master_key = bootstrap_master_key(_bootstrap_cfg)
            except KeystoreUnavailableError as exc:
                print(
                    f"ERROR: daecore daemon refuses to start — {exc}",
                    file=sys.stderr,
                )
                raise SystemExit(2) from None
            # In-process cache; per-project keys derive lazily on first
            # access. None master means encryption-at-rest is OFF; the
            # daemon stays on the JSONL backend.
            _PROJECT_KEY_CACHE.set_master(_master_key)

            if host not in ('127.0.0.1', 'localhost', '::1'):
                if not getattr(args, 'allow_remote', False):
                    print(
                        f"ERROR: refusing to bind Daecore daemon outside localhost ({host}). "
                        f"The daemon has no auth/CSRF and exposes the full memory + write "
                        f"surface. Pass --allow-remote only on a trusted dev network.",
                        file=sys.stderr,
                    )
                    raise SystemExit(2)
                print(
                    f"WARNING: binding outside localhost ({host}). Daecore daemon is "
                    f"single-user; auth and CSRF are intentionally absent.",
                    file=sys.stderr,
                )

            # Fail-fast bind check — otherwise FastMCP can swallow OSError deep
            # in uvicorn and leave a stale pidfile pointing at a dead daemon.
            probe = _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM)
            probe.setsockopt(_socket.SOL_SOCKET, _socket.SO_REUSEADDR, 1)
            try:
                probe.bind((host, port))
            except OSError as e:
                print(
                    f"ERROR: cannot bind {host}:{port} — {e}. "
                    f"Another Daecore daemon may already be running; "
                    f"check the pidfile and use `taskkill /PID <pid>` to stop it.",
                    file=sys.stderr,
                )
                raise SystemExit(2) from None
            finally:
                probe.close()

            print(
                f"daecore daemon: pid={_os.getpid()} bind=http://{host}:{port}/mcp "
                f"idle_timeout={idle_timeout}s pidfile={pidfile}",
                file=sys.stderr,
            )

            # Embedder warmup runs on a background thread so it cannot block the
            # bind-and-pidfile readiness path. The launcher's TCP+pidfile probe
            # has a fixed budget; a cold ONNX model load (especially first-run
            # download) can exceed it and would otherwise fail auto-start hard.
            # First real recall may briefly wait on the model lock if warmup
            # hasn't finished — acceptable; orphan-proc accumulation from a
            # failed launcher is the worse outcome.
            import threading as _warmup_threading
            _warmup_threading.Thread(
                target=_preflight_embed_warmup,
                name='daecore-warmup',
                daemon=True,
            ).start()

            # Idle-shutdown watcher — wakes every 60s, calls `os._exit(0)` when
            # `(now - last_request_at) > idle_timeout` AND no in-flight requests.
            # The server module exposes `_last_request_at` + `_active_request_count`
            # for this purpose (added in the same commit as `run_http`).
            if idle_timeout > 0:
                _start_idle_watcher(idle_timeout, pidfile)

            # Heartbeat thread — writes wall-clock timestamp every 60s so downstream
            # tooling can compute offline duration without querying the daemon.
            last_seen_path = _default_last_seen_path()
            last_seen_path.parent.mkdir(parents=True, exist_ok=True)
            _start_heartbeat(last_seen_path)
            try:
                _start_scheduler(config=_load_config(args))
            except Exception as exc:  # noqa: BLE001 — background tasks must not block serve
                print(
                    f"daecore daemon: scheduler startup skipped ({exc})",
                    file=sys.stderr,
                )

            # Pidfile is written inside a startup thread that polls until the port is
            # actually bound. This ensures the launcher never reads a pidfile pointing
            # at a daemon that hasn't finished booting — the ownership check in
            # `_daemon_alive_and_trusted` only succeeds after the port is live.
            # All values must be JSON-serializable. `envconf.get('DAECORE_CONFIG')`
            # returns a Path (registry type=Path), which json.dumps cannot encode —
            # stringify at construction time. The `default=str` on the dumps call
            # below is belt-and-suspenders for any future Path-typed fields, but
            # explicit conversion here keeps the pidfile schema stable.
            _config_path = envconf.get('DAECORE_CONFIG')
            pidfile_data = {
                'pid': _os.getpid(),
                'host': host,
                'port': port,
                'started_at': _time.time(),
                'idle_timeout_sec': idle_timeout,
                'version': _daecore_version(),
                'runtime_fingerprint': runtime_fingerprint(),
                'python_executable': sys.executable,
                'config': str(_config_path) if _config_path is not None else None,
            }

            def _write_pidfile_after_bind():
                import socket as _sock
                import time as _t
                deadline = _t.monotonic() + 30.0
                while _t.monotonic() < deadline:
                    try:
                        with _sock.create_connection((host, port), timeout=1.0):
                            break
                    except OSError:
                        _t.sleep(0.1)
                pidfile.parent.mkdir(parents=True, exist_ok=True)
                try:
                    # Write-then-rename for atomicity — a launcher reading the
                    # pidfile mid-write must never see a partial JSON document.
                    tmp = pidfile.with_suffix('.tmp')
                    tmp.write_text(_json.dumps(pidfile_data, indent=2, default=str))
                    tmp.replace(pidfile)
                except OSError as e:
                    print(f"WARN: cannot write pidfile {pidfile}: {e}", file=sys.stderr)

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
                    pidfile.unlink(missing_ok=True)
                except OSError:
                    pass
    except LockHeldError:
        # Another daemon is in the bind/startup window. Exit cleanly so the
        # launcher's wait-for-pidfile retry resolves against the live daemon
        # without producing a confusing OSError.
        print(
            f"daecore daemon: another instance holds {_lock_path}; exiting.",
            file=sys.stderr,
        )
        return 0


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

    # Check config match
    claimed_config = data.get('config')
    expected_config = envconf.get('DAECORE_CONFIG')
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
        print(
            f"daecore daemon: pidfile claims a different interpreter / config — "
            f"refusing to start; manually clear {pidfile} to override.",
            file=sys.stderr,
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
        print(
            f"daecore daemon: already running at {claimed_host}:{claimed_port} "
            f"(pid {pid}) — exiting.",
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


def _start_scheduler(
    *,
    config=None,
    stop_event=None,
    wake_sec: float = 300.0,
):
    """Start daemon background task scheduling when auto-update is enabled."""
    import threading as _threading
    import time as _time

    from daecore.daemon.auto_update import (
        DEFAULT_POLL_INTERVAL_SEC,
        auto_update_enabled,
        run_auto_update_check,
    )
    from daecore.daemon.scheduler import Scheduler, default_state_path

    if config is None:
        config = _load_config(None)
    if not auto_update_enabled(config=config):
        return None

    scheduler = Scheduler(default_state_path())
    scheduler.register(
        'auto_update_poll',
        DEFAULT_POLL_INTERVAL_SEC,
        lambda: run_auto_update_check(config=config),
    )
    scheduler.replay_overdue()

    def _loop():
        cadence = max(1.0, min(float(wake_sec), float(DEFAULT_POLL_INTERVAL_SEC)))
        while True:
            if stop_event is not None and stop_event.is_set():
                return
            _time.sleep(cadence)
            if stop_event is not None and stop_event.is_set():
                return
            scheduler.replay_overdue()

    t = _threading.Thread(target=_loop, name='daecore-scheduler', daemon=True)
    t.start()
    return scheduler


def _daecore_version():
    """Best-effort version string for pidfile diagnostics."""
    try:
        from daecore._version import __version__
        return __version__
    except ImportError:
        return 'unknown'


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
                print(
                    f"daecore daemon: idle {idle_for:.0f}s > {idle_timeout_sec}s, exiting "
                    f"(launcher will respawn on next client call).",
                    file=sys.stderr,
                )
                try:
                    pidfile.unlink(missing_ok=True)
                except OSError:
                    pass
                _os._exit(0)
            _time.sleep(60)

    t = _threading.Thread(target=_watch, name='daecore-idle-watcher', daemon=True)
    t.start()

def cmd_doctor(args):
    """Run health checks on the install + workspace and surface anything broken.

    Exit code: 1 if any FAIL, 0 otherwise (WARN does not fail). Designed
    to be the first thing an AI agent runs after `daecore init` to validate
    the setup, and the first thing a human runs when retrieval feels off.
    """
    from daecore.doctor.checks import (
        report as doctor_report,
    )
    from daecore.doctor.checks import (
        run_all_checks,
        run_fix,
        status_summary,
    )

    try:
        config = _load_config(args)
    except Exception as e:
        if getattr(args, 'json', False):
            print(json.dumps({
                'status': 'fail',
                'summary': {'ok': 0, 'warn': 0, 'fail': 1, 'skip': 0},
                'checks': [
                    {'name': 'config', 'status': 'FAIL', 'message': str(e)},
                ],
                'memory': None,
            }, indent=2))
            return 1
        print(f"FAIL config: {e}")
        print("\nCould not load daecore.toml. Fix the config error before re-running.")
        return 1

    project_root = Path(getattr(args, 'project_root', None) or Path.cwd()).resolve()
    checks, memory_stats = run_all_checks(config, project_root)

    summary = status_summary(checks)
    fails = summary['fail']
    warns = summary['warn']

    if getattr(args, 'fix', False):
        return run_fix(
            checks=checks,
            memory_stats=memory_stats,
            config=config,
            project_root=project_root,
            yes=bool(getattr(args, 'yes', False)),
            dry_run=bool(getattr(args, 'dry_run', False)),
            emit_json=bool(getattr(args, 'json', False)),
        )

    if getattr(args, 'json', False):
        print(json.dumps(doctor_report(checks, memory_stats), indent=2))
        return 1 if fails else 0

    print("daecore doctor")
    for finding in checks:
        print(f"  [{finding.status:4s}] {finding.name:14s} {finding.message}")
    print()
    if fails:
        print(f"summary: {fails} FAIL, {warns} WARN — fix FAIL items before continuing")
        return 1
    if warns:
        print(f"summary: {warns} WARN — non-blocking; address as needed")
    else:
        print("summary: all checks passed")
    return 0
