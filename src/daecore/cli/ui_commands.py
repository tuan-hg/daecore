"""Console UI CLI command."""
from __future__ import annotations

import sys
import time
from pathlib import Path

from daecore import term
from daecore.cli import exit_codes
from daecore.cli.common import _load_config


def cmd_ui(args):
    """`daecore console` — open Daecore Console in the browser.

    Serves the FastAPI backend on `127.0.0.1:7423` and (when a frontend
    bundle is present at `src/daecore/ui/static/dist/`) opens it in the
    user's default browser.

    Localhost-bind enforced unless `--allow-remote` is explicit. The UI
    was not designed for multi-user use.
    """
    host = args.host
    port = args.port
    if host != '127.0.0.1' and host != 'localhost':
        if not getattr(args, 'allow_remote', False):
            term.step(
                'fail',
                'remote console bind refused',
                detail=(
                    f'{host} is outside localhost; the UI has no auth or CSRF '
                    'protection. Use --allow-remote only on a trusted network'
                ),
                stream=sys.stderr,
            )
            term.fix_hint('daecore console', stream=sys.stderr)
            raise SystemExit(exit_codes.USAGE)
        term.step(
            'warn',
            'remote console bind',
            detail=(
                f'{host} is unsupported; Daecore Console is single-user and '
                'has no auth or CSRF protection'
            ),
            stream=sys.stderr,
        )

    if args.demo:
        try:
            from daecore.observability import query_log
            from daecore.storage.dev_queries import seed_demo_queries

            config = _load_config(args)
            result = seed_demo_queries(config.index_path, query_log.log_path())
            if result.status == 'seeded':
                term.step(
                    'ok',
                    'demo query seed',
                    detail=f'{result.written} synthetic queries; {result.detail}',
                    stream=sys.stderr,
                )
            elif result.status == 'no_index':
                term.step(
                    'warn', 'demo query seed skipped', detail=result.detail,
                    stream=sys.stderr,
                )
                term.fix_hint('daecore refresh', stream=sys.stderr)
            elif result.status == 'no_chunks':
                term.step(
                    'warn', 'demo query seed skipped', detail=result.detail,
                    stream=sys.stderr,
                )
        except OSError as e:
            term.step('warn', 'demo query seed failed', detail=str(e), stream=sys.stderr)

    try:
        import uvicorn  # noqa: F401  — fail fast if [ui] extras missing

        from daecore.ui import create_app
    except ImportError:
        term.step(
            'fail', '`daecore console` requires the [ui] extras',
            stream=sys.stderr,
        )
        term.fix_hint("pip install 'daecore[ui]'", stream=sys.stderr)
        return exit_codes.FAILED

    # `--dev` spawns Vite alongside the backend so HMR + API come up in
    # one command. Browser opens to Vite (`:5173`), which proxies /api
    # and /events to uvicorn (`:7423`). Both processes share lifetime —
    # Ctrl+C takes the whole tree down via _kill_process_tree.
    vite_proc = None
    if args.dev:
        vite_proc = _spawn_vite_dev_server()
        if vite_proc is None:
            return exit_codes.FAILED
        if not _wait_for_port('127.0.0.1', 5173, timeout=20.0):
            term.step(
                'warn', 'Vite did not bind :5173 within 20s',
                detail='the backend will still start; check the pnpm output above',
                stream=sys.stderr,
            )

    # Detect frontend bundle BEFORE opening the browser so a missing
    # bundle doesn't dump the user on the 503 SPA_BUNDLE_MISSING page.
    # `cmd_ui` resolves through src/daecore/cli/ui_commands.py → src/daecore/ui/static/dist.
    # In --dev mode the bundle is irrelevant — Vite serves from source.
    static_dist = Path(__file__).resolve().parents[1] / 'ui' / 'static' / 'dist'
    bundle_present = (static_dist / 'index.html').is_file()
    if not bundle_present and not args.dev:
        term.step(
            'warn', 'Daecore Console frontend bundle is missing',
            detail=f'expected {static_dist}; the API will serve but the dashboard will not',
            stream=sys.stderr,
        )
        term.fix_hint('daecore update --full', stream=sys.stderr)
        term.step(
            'info', 'development build',
            detail='pnpm --prefix ui/console install && pnpm --prefix ui/console build',
            stream=sys.stderr,
        )
        term.step(
            'info', 'development server', detail='daecore console --dev',
            stream=sys.stderr,
        )
        # Don't open the browser to a 503 page — uvicorn still runs the
        # API for any agent/tool that calls /api/* directly.
        args.no_open = True

    app = create_app()
    if args.dev:
        term.step(
            'info', 'starting console development services',
            detail=(
                f'backend http://{host}:{port}/; Vite http://127.0.0.1:5173/ '
                '(proxies /api to backend)'
            ),
            stream=sys.stderr,
        )
    else:
        term.step(
            'info', 'starting Daecore Console', detail=f'http://{host}:{port}/',
            stream=sys.stderr,
        )
    if not args.no_open:
        import webbrowser
        if args.dev:
            # Defer the open until uvicorn has bound :7423 too. Otherwise
            # Vite serves index.html instantly and the first /api hop
            # fails before uvicorn comes up — a noisy cold start.
            import threading
            def _open_when_ready():
                if _wait_for_port('127.0.0.1', port, timeout=10.0):
                    try:
                        webbrowser.open('http://127.0.0.1:5173/')
                    except Exception:  # noqa: BLE001 — best-effort
                        pass
            threading.Thread(target=_open_when_ready, daemon=True).start()
        else:
            try:
                webbrowser.open(f'http://{host}:{port}/')
            except Exception:  # noqa: BLE001 — `webbrowser` is best-effort
                pass

    import uvicorn
    try:
        uvicorn.run(app, host=host, port=port, log_level='warning')
    finally:
        # uvicorn catches SIGINT and exits cleanly, so finally fires on
        # Ctrl+C. atexit alone is unreliable across platforms here.
        if vite_proc is not None:
            _kill_process_tree(vite_proc)
    return exit_codes.OK


def _spawn_vite_dev_server():
    """Start `pnpm dev` in a new process group so the whole tree
    (pnpm shim → node → Vite) can be taken down on backend exit.

    Returns the Popen handle, or None if dev mode is unavailable
    (no ui/console/, no pnpm on PATH) — the caller has already printed
    the reason and should exit non-zero.
    """
    import shutil
    import subprocess

    ui_source = Path(__file__).resolve().parents[3] / 'ui' / 'console'
    if not (ui_source / 'package.json').is_file():
        term.step(
            'fail', '`daecore console --dev` requires the frontend source tree',
            detail=f'{ui_source} is missing', stream=sys.stderr,
        )
        term.fix_hint('daecore console', stream=sys.stderr)
        return None

    pnpm = shutil.which('pnpm')
    if pnpm is None:
        term.step(
            'fail', '`daecore console --dev` needs pnpm on PATH',
            detail='install Node.js and pnpm', stream=sys.stderr,
        )
        term.fix_hint('npm install --global pnpm', stream=sys.stderr)
        return None

    # New process group on both platforms — Vite is a grandchild of the
    # pnpm shim; killing the shim alone strands node/Vite on :5173 and
    # the next `--dev` run fails strict-port. Group kill fixes that.
    kwargs = {'cwd': str(ui_source)}
    if sys.platform == 'win32':
        kwargs['creationflags'] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs['start_new_session'] = True

    term.step(
        'info', 'spawning pnpm dev', detail=str(ui_source), stream=sys.stderr,
    )
    return subprocess.Popen([pnpm, 'dev'], **kwargs)


def _kill_process_tree(proc) -> None:
    """Take down the pnpm/node/Vite tree on backend shutdown. Falls
    through escalating signals (CTRL_BREAK / SIGTERM → terminate → kill)
    so a hung Vite cannot keep :5173 bound after this process exits.
    """
    import os
    import signal as _sig
    import subprocess

    if proc.poll() is not None:
        return
    try:
        if sys.platform == 'win32':
            proc.send_signal(_sig.CTRL_BREAK_EVENT)
        else:
            os.killpg(proc.pid, _sig.SIGTERM)
        try:
            proc.wait(timeout=4)
            return
        except subprocess.TimeoutExpired:
            pass
        proc.terminate()
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
    except (ProcessLookupError, OSError):
        pass


def _wait_for_port(host: str, port: int, timeout: float = 15.0) -> bool:
    """Poll a TCP port until it accepts a connection, or timeout.

    Resolves via getaddrinfo so a hostname like 'localhost' is probed
    against every address family the OS returns (v4 and v6). On Windows
    Vite's default `localhost` binds to ::1 only — an AF_INET-only probe
    falsely times out even when the server is up.

    Used to (a) confirm Vite is up before warning the user, and (b)
    delay the browser open until uvicorn has also bound, so the first
    /api proxy hop doesn't 502 on cold start.
    """
    import socket
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except socket.gaierror:
            return False
        for family, socktype, proto, _canon, sockaddr in infos:
            with socket.socket(family, socktype, proto) as s:
                s.settimeout(0.5)
                try:
                    s.connect(sockaddr)
                    return True
                except OSError:
                    pass
        time.sleep(0.25)
    return False
