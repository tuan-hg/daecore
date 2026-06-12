"""`daecore update` — one-command version promotion.

Composes the whole activation sequence that otherwise takes manual steps:
stop the running daemon, reinstall the package, re-render the workspace's
host templates, and — only when the index schema version actually changed —
rebuild the index.

Self-replacement discipline: this process runs FROM the environment being
upgraded, so its in-memory modules are stale the moment the install lands.
Every post-install step therefore executes as a SUBPROCESS of the freshly
installed executables; nothing after the install step trusts in-process
imports of daecore code.

On Windows the discipline goes one step further: `pipx install --force`
recreates the venv, and the OS refuses to replace `python.exe` or the
console-script launchers while any process runs from them — including THIS
process and the shim chain that spawned it, plus the daemon and any MCP
relay a connected host keeps alive. The install phase therefore hands off
to a generated stdlib-only script executed by the venv's BASE interpreter:
it waits for this process to exit, stops every remaining process running
from the venv, and only then installs and reconciles the workspace. POSIX
replaces busy files by unlink, so the in-process path remains correct there.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

# --- terminal presentation ---------------------------------------------------
# Dependency-free ANSI styling. No cursor repositioning: subprocess output
# (pipx, refresh) streams between step lines, so every line is append-only
# and the transcript stays readable in logs and CI. Colors disable on
# non-TTY output or NO_COLOR.

def _color_enabled() -> bool:
    if os.environ.get('NO_COLOR'):
        return False
    return bool(getattr(sys.stdout, 'isatty', lambda: False)())


def _enable_windows_vt() -> None:
    """Best-effort virtual-terminal enablement for legacy Windows consoles;
    modern Windows Terminal already interprets ANSI."""
    if os.name != 'nt':
        return
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            kernel32.SetConsoleMode(handle, mode.value | 0x0004)
    except Exception:  # noqa: BLE001 — styling is cosmetic, never fatal
        pass


_RESET, _BOLD, _DIM, _CYAN, _GREEN, _RED, _YELLOW = (
    '\x1b[0m', '\x1b[1m', '\x1b[2m', '\x1b[36m', '\x1b[32m', '\x1b[31m', '\x1b[33m',
)


def _c(code: str, text: str) -> str:
    return f'{code}{text}{_RESET}' if _color_enabled() else text


def _fmt_secs(seconds: float) -> str:
    if seconds >= 60:
        m, s = divmod(int(round(seconds)), 60)
        return f'{m}m {s:02d}s'
    return f'{seconds:.1f}s'


class _Step:
    """One upgrade stage: a dim start line, then an append-only ✓/✖ result
    line with elapsed time. Used as a context manager so a raising stage
    always closes its own line before the error propagates."""

    def __init__(self, label: str) -> None:
        self.label = label
        self._t0 = 0.0

    def __enter__(self) -> '_Step':
        import time
        self._t0 = time.monotonic()
        print(_c(_DIM, f'  → {self.label}'), flush=True)
        return self

    def done(self, note: str = '') -> None:
        import time
        elapsed = _fmt_secs(time.monotonic() - self._t0)
        suffix = f' {_c(_DIM, note)}' if note else ''
        print(f'  {_c(_GREEN, "✓")} {self.label}{suffix} {_c(_DIM, elapsed)}', flush=True)

    def skip(self, note: str) -> None:
        print(f'  {_c(_YELLOW, "‒")} {self.label} {_c(_DIM, note)}', flush=True)

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None:
            print(f'  {_c(_RED, "✖")} {self.label} {_c(_RED, "failed")}', flush=True)


# -----------------------------------------------------------------------------


def _venv_root(executable: str | Path | None = None) -> Path:
    """Root of the venv this CLI runs from (parent of Scripts/bin)."""
    exe = Path(executable or sys.executable).resolve()
    return exe.parent.parent


def _is_pipx_venv(venv_root: Path) -> bool:
    """True when the venv layout matches a pipx-managed install
    (.../pipx/venvs/<package>/). Path-shape detection, not pipx metadata —
    it must work even when pipx itself is not importable here."""
    parts = [p.lower() for p in venv_root.parts]
    return 'pipx' in parts and 'venvs' in parts


def _scripts_dir(venv_root: Path) -> Path:
    sub = 'Scripts' if os.name == 'nt' else 'bin'
    return venv_root / sub


def _exe(venv_root: Path, name: str) -> Path:
    suffix = '.exe' if os.name == 'nt' else ''
    return _scripts_dir(venv_root) / f'{name}{suffix}'


def resolve_source(source: str | None) -> str:
    """The pip/pipx install spec: an explicit local tree (validated to look
    like one) or the published package name."""
    if not source:
        return 'daecore'
    src = Path(source).resolve()
    if not (src / 'pyproject.toml').exists():
        raise ValueError(
            f'--source {source} is not an installable tree (no pyproject.toml)'
        )
    return str(src)


@dataclass
class UpdatePlan:
    venv_root: Path
    install_spec: str
    current_version: str | None
    workspace: Path | None = None          # cwd when it holds a daecore.toml
    stored_schema_version: str | None = None

    def describe(self) -> str:
        rows = [
            ('version', self.current_version or 'unknown'),
            ('source', self.install_spec),
            ('workspace', str(self.workspace) if self.workspace else 'none (no daecore.toml in cwd)'),
            ('index schema', self.stored_schema_version or 'no index'),
        ]
        return '\n'.join(f'  {_c(_DIM, k.ljust(14))} {v}' for k, v in rows)


def build_plan(args) -> UpdatePlan:
    venv_root = _venv_root()
    install_spec = resolve_source(getattr(args, 'source', None))
    try:
        from importlib.metadata import version as _pkg_version
        current = _pkg_version('daecore')
    except Exception:  # noqa: BLE001 — version display is best-effort
        current = None
    workspace = Path.cwd() if (Path.cwd() / 'daecore.toml').exists() else None
    stored = _stored_index_schema_version() if workspace else None
    return UpdatePlan(
        venv_root=venv_root,
        install_spec=install_spec,
        current_version=current,
        workspace=workspace,
        stored_schema_version=stored,
    )


def _stored_index_schema_version() -> str | None:
    """schema_version meta of the workspace index, or None. Read with the
    CURRENT (pre-upgrade) code — a plain sqlite read whose contract has
    never changed across schema versions."""
    try:
        from daecore import storage
        from daecore.config import load_config
        index_path = Path(load_config().index_path)
        if not index_path.exists():
            return None
        conn = storage.open_db(index_path)
        try:
            return storage.get_meta(conn, 'schema_version')
        finally:
            conn.close()
    except Exception:  # noqa: BLE001 — absence of a readable index is a valid state
        return None


def _stop_daemon() -> bool:
    """Terminate the running daemon via its pidfile so the next MCP call
    relaunches from the upgraded install. Returns True when one was stopped.

    The daemon writes daemon.pid as a JSON document (pid/host/port/
    fingerprint); ancient pidfiles were a bare integer. Both parse — a
    silently unparsed pidfile here would leave the OLD daemon serving the
    OLD code right after the install reports success."""
    try:
        from daecore.cli.daemon_commands import _default_pidfile_path
        from daecore.scripts.mcp_launcher import _terminate_pid
        pidfile = _default_pidfile_path()
        if not pidfile.exists():
            return False
        raw = pidfile.read_text(encoding='utf-8').strip()
        try:
            pid = int(json.loads(raw)['pid'])
        except (ValueError, KeyError, TypeError):
            pid = int(raw.splitlines()[0])
        return bool(_terminate_pid(pid))
    except Exception:  # noqa: BLE001 — a missing/stale pidfile must not block the upgrade
        return False


def _run(cmd: list[str], *, check: bool = True) -> int:
    print(_c(_DIM, f'    $ {" ".join(cmd)}'), flush=True)
    proc = subprocess.run(cmd)
    if check and proc.returncode != 0:
        raise RuntimeError(f'command failed (exit {proc.returncode}): {" ".join(cmd)}')
    return proc.returncode


def _new_schema_version(venv_root: Path) -> str | None:
    """SCHEMA_VERSION of the freshly installed code — read via subprocess
    because this process's modules are pre-upgrade."""
    proc = subprocess.run(
        [
            str(_exe(venv_root, 'python')), '-c',
            'from daecore import storage; print(storage.SCHEMA_VERSION)',
        ],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        return None
    return proc.stdout.strip() or None


def _needs_detached_handoff() -> bool:
    """True when the install step cannot run from this process.

    Windows forbids replacing a running executable, and the venv recreation
    must replace `python.exe` plus the launchers this very process (and its
    shim chain) executes from — so an in-process `pipx install --force`
    always fails with EPERM there. POSIX replaces busy files by unlink.
    """
    return os.name == 'nt'


def _base_python() -> Path | None:
    """An interpreter OUTSIDE the venv being replaced (the venv's base),
    fit to host the detached updater."""
    cand = getattr(sys, '_base_executable', None)
    if cand:
        p = Path(cand)
        if p.exists() and _venv_root(p) != _venv_root():
            return p
    if os.name == 'nt':
        p = Path(sys.base_prefix) / 'python.exe'
    else:
        p = Path(sys.base_prefix) / 'bin' / 'python3'
    return p if p.exists() else None


# The detached updater. Stdlib-only and self-contained: it runs under the
# BASE interpreter where daecore is not importable, so every fact it needs
# is embedded as JSON at generation time.
_HANDOFF_BODY = '''\
"""Detached daecore updater (generated by `daecore update`).

Runs outside the venv being replaced: waits for the parent CLI to exit,
stops anything still running from the venv, then installs and reconciles
the workspace with the freshly installed executables.
"""
import ctypes
import json
import os
import subprocess
import sys
import tempfile

CFG = json.loads(r\'\'\'
__CFG_JSON__
\'\'\')


def wait_for_parent_exit(pid, timeout_s=60):
    SYNCHRONIZE = 0x00100000
    WAIT_TIMEOUT = 0x00000102
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(SYNCHRONIZE, False, int(pid))
    if not handle:
        return
    rc = kernel32.WaitForSingleObject(handle, int(timeout_s * 1000))
    kernel32.CloseHandle(handle)
    if rc == WAIT_TIMEOUT:
        print('  -- parent still running after %ds; proceeding (it is stopped '
              'with the other venv processes)' % timeout_s, flush=True)


def stop_venv_processes(venv_root):
    # String-method prefix match, never a wildcard operator: those treat
    # [ ] ? * as metacharacters, so a bracketed path would silently match
    # nothing and the install would then hit the executable lock.
    prefix = venv_root.replace("'", "''")
    subprocess.run([
        'powershell', '-NoProfile', '-Command',
        "Get-CimInstance Win32_Process | Where-Object { $_.ExecutablePath -and "
        "$_.ExecutablePath.StartsWith('" + prefix + "', "
        "[System.StringComparison]::OrdinalIgnoreCase) } | "
        "ForEach-Object { Stop-Process -Id $_.ProcessId -Force "
        "-ErrorAction SilentlyContinue }",
    ])


def run(cmd, cwd=None, check=True):
    print('  -> ' + ' '.join(cmd), flush=True)
    rc = subprocess.run(cmd, cwd=cwd).returncode
    if check and rc != 0:
        raise SystemExit('update failed (exit %d): %s' % (rc, ' '.join(cmd)))
    return rc


def accelerated_gpu_package(python_exe):
    """The accelerated ONNX Runtime flavor serving this venv, if any.

    `pipx install --force` passes --force-reinstall to pip, which cascades
    to DEPENDENCIES — a transitive plain `onnxruntime` reinstall silently
    clobbers a DirectML/CUDA wheel sharing the same import namespace.
    Captured before the install and re-applied after.
    """
    probe = subprocess.run(
        [python_exe, '-c',
         "import onnxruntime; print(';'.join(onnxruntime.get_available_providers()))"],
        capture_output=True, text=True,
    )
    if probe.returncode != 0:
        return None
    providers = probe.stdout.strip()
    if 'DmlExecutionProvider' in providers:
        return 'onnxruntime-directml'
    if 'CUDAExecutionProvider' in providers:
        return 'onnxruntime-gpu'
    return None


def build_wheel_first(install_spec):
    """Pre-build the wheel once so pipx's two install passes (temp-venv
    metadata probe, then the real install) reuse it instead of building
    from a large source tree twice. Fail-soft: any problem falls back to
    the original spec."""
    if not os.path.isdir(install_spec):
        return install_spec
    wheel_dir = tempfile.mkdtemp(prefix='daecore-wheel-')
    rc = run(
        [sys.executable, '-m', 'pip', 'wheel', '--no-deps',
         '-w', wheel_dir, install_spec],
        check=False,
    )
    if rc != 0:
        return install_spec
    wheels = [name for name in os.listdir(wheel_dir) if name.endswith('.whl')]
    return os.path.join(wheel_dir, wheels[0]) if wheels else install_spec


def main():
    print('daecore update: continuing outside the replaced environment', flush=True)
    # The update lock pauses host relay spawns for the whole window —
    # observed live: a host reconnecting mid-update respawns relays within
    # seconds of the sweep, re-locking the executables pipx must replace.
    with open(CFG['update_lock'], 'w', encoding='utf-8') as handle:
        json.dump({'pid': os.getpid()}, handle)
    try:
        wait_for_parent_exit(CFG['parent_pid'])
        gpu_package = accelerated_gpu_package(CFG['python'])
        install_spec = build_wheel_first(CFG['install_spec'])
        # Sweep AFTER the slow wheel build so the lock-free window between
        # sweep and install is milliseconds, not minutes.
        stop_venv_processes(CFG['venv_root'])
        run([CFG['pipx'], 'install', '--force', install_spec])
        if gpu_package and accelerated_gpu_package(CFG['python']) is None:
            print('  -- restoring %s (clobbered by the dependency reinstall)'
                  % gpu_package, flush=True)
            run([CFG['python'], '-m', 'pip', 'install', '--force-reinstall',
                 '--no-deps', gpu_package], check=False)
        workspace = CFG.get('workspace')
        if workspace:
            run([CFG['daecore'], 'install'], cwd=workspace, check=False)
            if CFG.get('no_refresh'):
                print('  -- index rebuild deferred (--no-refresh)', flush=True)
            else:
                probe = subprocess.run(
                    [CFG['python'], '-c',
                     'from daecore import storage; print(storage.SCHEMA_VERSION)'],
                    capture_output=True, text=True, cwd=workspace,
                )
                new_schema = probe.stdout.strip() if probe.returncode == 0 else ''
                if new_schema and new_schema != (CFG.get('stored_schema_version') or ''):
                    run([CFG['daecore'], 'refresh'], cwd=workspace)
                else:
                    print('  -- index schema unchanged (%s)'
                          % (new_schema or 'unknown'), flush=True)
        print('update complete - restart your MCP host (or reconnect the daecore '
              'server) to pick up the new code.', flush=True)
    finally:
        try:
            os.remove(CFG['update_lock'])
        except OSError:
            pass


if __name__ == '__main__':
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:
        print('update failed: %s' % exc, file=sys.stderr, flush=True)
        sys.exit(1)
'''


def _render_handoff_script(cfg: dict) -> str:
    return _HANDOFF_BODY.replace('__CFG_JSON__', json.dumps(cfg, indent=2))


def _update_lock_path() -> Path:
    """The launcher refuses to spawn daemons/relays while this exists —
    hosts reconnecting mid-update would re-lock the executables being
    replaced (see scripts/mcp_launcher._update_in_progress)."""
    from daecore.paths import home
    return home() / 'update.lock'


def _accelerated_gpu_package(python_exe: str) -> str | None:
    """Mirror of the handoff script's pre/post GPU-flavor probe, for the
    in-process (POSIX) flow."""
    proc = subprocess.run(
        [python_exe, '-c',
         "import onnxruntime; print(';'.join(onnxruntime.get_available_providers()))"],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        return None
    providers = proc.stdout.strip()
    if 'DmlExecutionProvider' in providers:
        return 'onnxruntime-directml'
    if 'CUDAExecutionProvider' in providers:
        return 'onnxruntime-gpu'
    return None


def _handoff_install(plan: UpdatePlan, args) -> int:
    """Spawn the generated updater under the venv's base interpreter and
    exit, releasing every executable lock this process holds. The child
    inherits the console, so its output continues in the same window."""
    import shutil
    import tempfile

    pipx_exe = shutil.which('pipx')
    base_py = _base_python()
    if not pipx_exe or base_py is None:
        missing = 'pipx on PATH' if not pipx_exe else 'a base interpreter outside the venv'
        print(f'ERROR: cannot stage the detached updater — {missing} not found.',
              file=sys.stderr)
        return 2

    cfg = {
        'parent_pid': os.getpid(),
        'venv_root': str(plan.venv_root),
        'pipx': pipx_exe,
        'python': str(_exe(plan.venv_root, 'python')),
        'daecore': str(_exe(plan.venv_root, 'daecore')),
        'install_spec': plan.install_spec,
        'workspace': str(plan.workspace) if plan.workspace else None,
        'stored_schema_version': plan.stored_schema_version,
        'no_refresh': bool(getattr(args, 'no_refresh', False)),
        'update_lock': str(_update_lock_path()),
    }
    with _Step('hand off to detached updater') as step:
        script = Path(tempfile.gettempdir()) / 'daecore-update-handoff.py'
        script.write_text(_render_handoff_script(cfg), encoding='utf-8')
        creationflags = getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0)
        subprocess.Popen([str(base_py), str(script)], creationflags=creationflags)
        step.done()
    print()
    print(_c(_DIM, '  this process now exits to release its executable locks;'))
    print(_c(_DIM, '  the updater continues printing in this window.'))
    return 0


def cmd_update(args) -> int:
    """Update daecore (or toggle auto-update) and reconcile daemon,
    templates, and index.

    Two modes on one verb: `--enable`/`--disable` configure the daemon's
    background auto-update policy and exit; a bare invocation RUNS an update
    now (install, templates, schema-aware reindex).
    """
    if getattr(args, 'enable', False) or getattr(args, 'disable', False):
        from daecore.daemon.update_config import set_auto_update
        project_root = Path(getattr(args, 'project_root', None) or Path.cwd()).resolve()
        enabled = bool(getattr(args, 'enable', False))
        changed_path = set_auto_update(project_root=project_root, enabled=enabled)
        state = 'enabled' if enabled else 'disabled'
        print(f'daecore update: auto-update {state} ({changed_path})')
        return 0

    import time
    _enable_windows_vt()
    try:
        plan = build_plan(args)
    except ValueError as e:
        print(f'ERROR: {e}', file=sys.stderr)
        return 2

    if not _is_pipx_venv(plan.venv_root):
        print(
            'ERROR: this install is not pipx-managed; `daecore update` currently '
            'supports pipx installs only. Reinstall with '
            '`pipx install daecore` (or `pipx install <local-path>`) first.',
            file=sys.stderr,
        )
        return 2

    print()
    print(f'{_c(_CYAN + _BOLD, "◆ daecore update")}')
    print(plan.describe())
    print()

    if getattr(args, 'check', False):
        print(_c(_DIM, '  check mode: no changes made.'))
        return 0

    t_start = time.monotonic()

    with _Step('stop daemon') as step:
        step.done() if _stop_daemon() else step.skip('not running')

    if _needs_detached_handoff():
        return _handoff_install(plan, args)

    import shutil
    pipx_exe = shutil.which('pipx')
    if not pipx_exe:
        print('ERROR: pipx not found on PATH.', file=sys.stderr)
        return 2

    venv_python = str(_exe(plan.venv_root, 'python'))
    update_lock = _update_lock_path()
    update_lock.write_text(json.dumps({'pid': os.getpid()}), encoding='utf-8')
    try:
        gpu_package = _accelerated_gpu_package(venv_python)

        # `pipx install --force` reinstalls INSIDE the existing venv, but its
        # --force-reinstall cascades to dependencies — see the GPU restore
        # below; `pipx reinstall` would be worse (venv recreated, injected
        # packages dropped).
        with _Step(f'install {plan.install_spec}') as step:
            _run([pipx_exe, 'install', '--force', plan.install_spec])
            step.done()

        if gpu_package and _accelerated_gpu_package(venv_python) is None:
            with _Step(f'restore {gpu_package}') as step:
                _run([venv_python, '-m', 'pip', 'install', '--force-reinstall',
                      '--no-deps', gpu_package], check=False)
                step.done()

        daecore_exe = str(_exe(plan.venv_root, 'daecore'))

        # Workspace reconciliation runs through the NEW executable only.
        if plan.workspace is not None:
            with _Step('re-render host templates') as step:
                _run([daecore_exe, 'install'], check=False)
                step.done()

            new_schema = _new_schema_version(plan.venv_root)
            if (
                not getattr(args, 'no_refresh', False)
                and new_schema is not None
                and plan.stored_schema_version != new_schema
            ):
                label = (
                    f'rebuild index (schema '
                    f'{plan.stored_schema_version or "none"} → {new_schema})'
                )
                with _Step(label) as step:
                    _run([daecore_exe, 'refresh'])
                    step.done()
            elif getattr(args, 'no_refresh', False):
                _Step('rebuild index').skip('deferred (--no-refresh)')
            else:
                _Step('rebuild index').skip(f'schema unchanged ({new_schema})')
    finally:
        try:
            update_lock.unlink()
        except OSError:
            pass

    print()
    total = _fmt_secs(time.monotonic() - t_start)
    print(f'{_c(_GREEN + _BOLD, "✔ update complete")} {_c(_DIM, f"in {total}")}')
    print(_c(
        _DIM,
        '  restart your MCP host (or reconnect the daecore server) to pick up '
        'the new tool surface',
    ))
    return 0


__all__ = [
    'UpdatePlan', 'build_plan', 'cmd_update', 'resolve_source',
]
