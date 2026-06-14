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
import time
from dataclasses import dataclass
from pathlib import Path

from daecore import term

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
    """One upgrade stage: a live :mod:`daecore.term` spinner while the (captured,
    blocking) work runs, then a ``✓/‒/✗ label  elapsed  note`` result line. A
    context manager so a raising stage renders its own failure line before the
    error propagates. Only wrap captured work here — the one streamed step (the
    re-embed rebuild) renders its own line, not a spinner."""

    def __init__(self, label: str) -> None:
        self.label = label
        self._task: term._Task | None = None

    def __enter__(self) -> '_Step':
        self._task = term.task(self.label, stream=sys.stdout)
        self._task.__enter__()
        return self

    def done(self, note: str = '') -> None:
        self._task.stop('ok', detail=(note or None))

    def skip(self, note: str) -> None:
        self._task.stop('skip', detail=note)

    def __exit__(self, exc_type, exc, tb) -> None:
        # Idempotent: a no-op if done()/skip() already rendered the result.
        self._task.stop('fail' if exc_type is not None else 'ok',
                        detail='failed' if exc_type is not None else None)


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


def _run(cmd: list[str], *, check: bool = True, quiet: bool = False) -> int:
    """Run a subprocess as one update step.

    ``quiet=True`` captures output and surfaces it only on failure — keeps the
    fast install steps to a single clean status line. ``quiet=False`` streams,
    used for the genuinely long rebuild so the operator sees progress.
    """
    if quiet:
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            tail = (proc.stdout or '') + (proc.stderr or '')
            if tail.strip():
                sys.stderr.write(tail if tail.endswith('\n') else tail + '\n')
                sys.stderr.flush()
    else:
        proc = subprocess.run(cmd)
    if check and proc.returncode != 0:
        raise RuntimeError(f'command failed (exit {proc.returncode}): {" ".join(cmd)}')
    return proc.returncode


def _uv_exe() -> str | None:
    """Path to a `uv` on PATH, or None. uv installs by hardlinking from a shared
    cache instead of copy+unpack — far less file churn (and far less Defender
    scanning on Windows) than pip, and it never needs pip inside the venv."""
    import shutil
    return shutil.which('uv')


def _prebuild_wheel(install_spec: str) -> str:
    """Build the daecore wheel once so the two incremental passes (code refresh,
    dep sync) reuse it instead of rebuilding from the source tree each time.
    Fail-soft: any problem returns the original spec (pip/uv will build it)."""
    import tempfile
    if not os.path.isdir(install_spec):
        return install_spec
    wheel_dir = tempfile.mkdtemp(prefix='daecore-wheel-')
    rc = _run(
        [sys.executable, '-m', 'pip', 'wheel', '--no-deps', '-w', wheel_dir, install_spec],
        check=False, quiet=True,
    )
    if rc != 0:
        return install_spec
    wheels = [n for n in os.listdir(wheel_dir) if n.endswith('.whl')]
    return os.path.join(wheel_dir, wheels[0]) if wheels else install_spec


def _install_steps(
    *, pipx_exe: str, venv_python: str, install_artifact: str, full: bool,
) -> list[tuple[str, list[str]]]:
    """The install commands for the in-process (POSIX) path, as (label, cmd).

    full        -> the old sledgehammer: pipx force-reinstalls every dependency.
    incremental -> reinstall only daecore's code, then let the resolver skip
                   every already-satisfied dependency. uv when present (hardlink
                   install), else pip via `pipx runpip` (a SHARED pip — pip is
                   never reinstalled into the daecore venv).
    """
    if full:
        return [('reinstall (all deps)', [pipx_exe, 'install', '--force', install_artifact])]
    uv = _uv_exe()
    if uv:
        return [
            ('reinstall daecore',
             [uv, 'pip', 'install', '--python', venv_python, '--reinstall', '--no-deps', install_artifact]),
            ('sync deps (uv)',
             [uv, 'pip', 'install', '--python', venv_python, install_artifact]),
        ]
    return [
        ('reinstall daecore',
         [pipx_exe, 'runpip', 'daecore', 'install', '--force-reinstall', '--no-deps', install_artifact]),
        ('sync deps',
         [pipx_exe, 'runpip', 'daecore', 'install', install_artifact]),
    ]


def _run_migrate_schema(daecore_exe: str) -> tuple[int, str]:
    """Run the freshly-installed `daecore migrate-schema` and return (exit, output).

    Factored out so the in-process flow can mock it. Exit-code contract:
    0 = schema now current (migrated in place or already), 3 = needs a rebuild,
    other = error (treated as needs-rebuild, the fail-safe direction)."""
    proc = subprocess.run([daecore_exe, 'migrate-schema'], capture_output=True, text=True)
    return proc.returncode, (proc.stdout or '') + (proc.stderr or '')


def _reconcile_schema(daecore_exe: str, args) -> int:
    """Migrate the index in place when possible; rebuild only when required.

    Returns 0 when the schema is reconciled — migrated (exit 0), rebuilt, or a
    needs-rebuild the operator chose to defer with ``--no-refresh``. Returns
    nonzero when a real migration ERROR is left unresolved (``--no-refresh``
    deferred the rebuild that would have fixed it), so `cmd_update` can exit
    nonzero instead of reporting a false success over a broken index."""
    code, output = _run_migrate_schema(daecore_exe)
    tail = output.strip().splitlines()[-1] if output.strip() else ''
    if code == 0:
        term.step('ok', f'schema {tail or "current"}', stream=sys.stdout)
        return 0
    errored = code != 3  # 3 == schema_commands.NEEDS_REBUILD; anything else is an error
    if errored:
        # Surface the diagnostic BEFORE the --no-refresh defer — a genuine
        # migration error must never be masked as a benign "deferred" skip.
        term.step('fail', 'schema migration failed', detail=(tail or f'exit {code}'),
                  stream=sys.stdout)
        if output.strip():
            sys.stderr.write(output if output.endswith('\n') else output + '\n')
            sys.stderr.flush()
    if getattr(args, 'no_refresh', False):
        term.step('skip', 'rebuild index', detail='deferred (--no-refresh)', stream=sys.stdout)
        # A deferred rebuild after a real error leaves the index mismatched/unbuilt
        # — that is an UNRESOLVED failure, not a benign deferral.
        return 1 if errored else 0
    t0 = time.monotonic()
    _run([daecore_exe, 'refresh'])  # streamed: this is the long one (also builds a missing index)
    term.step('ok', 'index rebuilt', detail='re-embed',
              elapsed=_fmt_secs(time.monotonic() - t0), stream=sys.stdout)
    return 0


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

Runs outside the venv being replaced: waits for the parent CLI to exit, stops
anything still running from the venv, then installs (incrementally by default —
reinstall only daecore's code and let the resolver skip unchanged dependencies)
and reconciles the workspace with the freshly installed executables.
"""
import ctypes
import json
import os
import subprocess
import sys
import tempfile
import threading
import time

CFG = json.loads(r\'\'\'
__CFG_JSON__
\'\'\')

ESC = chr(27)


def _c(code, text):
    return (ESC + '[' + code + 'm' + text + ESC + '[0m') if CFG.get('color') else text


def _secs(dt):
    if dt >= 60:
        return '%dm%02ds' % (int(dt) // 60, int(dt) % 60)
    return '%.1fs' % dt


_SPIN = '⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏'


def _spinner(label, t0, stop):
    """Animate '⠋ label  3.2s' in place until stop is set (color terminals)."""
    i = 0
    while not stop.is_set():
        frame = _SPIN[i % len(_SPIN)]
        sys.stdout.write('\\r  ' + _c('36', frame) + ' ' + label + '  '
                         + _c('2', _secs(time.monotonic() - t0)) + '\\x1b[K')
        sys.stdout.flush()
        i += 1
        stop.wait(0.1)


def step(label, cmd, cwd=None, stream=False):
    """One update step. stream=True lets the child write through (the long
    rebuild). Otherwise output is captured and the step shows a live spinner
    while it runs (so a slow pip install never looks like a hang), then a single
    ✓/✗ result line."""
    t0 = time.monotonic()
    if stream:
        rc = subprocess.run(cmd, cwd=cwd).returncode
        out = ''
    else:
        stop = threading.Event()
        spin = None
        if CFG.get('color'):
            spin = threading.Thread(target=_spinner, args=(label, t0, stop), daemon=True)
            spin.start()
        else:
            print('  ' + label + ' ...', flush=True)  # ASCII: this branch is the non-color/legacy-codepage case
        proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
        rc = proc.returncode
        out = (proc.stdout or '') + (proc.stderr or '')
        stop.set()
        if spin is not None:
            spin.join()
            sys.stdout.write('\\r\\x1b[K')  # clear the spinner line in place
            sys.stdout.flush()
    dt = _secs(time.monotonic() - t0)
    if rc == 0:
        print('  ' + _c('32', '✓') + ' ' + label + '  ' + _c('2', dt), flush=True)
    else:
        print('  ' + _c('31', '✗') + ' ' + label + '  ' + _c('31', '(exit %d)' % rc), flush=True)
        if out.strip():
            sys.stdout.write(out if out.endswith(chr(10)) else out + chr(10))
            sys.stdout.flush()
    return rc


def wait_for_parent_exit(pid, timeout_s=60):
    SYNCHRONIZE = 0x00100000
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(SYNCHRONIZE, False, int(pid))
    if not handle:
        return
    kernel32.WaitForSingleObject(handle, int(timeout_s * 1000))
    kernel32.CloseHandle(handle)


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
    ], capture_output=True)


def accelerated_gpu_package(python_exe):
    """The accelerated ONNX Runtime flavor serving this venv, if any. A full
    reinstall's --force-reinstall cascades to a transitive plain `onnxruntime`
    that clobbers a DirectML/CUDA wheel in the same namespace; captured before
    and re-applied after. The incremental path leaves deps untouched, so this is
    a no-op there."""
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
    """Pre-build the wheel once so both install passes reuse it instead of
    rebuilding from a large source tree. Fail-soft: returns the original spec."""
    if not os.path.isdir(install_spec):
        return install_spec
    wheel_dir = tempfile.mkdtemp(prefix='daecore-wheel-')
    rc = step('build wheel',
              [sys.executable, '-m', 'pip', 'wheel', '--no-deps', '-w', wheel_dir, install_spec])
    if rc != 0:
        return install_spec
    wheels = [name for name in os.listdir(wheel_dir) if name.endswith('.whl')]
    return os.path.join(wheel_dir, wheels[0]) if wheels else install_spec


def install(spec):
    """Reinstall daecore. --full force-reinstalls every dependency (the slow
    path). The default reinstalls only daecore's code, then a second pass lets
    the resolver install just the changed/missing deps and skip the rest. uv
    when present (hardlink install); else pip via the SHARED `pipx runpip`, so
    pip is never reinstalled into the daecore venv."""
    if CFG.get('full'):
        return step('reinstall (all deps)', [CFG['pipx'], 'install', '--force', spec])
    uv = CFG.get('uv')
    if uv:
        rc = step('reinstall daecore',
                  [uv, 'pip', 'install', '--python', CFG['python'], '--reinstall', '--no-deps', spec])
        if rc == 0:
            rc = step('sync deps (uv)', [uv, 'pip', 'install', '--python', CFG['python'], spec])
        return rc
    rc = step('reinstall daecore',
              [CFG['pipx'], 'runpip', 'daecore', 'install', '--force-reinstall', '--no-deps', spec])
    if rc == 0:
        rc = step('sync deps', [CFG['pipx'], 'runpip', 'daecore', 'install', spec])
    return rc


def reconcile_schema(workspace):
    """Migrate the index in place when a path exists (no re-embed); rebuild only
    when required. --no-refresh defers the expensive rebuild, never the cheap
    migration. migrate-schema exit: 0 current/migrated, 3 needs rebuild."""
    proc = subprocess.run([CFG['daecore'], 'migrate-schema'], cwd=workspace,
                          capture_output=True, text=True)
    out = (proc.stdout or '') + (proc.stderr or '')
    code = proc.returncode
    if code == 0:
        last = out.strip().splitlines()[-1] if out.strip() else 'schema current'
        print('  ' + _c('32', '✓') + ' ' + last, flush=True)
        return 0
    errored = code != 3
    if errored:
        # Surface the diagnostic BEFORE the --no-refresh defer — a genuine
        # migration error must never be masked as a benign "deferred" skip.
        print('  ' + _c('31', '✗') + ' schema migration failed (exit %d)' % code, flush=True)
        if out.strip():
            sys.stdout.write(out if out.endswith(chr(10)) else out + chr(10))
            sys.stdout.flush()
    if CFG.get('no_refresh'):
        print('  ' + _c('33', '‒') + ' index rebuild deferred (--no-refresh)', flush=True)
        # Deferred rebuild after a real error = unresolved failure.
        return 1 if errored else 0
    step('rebuild index (re-embed)', [CFG['daecore'], 'refresh'], cwd=workspace, stream=True)
    return 0


def main():
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass
    # The update lock pauses host relay spawns for the whole window — a host
    # reconnecting mid-update respawns relays that re-lock the executables.
    with open(CFG['update_lock'], 'w', encoding='utf-8') as handle:
        json.dump({'pid': os.getpid()}, handle)
    reconcile_rc = 0
    try:
        wait_for_parent_exit(CFG['parent_pid'])
        mode = 'full reinstall' if CFG.get('full') else ('incremental, uv' if CFG.get('uv') else 'incremental')
        print(_c('1;36', 'daecore update') + _c('2', '  ' + mode), flush=True)
        gpu_package = accelerated_gpu_package(CFG['python'])
        spec = build_wheel_first(CFG['install_spec'])
        # Sweep AFTER the slow wheel build so the lock-free window is ms, not min.
        stop_venv_processes(CFG['venv_root'])
        if install(spec) != 0:
            raise SystemExit('install failed')
        if gpu_package and accelerated_gpu_package(CFG['python']) is None:
            step('restore ' + gpu_package,
                 [CFG['python'], '-m', 'pip', 'install', '--force-reinstall', '--no-deps', gpu_package])
        workspace = CFG.get('workspace')
        if workspace:
            step('host templates', [CFG['daecore'], 'install'], cwd=workspace)
            reconcile_rc = reconcile_schema(workspace)
        if reconcile_rc == 0:
            print(_c('32;1', '✔ update complete')
                  + _c('2', ' — reconnect the daecore MCP server to load the new code'),
                  flush=True)
        else:
            print(_c('31;1', '✖ update finished with an unresolved schema error')
                  + _c('2', ' — run `daecore refresh` to rebuild the index'),
                  flush=True)
    finally:
        try:
            os.remove(CFG['update_lock'])
        except OSError:
            pass
    if reconcile_rc != 0:
        raise SystemExit(reconcile_rc)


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
        'full': bool(getattr(args, 'full', False)),
        'uv': _uv_exe(),
        'color': _color_enabled(),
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

    Exit code: the in-process (POSIX) path returns the schema-reconcile status,
    so a `--no-refresh`-deferred schema error exits nonzero. On Windows the
    install runs in a detached updater (the parent must exit to release executable
    locks), so this returns 0 once that updater is SPAWNED — the updater's own
    outcome, including a deferred schema error, surfaces in its console output
    (a red "✖ update finished …" summary), not in this exit code. Scripts that
    need the Windows reconcile result should re-check `daecore status`/recall.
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

    mode = (
        'full reinstall' if getattr(args, 'full', False)
        else ('incremental · uv' if _uv_exe() else 'incremental')
    )
    term.header('daecore update', mode, stream=sys.stdout)
    term.panel('context', [
        ('version', plan.current_version or 'unknown'),
        ('source', plan.install_spec),
        ('workspace', str(plan.workspace) if plan.workspace else 'none (no daecore.toml in cwd)'),
        ('index', f'schema v{plan.stored_schema_version}' if plan.stored_schema_version else 'no index'),
    ], stream=sys.stdout)

    if getattr(args, 'check', False):
        term.step('info', 'check mode', detail='no changes made', stream=sys.stdout)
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

        # Incremental by default: reinstall only daecore's code, then let the
        # resolver skip every already-satisfied dependency. `--full` restores the
        # old force-reinstall-everything path. Reuses the venv (pipx install
        # --force / runpip install both reinstall in place — `pipx reinstall`
        # would drop injected packages).
        full = bool(getattr(args, 'full', False))
        install_artifact = plan.install_spec
        if not full and os.path.isdir(plan.install_spec):
            with _Step('build wheel') as step:
                install_artifact = _prebuild_wheel(plan.install_spec)
                step.done()
        for label, cmd in _install_steps(
            pipx_exe=pipx_exe, venv_python=venv_python,
            install_artifact=install_artifact, full=full,
        ):
            with _Step(label) as step:
                _run(cmd, quiet=True)
                step.done()

        # The incremental --no-deps pass never reinstalls onnxruntime, so this
        # restore is a no-op there; it guards `--full` (and any dependency bump
        # that pulls a plain onnxruntime over the GPU wheel).
        if gpu_package and _accelerated_gpu_package(venv_python) is None:
            with _Step(f'restore {gpu_package}') as step:
                _run([venv_python, '-m', 'pip', 'install', '--force-reinstall',
                      '--no-deps', gpu_package], check=False, quiet=True)
                step.done()

        daecore_exe = str(_exe(plan.venv_root, 'daecore'))

        # Workspace reconciliation runs through the NEW executable only.
        reconcile_rc = 0
        if plan.workspace is not None:
            with _Step('host templates') as step:
                _run([daecore_exe, 'install'], check=False, quiet=True)
                step.done()
            reconcile_rc = _reconcile_schema(daecore_exe, args)
    finally:
        try:
            update_lock.unlink()
        except OSError:
            pass

    total = _fmt_secs(time.monotonic() - t_start)
    if reconcile_rc == 0:
        term.summary('update complete', elapsed=total, stream=sys.stdout)
        print(term.style('  reconnect the daecore MCP server to load the new code',
                         'dim', stream=sys.stdout))
    else:
        # Don't report success over an unresolved schema error — exit nonzero so
        # CI/scripts see the failure (the diagnostic was printed above).
        term.summary('update finished with an unresolved schema error', elapsed=total,
                     ok=False, stream=sys.stdout)
        print(term.style('  run `daecore refresh` to rebuild the index',
                         'dim', stream=sys.stdout))
    return reconcile_rc


__all__ = [
    'UpdatePlan', 'build_plan', 'cmd_update', 'resolve_source',
]
