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

    def __enter__(self) -> _Step:
        self._task = term.task(self.label, stream=sys.stdout)
        self._task.__enter__()
        return self

    def done(self, note: str = '') -> None:
        self._task.stop('ok', detail=(note or None))

    def skip(self, note: str) -> None:
        self._task.stop('skip', detail=note)

    def fail(self, note: str = '') -> None:
        """Render a ``✗`` result for a non-exceptional failure (e.g. a subprocess
        that returned nonzero under ``check=False``). Idempotent with __exit__."""
        self._task.stop('fail', detail=(note or 'failed'))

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
    """The pip/pipx install spec: an explicit local tree (validated to look like
    one), else the source recorded by the LAST successful update, else the
    published package name.

    The marker fallback lets a local-only / pipx-installed-from-path daecore run a
    bare `daecore update` without re-passing --source. Without it, a bare update
    resolves to the published name `daecore`, which is on no registry, and fails
    with a confusing "daecore was not found in the package registry" resolver
    error."""
    if not source:
        recorded = _read_update_marker().get('source')
        if recorded and (Path(recorded) / 'pyproject.toml').exists():
            print(
                f'daecore update: no --source given; using the source recorded by '
                f'the last update ({recorded}).',
                file=sys.stderr,
            )
            return str(Path(recorded).resolve())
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
    workspace: Path | None = None          # cwd when it holds a daecore.toml (template probe)
    workspace_label: str | None = None     # registered-workspace display name (global registry)
    stored_schema_version: str | None = None


def build_plan(args) -> UpdatePlan:
    venv_root = _venv_root()
    install_spec = resolve_source(getattr(args, 'source', None))
    try:
        from importlib.metadata import version as _pkg_version
        current = _pkg_version('daecore')
    except Exception:  # noqa: BLE001 — version display is best-effort
        current = None
    # `workspace` stays the cwd-if-it-holds-a-daecore.toml Path (used only for the
    # template-currency probe). The DISPLAY label + the index-schema probe come from
    # the global registry / global index, which exist regardless of a local
    # daecore.toml (an optional override) — so probe the schema unconditionally.
    workspace = Path.cwd() if (Path.cwd() / 'daecore.toml').exists() else None
    stored = _stored_index_schema_version()
    return UpdatePlan(
        venv_root=venv_root,
        install_spec=install_spec,
        current_version=current,
        workspace=workspace,
        workspace_label=_cwd_workspace_label(),
        stored_schema_version=stored,
    )


def _cwd_workspace_label() -> str | None:
    """Display name of the cwd's REGISTERED workspace (global registry), or None if
    this directory has not been absorbed. Independent of any local daecore.toml."""
    try:
        from daecore.workspace.identity import identify_workspace
        from daecore.workspace.registry import load_registry
        ident = identify_workspace(Path.cwd())
        reg = load_registry()
        if reg is not None and reg.get(ident.workspace_id) is not None:
            return ident.display_name
        return None
    except Exception:  # noqa: BLE001 — display only; never block an update
        return None


def _stored_index_schema_version() -> str | None:
    """schema_version meta of the workspace index, or None. Read with the
    CURRENT (pre-upgrade) code — a plain sqlite read whose contract has
    never changed across schema versions."""
    try:
        from daecore import storage
        from daecore.config import load_config
        from daecore.storage.index_generations import resolve_index_path
        index_path = resolve_index_path(Path(load_config().index_path))
        if not index_path.exists():
            return None
        conn = storage.open_db(index_path)
        try:
            return storage.get_meta(conn, 'schema_version')
        finally:
            conn.close()
    except Exception:  # noqa: BLE001 — absence of a readable index is a valid state
        return None


def _update_marker_path() -> Path:
    """Where the last installed source fingerprint is recorded so a re-run with
    no source change short-circuits to a clean 'already up to date' result."""
    from daecore.paths import home
    return home() / 'update-state.json'


_HASH_SKIP_DIRS = {'__pycache__'}
_HASH_SKIP_SUFFIXES = {'.pyc', '.pyo'}
_HASH_SKIP_NAMES = {'.DS_Store'}


def _source_tree_hash(install_spec: str) -> str | None:
    """Stable content hash of a LOCAL source tree, or None for a published spec.

    Fingerprints EVERY file the wheel ships from ``src/`` — not just ``*.py``.
    The Hatch wheel sets ``packages = ["src/daecore"]``, so it carries package
    data (setup templates, ``canonical_source_paths.json``, ``templates/
    default.toml``, the built UI assets, ...) alongside the modules. Hashing only
    ``*.py`` would let a template- or asset-only fix share a fingerprint with the
    installed build, so the no-op fast path would wrongly skip shipping it. Build
    noise (``__pycache__``/``*.pyc``/``.DS_Store``) is excluded so the hash is
    deterministic. ``pyproject.toml`` is folded in (it drives the build itself).
    Each file's repo-relative path is hashed too, so a rename alone changes it.

    A published install carries no inspectable tree → None → never short-circuits.
    """
    if not os.path.isdir(install_spec):
        return None
    import hashlib
    root = Path(install_spec)
    src = root / 'src'
    if not src.is_dir():
        return None
    files: list[Path] = []
    for path in src.rglob('*'):
        if not path.is_file():
            continue
        if _HASH_SKIP_DIRS.intersection(path.parts):
            continue
        if path.suffix in _HASH_SKIP_SUFFIXES or path.name in _HASH_SKIP_NAMES:
            continue
        files.append(path)
    pyproject = root / 'pyproject.toml'
    if pyproject.exists():
        files.append(pyproject)
    files.sort()
    digest = hashlib.sha256()
    for path in files:
        digest.update(str(path.relative_to(root)).replace(os.sep, '/').encode('utf-8'))
        digest.update(b'\0')
        digest.update(path.read_bytes())
        digest.update(b'\0')
    return digest.hexdigest()


def _read_update_marker() -> dict:
    try:
        return json.loads(_update_marker_path().read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def _write_update_marker(
    source_hash: str | None, version: str | None, venv: str, source: str | None = None,
) -> None:
    """Persist the installed source fingerprint, bound to the venv it was
    installed INTO. Best-effort: a marker write failure must never fail an
    otherwise-successful update — it only forfeits the next run's short-circuit.

    The marker lives under DAECORE_HOME (per-home, not per-venv); recording the
    venv lets ``_is_up_to_date`` refuse a no-op when a *different* venv (sharing
    the same home, installed from the same source) reads it. ``source`` (the
    resolved install spec) is recorded so a later bare ``daecore update`` can
    reuse it instead of defaulting to the unpublished ``daecore`` package name."""
    if not source_hash:
        return
    try:
        path = _update_marker_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {'source_hash': source_hash, 'version': version, 'venv': venv}
        if source:
            payload['source'] = source
        path.write_text(json.dumps(payload), encoding='utf-8')
    except OSError:
        pass


def _installed_version(venv_root: Path) -> str | None:
    """daecore version reported BY the target venv, queried out of process so a
    stale in-memory import (this process predates the install) can't answer for
    the freshly installed build. Best-effort: a missing/failed interpreter only
    forfeits the version line in the summary, never fails the update."""
    try:
        proc = subprocess.run(
            [str(_exe(venv_root, 'python')), '-c',
             'import importlib.metadata as m; print(m.version("daecore"))'],
            capture_output=True, text=True,
        )
    except OSError:
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None


def _changed_panel(
    version_before: str | None,
    version_after: str | None,
    mode: str,
    *,
    had_workspace: bool,
    schema_action: str,
) -> None:
    """Post-flight 'what changed' summary for the in-process (POSIX) flow.

    The detached Windows updater renders its own (stdlib) equivalent — see
    ``changed_panel`` inside the handoff body — because the parent has exited by
    the time that install lands."""
    if version_before and version_after and version_before != version_after:
        ver = f'{version_before} {term.arrow(sys.stdout)} {version_after}'
    else:
        ver = version_after or version_before or 'unknown'
    rows = [('version', ver), ('mode', mode)]
    if had_workspace:
        rows.append(('host configs', 'refreshed'))
        rows.append(('schema', schema_action))
    term.panel('changed', rows, stream=sys.stdout)


def _templates_current(daecore_exe: str, workspace: Path) -> bool:
    """True when ``daecore setup --check`` reports no stale host templates.

    Runs the CURRENTLY installed executable — sound for the no-op probe, which
    only consults it when the source hash already proved the code unchanged.
    Host configs are global (not workspace-scoped), so any valid cwd works;
    callers pass the workspace when present and cwd() otherwise.
    """
    proc = subprocess.run(
        [daecore_exe, 'setup', '--host', 'all', '--check'],
        cwd=str(workspace), capture_output=True, text=True,
    )
    return proc.returncode == 0


def _is_up_to_date(plan: UpdatePlan, daecore_exe: str, source_hash: str | None) -> bool:
    """True when nothing an update would do is pending: the installed source
    matches the recorded fingerprint, host templates are current, AND (when an
    index exists) the index schema is current.

    Fail-safe toward DOING the update: any unknown (published spec, missing
    marker, marker from a different venv, unreadable index, stale templates)
    returns False, so the only path that short-circuits is a provably-current
    one.

    Host templates are global — the staleness probe runs regardless of whether
    cwd holds a daecore.toml.  Index schema reconcile is gated on a real stored
    version because there is nothing to compare against when no index exists."""
    if source_hash is None:
        return False
    marker = _read_update_marker()
    if marker.get('source_hash') != source_hash:
        return False
    if marker.get('venv') != str(plan.venv_root):
        return False
    # Host templates are global: probe unconditionally, falling back to cwd
    # when no workspace toml is present (the setup check does not require one).
    probe_cwd = plan.workspace if plan.workspace is not None else Path.cwd()
    if not _templates_current(daecore_exe, probe_cwd):
        return False
    # Index schema reconcile only applies when an index already exists.
    if plan.stored_schema_version is not None:
        from daecore import storage
        if plan.stored_schema_version != str(storage.SCHEMA_VERSION):
            return False
    return True


def _reconcile_pending(args) -> bool:
    """True when a fingerprint reconcile (schema / embedder / classifier) is
    pending for the current workspace — the drift `daecore reconcile` resolves.

    Separate from `_is_up_to_date` on purpose: the install marker records CODE
    currency, not reconcile currency, so a prior post-install reconcile that
    failed (e.g. the classifier bundle could not stage) leaves a fingerprint
    mismatch the code-currency check can't see. Detecting it lets `update` re-run
    just the reconcile without reinstalling identical code. Best-effort: any
    probe failure reads as 'not pending', so it never wedges or falsely triggers
    an update."""
    try:
        from daecore.cli.reconcile_commands import (
            _package_fingerprints,
            _stored_fingerprints,
        )
        from daecore.cli.update_reconcile import RECONCILE_RULES, plan_reconciliations
        return bool(plan_reconciliations(
            _stored_fingerprints(args), _package_fingerprints(RECONCILE_RULES),
        ))
    except Exception:  # noqa: BLE001 — a currency probe must never wedge update
        return False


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


def _run(cmd: list[str], *, check: bool = True, quiet: bool = False,
         env: dict | None = None, cwd: Path | str | None = None) -> int:
    """Run a subprocess as one update step.

    ``quiet=True`` captures output and surfaces it only on failure — keeps the
    fast install steps to a single clean status line. ``quiet=False`` streams,
    used for the genuinely long rebuild so the operator sees progress.
    ``env`` is merged on top of the current environment when provided, not used
    as a full replacement (a bare env= dict would drop PATH and break discovery).
    """
    merged_env = ({**os.environ, **env} if env else None)
    if quiet:
        proc = subprocess.run(cmd, capture_output=True, text=True, env=merged_env, cwd=cwd)
        if proc.returncode != 0:
            tail = (proc.stdout or '') + (proc.stderr or '')
            if tail.strip():
                sys.stderr.write(tail if tail.endswith('\n') else tail + '\n')
                sys.stderr.flush()
    else:
        proc = subprocess.run(cmd, env=merged_env, cwd=cwd)
    if check and proc.returncode != 0:
        raise RuntimeError(f'command failed (exit {proc.returncode}): {" ".join(cmd)}')
    return proc.returncode


def _uv_exe(venv_root: Path | None = None) -> str | None:
    """Path to a usable `uv`, or None. uv installs by hardlinking from a shared
    cache instead of copy+unpack — far less file churn (and far less Defender
    scanning on Windows) than pip, and it never needs pip inside the venv.

    Resolution order:
      1. a `uv` on PATH (operator-installed), then
      2. a `uv` in the target venv's Scripts/bin dir — daecore ships `uv` as a
         dependency, so the fast hardlink path is available even when PATH has
         no uv. `venv_root` defaults to the venv this CLI runs from; the install
         path passes the TARGET venv so a handoff re-exec resolves correctly.
    """
    import shutil
    on_path = shutil.which('uv')
    if on_path:
        return on_path
    root = venv_root if venv_root is not None else _venv_root()
    candidate = _exe(root, 'uv')
    return str(candidate) if candidate.exists() else None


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
    # Look up uv relative to the TARGET venv (where daecore is being installed),
    # so a uv shipped inside that venv is found even when PATH has none.
    uv = _uv_exe(_venv_root(venv_python))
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


def step(label, cmd, cwd=None, stream=False, env=None):
    """One update step. stream=True lets the child write through (the long
    rebuild). Otherwise output is captured and the step shows a live spinner
    while it runs (so a slow pip install never looks like a hang), then a single
    ✓/✗ result line.
    env, when provided, is merged on top of the current environment so PATH and
    other inherited variables remain intact."""
    merged_env = ({**os.environ, **env} if env else None)
    t0 = time.monotonic()
    if stream:
        rc = subprocess.run(cmd, cwd=cwd, env=merged_env).returncode
        out = ''
    else:
        stop = threading.Event()
        spin = None
        if CFG.get('color'):
            spin = threading.Thread(target=_spinner, args=(label, t0, stop), daemon=True)
            spin.start()
        else:
            print('  ' + label + ' ...', flush=True)  # ASCII: this branch is the non-color/legacy-codepage case
        proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, env=merged_env)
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
    pip is never reinstalled into the daecore venv.
    PIPX_HOME is pinned via CFG so pipx always targets the venv it owns, not
    whatever its ambient PIPX_HOME env var points at."""
    pipx_env = CFG.get('pipx_home') and {'PIPX_HOME': CFG['pipx_home']}
    if CFG.get('full'):
        return step('reinstall (all deps)', [CFG['pipx'], 'install', '--force', spec],
                    env=pipx_env or None)
    uv = CFG.get('uv')
    if uv:
        rc = step('reinstall daecore',
                  [uv, 'pip', 'install', '--python', CFG['python'], '--reinstall', '--no-deps', spec])
        if rc == 0:
            rc = step('sync deps (uv)', [uv, 'pip', 'install', '--python', CFG['python'], spec])
        return rc
    rc = step('reinstall daecore',
              [CFG['pipx'], 'runpip', 'daecore', 'install', '--force-reinstall', '--no-deps', spec],
              env=pipx_env or None)
    if rc == 0:
        rc = step('sync deps', [CFG['pipx'], 'runpip', 'daecore', 'install', spec],
                  env=pipx_env or None)
    return rc


def reconcile_schema(workspace):
    """Detached-handoff twin of the POSIX in-process reconcile call: invoke
    `daecore reconcile` (schema/embedder/classifier fingerprint diff ->
    refresh / reclassify, as needed) through the freshly-installed executable,
    so BOTH update paths derive from the ONE shared planner + executor.
    Streamed (cwd=workspace, stdout inherited -- this process only observes the
    exit code) so the reconcile verb's own TUI renders directly in this
    console. Forwards the operator's --config (parity with the in-process
    call) so it resolves the same workspace the update targeted. Returns the
    subprocess exit code."""
    cmd = [CFG['daecore']]
    if CFG.get('config'):
        cmd += ['--config', CFG['config']]
    cmd.append('reconcile')
    return subprocess.run(cmd, cwd=workspace).returncode


def installed_version():
    """daecore version reported by the freshly-installed venv (queried out of
    process — this script runs under the base interpreter where daecore is not
    importable). Best-effort: failure only forfeits the version line."""
    try:
        proc = subprocess.run(
            [CFG['python'], '-c', 'import importlib.metadata as m; print(m.version("daecore"))'],
            capture_output=True, text=True)
    except OSError:
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None


def write_marker(version):
    """Record the installed source fingerprint so the next `daecore update` with
    no source change short-circuits. Best-effort; never fails the update."""
    sh = CFG.get('source_hash')
    path = CFG.get('marker_path')
    if not sh or not path:
        return
    try:
        with open(path, 'w', encoding='utf-8') as handle:
            payload = {'source_hash': sh, 'version': version, 'venv': CFG.get('venv_root')}
            if CFG.get('install_spec'):
                payload['source'] = CFG['install_spec']
            json.dump(payload, handle)
    except OSError:
        pass


def changed_panel(before, after, mode, had_workspace, schema_action):
    """Append-only 'what changed' summary. Stdlib rendering (no term module
    here): a labelled list, dimmed keys, matching the step lines above."""
    if before and after and before != after:
        ver = before + ' ' + _c('2', '->') + ' ' + after
    else:
        ver = after or before or 'unknown'
    rows = [('version', ver), ('mode', mode)]
    if had_workspace:
        rows.append(('host configs', 'refreshed'))
        rows.append(('schema', schema_action))
    label_w = max(len(k) for k, _ in rows)
    print('', flush=True)
    print('  ' + _c('1', 'changed'), flush=True)
    for key, value in rows:
        print('  ' + _c('2', key.rjust(label_w)) + '  ' + value, flush=True)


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
    host_rc = 0
    try:
        wait_for_parent_exit(CFG['parent_pid'])
        version_before = CFG.get('version_before')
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
        # Host configs are global — refresh regardless of whether cwd holds a
        # daecore.toml.  Without this, global-only installs silently leave stale
        # host files while `update --check` reports "up to date".
        host_rc = step('host configs', [CFG['daecore'], 'setup', '--host', 'all', '--yes'],
                       cwd=workspace or '.')
        # Fingerprint-driven reconcile (schema/embedder/classifier) requires a
        # workspace (no index = nothing to reconcile against). `no_reconcile`
        # defers everything to a later manual `daecore reconcile`.
        if workspace and not CFG.get('no_reconcile'):
            reconcile_rc = reconcile_schema(workspace)
        version_after = installed_version()
        # Record source currency once install + host-config refresh succeed —
        # DECOUPLED from reconcile_rc. A failed reconcile is retried via
        # `daecore reconcile`, not by reinstalling identical code; coupling the
        # marker to reconcile looped `update` forever. Host staleness keeps its
        # own guard: a failed setup withholds the marker so stale host wiring
        # still forces a re-run.
        if host_rc == 0:
            write_marker(version_after)
        overall = reconcile_rc or host_rc
        if overall == 0:
            changed_panel(version_before, version_after, mode, bool(workspace),
                          'ok' if reconcile_rc == 0 else 'see reconcile output above')
            if CFG.get('no_restart'):
                print(_c('32;1', '✔ update complete')
                      + _c('2', ' — reconnect the daecore MCP server to load the new code'),
                      flush=True)
            else:
                print(_c('32;1', '✔ update complete')
                      + _c('2', ' — restarting the daemon on the new code'),
                      flush=True)
        elif host_rc and not reconcile_rc:
            print(_c('31;1', '✖ update finished with errors')
                  + _c('2', ' — host config refresh failed; re-run `daecore setup`'),
                  flush=True)
        else:
            print(_c('31;1', '✖ update finished with an unresolved reconcile error')
                  + _c('2', ' — re-run `daecore reconcile` to retry (see output above)'),
                  flush=True)
    finally:
        try:
            os.remove(CFG['update_lock'])
        except OSError:
            pass
    overall = reconcile_rc or host_rc
    # Restart the daemon on the freshly installed code (default). Runs AFTER the
    # update lock is released above — the launcher refuses to spawn a daemon
    # while it is held. Best-effort: a restart hiccup never fails an install that
    # already succeeded; the next MCP call relaunches the daemon lazily.
    # `--no-restart` opts out (CI/headless where no daemon should be spawned).
    if overall == 0 and not CFG.get('no_restart'):
        step('restart daemon', [CFG['daecore'], 'restart'])
    if overall != 0:
        raise SystemExit(overall)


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


def _handoff_install(plan: UpdatePlan, args, *, source_hash: str | None = None) -> int:
    """Spawn the generated updater under the venv's base interpreter and
    exit, releasing every executable lock this process holds. The child
    inherits the console, so its output continues in the same window.

    ``source_hash`` (the parent-computed source fingerprint) and the current
    version ride into the detached process so it can record the post-install
    marker and render the version transition — facts the child can't recompute
    once the parent that holds the pre-install state has exited."""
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
        'no_reconcile': bool(getattr(args, 'no_reconcile', False)),
        'config': str(args.config) if getattr(args, 'config', None) else None,
        'full': bool(getattr(args, 'full', False)),
        'no_restart': bool(getattr(args, 'no_restart', False)),
        # Resolve uv against the explicit TARGET venv (where the new daecore is
        # installed), not the ambient sys.executable — the detached child runs
        # under the base interpreter and consumes this pre-computed value.
        'uv': _uv_exe(plan.venv_root),
        # Pin PIPX_HOME so the detached updater's pipx calls target the venv
        # they own regardless of the ambient PIPX_HOME env var in the child
        # process.  Layout: PIPX_HOME/venvs/<pkg>.
        'pipx_home': str(plan.venv_root.parent.parent),
        'color': _color_enabled(),
        'update_lock': str(_update_lock_path()),
        'source_hash': source_hash,
        'marker_path': str(_update_marker_path()),
        'version_before': plan.current_version,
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
    now (install code + deps + host templates + a cheap in-place schema
    migration; a full index rebuild is hinted to `daecore refresh`, never run
    here).

    Exit code: the in-process (POSIX) path returns the schema-reconcile status. A
    schema change that needs a full rebuild is NOT an error — it exits 0 with a
    `daecore refresh` hint; only a genuine migrate failure exits nonzero. On
    Windows the install runs in a detached updater (the parent must exit to
    release executable locks), so this returns 0 once that updater is SPAWNED —
    the updater's own outcome surfaces in its console output (a red
    "✖ update finished …" summary), not in this exit code. Scripts that need the
    Windows reconcile result should re-check `daecore status`/recall.
    """
    if getattr(args, 'enable', False) or getattr(args, 'disable', False):
        from daecore.daemon.update_config import set_auto_update
        project_root = Path(getattr(args, 'project_root', None) or Path.cwd()).resolve()
        enabled = bool(getattr(args, 'enable', False))
        changed_path = set_auto_update(project_root=project_root, enabled=enabled)
        state = 'enabled' if enabled else 'disabled'
        print(f'daecore update: auto-update {state} ({changed_path})')
        return 0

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
    term.panel('target', [
        ('version', plan.current_version or 'unknown'),
        ('source', plan.install_spec),
        ('workspace', plan.workspace_label or 'not absorbed (run `daecore absorb`)'),
        ('index', f'schema v{plan.stored_schema_version}' if plan.stored_schema_version else 'no index'),
    ], stream=sys.stdout)
    if not getattr(args, 'full', False) and _uv_exe() is None:
        term.step('info', 'tip', detail='install `uv` for near-instant dependency sync',
                  stream=sys.stdout)

    # Currency probe BEFORE stopping the daemon: when the installed source, host
    # templates, and index schema all already match, there is nothing to do —
    # short-circuit to a clean result instead of reinstalling identical code.
    daecore_exe_pre = str(_exe(plan.venv_root, 'daecore'))
    source_hash = _source_tree_hash(plan.install_spec)
    up_to_date = _is_up_to_date(plan, daecore_exe_pre, source_hash)
    # A reconcile can be pending even when the CODE is current — a prior
    # post-install reconcile may have failed (a classifier/embedder fingerprint
    # still differs from the installed package), and the marker records INSTALL
    # currency, not reconcile currency. Detect it separately so `update` runs the
    # reconcile WITHOUT reinstalling — self-healing without the reinstall loop a
    # persistently-failing reconcile would otherwise cause. (`--no-reconcile`
    # suppresses the probe, so it collapses to a plain up-to-date result.)
    reconcile_pending = (
        _reconcile_pending(args)
        if (plan.workspace is not None and not getattr(args, 'no_reconcile', False))
        else False
    )

    if getattr(args, 'check', False):
        if up_to_date and not reconcile_pending:
            term.summary('already up to date', stream=sys.stdout)
        elif up_to_date:
            term.step('info', 'reconcile pending',
                      detail='code is current — run `daecore reconcile`', stream=sys.stdout)
        else:
            term.step('info', 'update available',
                      detail='run `daecore update` to apply', stream=sys.stdout)
        return 0

    if up_to_date:
        if reconcile_pending:
            # Code current, only a reconcile is pending — run it directly through
            # the installed exe. NO reinstall: reconcile touches data, not the
            # executables, so it needs no handoff, and skipping the install keeps
            # a persistently-failing reconcile from looping full reinstalls.
            term.summary('code up to date — running the pending reconcile', stream=sys.stdout)
            print()
            reconcile_cmd = [daecore_exe_pre]
            if getattr(args, 'config', None):
                reconcile_cmd += ['--config', str(args.config)]
            reconcile_cmd.append('reconcile')
            return _run(reconcile_cmd, check=False, quiet=False, cwd=str(plan.workspace))
        term.summary('already up to date — nothing to install', stream=sys.stdout)
        return 0

    t_start = time.monotonic()

    with _Step('stop daemon') as step:
        step.done() if _stop_daemon() else step.skip('not running')

    if _needs_detached_handoff():
        return _handoff_install(plan, args, source_hash=source_hash)

    import shutil
    pipx_exe = shutil.which('pipx')
    if not pipx_exe:
        print('ERROR: pipx not found on PATH.', file=sys.stderr)
        return 2

    # Pin PIPX_HOME to the home of the venv pipx is managing so that a pipx
    # whose PIPX_HOME env var differs from the running venv's location still
    # installs into and queries the correct venv.  Layout: PIPX_HOME/venvs/<pkg>.
    pipx_home_env = {'PIPX_HOME': str(plan.venv_root.parent.parent)}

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
                # Pass PIPX_HOME so pipx targets the venv it owns, not whatever
                # its ambient PIPX_HOME env var points at (may differ on machines
                # with non-standard pipx home locations).
                _run(cmd, quiet=True, env=pipx_home_env)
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

        # Post-install reconciliation runs through the NEW executable only.
        reconcile_rc = 0
        host_rc = 0
        # Host configs are global — refresh them regardless of whether cwd
        # holds a daecore.toml.  Without this, global-only installs silently
        # leave stale host files while `update --check` reports "up to date".
        with _Step('host configs') as step:
            host_rc = _run([daecore_exe, 'setup', '--host', 'all', '--yes'],
                           check=False, quiet=True)
            step.done() if host_rc == 0 else step.fail(
                f'setup exit {host_rc} — host configs may be stale')
        # Fingerprint-driven reconcile (schema/embedder/classifier -> refresh
        # / reclassify, as needed) requires a workspace (no index = nothing to
        # reconcile against). `--no-reconcile` defers everything to a later
        # manual `daecore reconcile`. Runs through the NEW executable as a
        # STREAMED subprocess (stdout inherited, not captured) so its own TUI
        # -- one step per planned reconcile, cost-tagged -- renders live
        # instead of being captured and re-narrated here; this is the ONE
        # shared planner + executor both update paths invoke — the
        # detached Windows updater calls the identical verb (see
        # `reconcile_schema` in `_HANDOFF_BODY`). cwd=workspace + forwarded
        # --config so the subprocess resolves the SAME workspace the update
        # targeted (parity with the detached twin).
        if plan.workspace is not None and not getattr(args, 'no_reconcile', False):
            print()
            reconcile_cmd = [daecore_exe]
            if getattr(args, 'config', None):
                reconcile_cmd += ['--config', str(args.config)]
            reconcile_cmd.append('reconcile')
            reconcile_rc = _run(reconcile_cmd, check=False, quiet=False, cwd=plan.workspace)
    finally:
        try:
            update_lock.unlink()
        except OSError:
            pass

    total = _fmt_secs(time.monotonic() - t_start)
    version_after = _installed_version(plan.venv_root)
    # Record source currency once install + host-config refresh succeed —
    # DECOUPLED from reconcile_rc. A failed reconcile is retried via
    # `daecore reconcile`, never by reinstalling identical code: coupling the
    # marker to reconcile looped `update` forever (every run reinstalled to
    # re-attempt a reconcile that kept failing). Host staleness keeps its own
    # guard — a failed `setup` withholds the marker so stale host wiring still
    # forces a re-run — and `_is_up_to_date` re-probes templates + index schema.
    if host_rc == 0:
        _write_update_marker(source_hash, version_after, str(plan.venv_root), source=plan.install_spec)
    final_rc = reconcile_rc or host_rc
    if final_rc == 0:
        _changed_panel(plan.current_version, version_after, mode,
                       had_workspace=plan.workspace is not None,
                       schema_action='ok' if reconcile_rc == 0 else 'see reconcile output above')
        # Bring the daemon back up on the freshly installed code so the new
        # surface is live immediately — no separate `daecore restart`. Runs the
        # NEW executable, AFTER the update lock is released above (the launcher
        # refuses to spawn a daemon while the lock is held). Best-effort: a
        # restart hiccup must not fail an install that already succeeded — the
        # next MCP call relaunches the daemon lazily regardless. `--no-restart`
        # opts out (CI/headless where no daemon should be spawned).
        restarted = False
        if not getattr(args, 'no_restart', False):
            with _Step('restart daemon') as step:
                rc = _run([str(_exe(plan.venv_root, 'daecore')), 'restart'],
                          check=False, quiet=True)
                if rc == 0:
                    restarted = True
                    step.done()
                else:
                    step.fail('daemon will relaunch on the next tool call')
        term.summary('update complete', elapsed=total, stream=sys.stdout)
        if restarted:
            print(term.style('  daemon restarted on the new code; connected hosts '
                             'reattach on the next tool call', 'dim', stream=sys.stdout))
        else:
            print(term.style('  reconnect the daecore MCP server to load the new code',
                             'dim', stream=sys.stdout))
    else:
        # Don't report success — and don't write the no-op marker — over an
        # unresolved failure; exit nonzero so CI/scripts see it (diagnostics
        # were printed above).
        term.summary('update finished with errors', elapsed=total, ok=False, stream=sys.stdout)
        if host_rc:
            print(term.style('  host config refresh failed — re-run `daecore setup` '
                             '(see output above)', 'dim', stream=sys.stdout))
        if reconcile_rc:
            print(term.style('  re-run `daecore reconcile` to retry (see output above)',
                             'dim', stream=sys.stdout))
    return final_rc


__all__ = [
    'UpdatePlan', 'build_plan', 'cmd_update', 'resolve_source',
]
