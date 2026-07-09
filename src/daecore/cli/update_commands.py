"""`daecore update` — one-command version promotion, side-by-side.

Composes the whole activation sequence that otherwise takes manual steps:
install a new runtime, flip the pointer, stop the running daemon, re-render
the workspace's host templates, and reconcile the index against the freshly
installed code.

Side-by-side, never in place (canon § 6): the update runs FROM the current
runtime and provisions a fresh ``~/.daecore/runtime/daecore-<version>/``
without touching a single file in the running one, then atomically flips
``runtime/current`` (``daemon.runtime`` owns the pointer, the flip, and the
rollback marker). Because no busy executable is ever overwritten, there is no
detached handoff and no platform split — one continuous process on Windows and
POSIX alike. The first update on a legacy pipx-only install provisions the
runtime root (the one-time migration); every later update installs beside the
active runtime and flips.

Self-replacement discipline still holds: this process's in-memory modules are
the OLD runtime's, so every post-flip step (warm, setup, reconcile, restart)
executes as a SUBPROCESS of the NEW runtime's executables; nothing after the
flip trusts in-process imports of daecore code.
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

# Terminal presentation rides `daecore.term` exclusively (C6): a live
# `term.task` spinner per captured stage, `term.step`/`summary`/`panel` for
# results. No cursor repositioning outside term's live regions: subprocess
# output (pipx, refresh) streams between step lines, so the transcript stays
# readable in logs and CI.

def _stage(label: str):
    """A live spinner for one blocking, captured update stage (stdout)."""
    return term.task(label, stream=sys.stdout)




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
    workspace: Path | None = None          # cwd when it holds a daecore.toml (config override)
    workspace_label: str | None = None     # registered-workspace name (global registry; gates reconcile)
    stored_schema_version: str | None = None


def build_plan(args) -> UpdatePlan:
    venv_root = _venv_root()
    install_spec = resolve_source(getattr(args, 'source', None))
    try:
        from importlib.metadata import version as _pkg_version
        current = _pkg_version('daecore')
    except Exception:  # noqa: BLE001 — version display is best-effort
        current = None
    # `workspace` stays the cwd-if-it-holds-a-daecore.toml Path (cwd override for the
    # template probe and the post-install reconcile). Workspace PRESENCE is
    # `workspace_label`: the global registry knows absorbed directories regardless of
    # a local daecore.toml (an optional override) — so probe the schema unconditionally.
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
    this directory has not been absorbed. Independent of any local daecore.toml.

    The reconcile gate keys on this value (``has_workspace``), so a probe failure
    is no longer cosmetic: None reads as "not a workspace" and skips reconcile.
    The clean not-registered case returns None through the explicit branch below;
    the except covers only a genuinely broken probe (unreadable registry, identity
    failure). It stays fail-soft — a registry hiccup must never block or fail the
    update — but it says so on stderr instead of skipping silently.
    """
    try:
        from daecore.workspace.identity import identify_workspace
        from daecore.workspace.registry import load_registry
        ident = identify_workspace(Path.cwd())
        reg = load_registry()
        if reg is not None and reg.get(ident.workspace_id) is not None:
            return ident.display_name
        return None
    except Exception as exc:  # noqa: BLE001 — fail-soft: a broken probe must never block the update
        print(term.style(
            f'· workspace probe failed ({exc.__class__.__name__}) — treating cwd as not a '
            f'workspace; reconcile will be skipped, run `daecore reconcile` manually',
            'dim', stream=sys.stderr), file=sys.stderr)
        return None


def _stored_index_schema_version() -> str | None:
    """schema_version meta of the workspace index, or None. Read with the
    CURRENT (pre-update) code — a plain sqlite read whose contract has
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
    source_hash: str | None, version: str | None, runtime_target: str,
    source: str | None = None,
) -> None:
    """Persist the installed source fingerprint, bound to the runtime target it
    was flipped TO. Best-effort: a marker write failure must never fail an
    otherwise-successful update — it only forfeits the next run's short-circuit.

    The marker lives under DAECORE_HOME (per-home); recording the flipped
    ``runtime/current`` target lets ``_is_up_to_date`` refuse a no-op only while
    that exact runtime is still active — after a side-by-side flip, a stale
    binding to the source venv would make every run reinstall. ``source`` (the
    resolved install spec) is recorded so a later bare ``daecore update`` can
    reuse it instead of defaulting to the unpublished ``daecore`` package name."""
    if not source_hash:
        return
    try:
        path = _update_marker_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            'source_hash': source_hash, 'version': version,
            'runtime_target': runtime_target,
        }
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
            capture_output=True, text=True, encoding='utf-8', errors='replace',
        )
    except OSError:
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None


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
        encoding='utf-8', errors='replace',  # daecore emits UTF-8 glyphs; never cp1252-decode
    )
    return proc.returncode == 0


def _is_up_to_date(
    plan: UpdatePlan, daecore_exe: str, source_hash: str | None,
    current_rt: Path | None,
) -> bool:
    """True when nothing an update would do is pending: the installed source
    matches the recorded fingerprint, host templates are current, AND (when an
    index exists) the index schema is current.

    Fail-safe toward DOING the update: any unknown (published spec, missing
    marker, marker bound to a different runtime, unreadable index, stale
    templates) returns False, so the only path that short-circuits is a
    provably-current one.

    Currency is bound to the ACTIVE runtime target (``current_rt``), not the
    source venv — after a side-by-side flip the two differ, and comparing to the
    source venv would make every post-flip run reinstall (R8).

    Host templates are global — the staleness probe runs regardless of whether
    cwd holds a daecore.toml.  Index schema reconcile is gated on a real stored
    version because there is nothing to compare against when no index exists."""
    if source_hash is None:
        return False
    marker = _read_update_marker()
    if marker.get('source_hash') != source_hash:
        return False
    if marker.get('runtime_target') != (str(current_rt) if current_rt is not None else ''):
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
    relaunches from the updated install. Returns True when one was stopped.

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
    except Exception:  # noqa: BLE001 — a missing/stale pidfile must not block the update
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
        # daecore forces its own stdout to UTF-8 (cli/__init__), so a captured
        # daecore subprocess emits UTF-8 (the ▍ header is E2 96 8D) — decode it
        # as UTF-8, never the Windows cp1252 locale default that text=True picks
        # (a stray byte like 0x8d crashes the capture reader thread).
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              encoding='utf-8', errors='replace', env=merged_env, cwd=cwd)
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
         no uv. `venv_root` defaults to the venv this CLI runs from; a caller
         may pass a specific venv to prefer the `uv` bundled inside it.
    """
    import shutil
    on_path = shutil.which('uv')
    if on_path:
        return on_path
    root = venv_root if venv_root is not None else _venv_root()
    candidate = _exe(root, 'uv')
    return str(candidate) if candidate.exists() else None


def _build_wheel_once(install_spec: str) -> tuple[str, str] | None:
    """Build the daecore wheel from a LOCAL tree once; return (wheel_path, version).

    ``None`` when ``install_spec`` is a published package name — there is no local
    tree to build and the default PyPI install seam handles it. Fail-loud on a
    local tree that will not build: a ``--source`` update must never silently
    fall back to the published ``daecore`` package (which is on no registry
    pre-public and would fail with a confusing resolver error).
    """
    if not os.path.isdir(install_spec):
        return None
    import tempfile
    wheel_dir = tempfile.mkdtemp(prefix='daecore-wheel-')
    rc = _run(
        [sys.executable, '-m', 'pip', 'wheel', '--no-deps', '-w', wheel_dir, install_spec],
        check=False, quiet=True,
    )
    wheels = [n for n in os.listdir(wheel_dir) if n.endswith('.whl')] if rc == 0 else []
    if not wheels:
        raise RuntimeError(f'failed to build a daecore wheel from {install_spec}')
    wheel = os.path.join(wheel_dir, wheels[0])
    # daecore-<version>-py3-none-any.whl -> version is the second '-'-split field.
    version = wheels[0].split('-')[1]
    return wheel, version


def _runtime_pip_install(artifact: str):
    """An ``install_side_by_side`` ``pip_install`` seam that installs a prebuilt
    wheel (WITH its dependencies) into the fresh runtime venv.

    uv when available — it hardlinks from a shared cache instead of pip's
    copy+unpack, so a full fresh-venv dependency install stays fast (and avoids
    the per-file Defender scans that dominate a Windows install). uv resolved
    from the CURRENT runtime installs cross-venv via ``--python``; the fresh
    venv has no uv yet. Falls back to the fresh venv's own pip.
    """
    def _install(venv_dir: Path, _target_version: str) -> None:
        from daecore.daemon.auto_update import _venv_pip_executable
        venv_python = str(_exe(venv_dir, 'python'))
        uv = _uv_exe()
        if uv:
            _run([uv, 'pip', 'install', '--python', venv_python, artifact], quiet=True)
        else:
            _run([str(_venv_pip_executable(venv_dir)), 'install', artifact], quiet=True)
    return _install


def _update_lock_path() -> Path:
    """The launcher refuses to spawn daemons/relays while this exists —
    hosts reconnecting mid-update would re-lock the executables being
    replaced (see scripts/mcp_launcher._update_in_progress). The launcher
    ages the lock out after 600s, so a long update refreshes its mtime
    between steps (``_touch_lock``)."""
    from daecore.paths import home
    return home() / 'update.lock'


def _touch_lock(lock: Path) -> None:
    """Refresh the update lock's mtime so the launcher's staleness gate
    (mcp_launcher._UPDATE_LOCK_MAX_AGE_SEC, 600s) never ages it out mid-update
    — a long reconcile could otherwise let a reconnecting host re-lock the
    runtime being installed. Best-effort: a touch failure never fails the
    update."""
    try:
        lock.touch()
    except OSError:
        pass


def _accelerated_gpu_package(python_exe: str) -> str | None:
    """The accelerated ONNX Runtime flavor serving ``python_exe``'s venv, if any.

    A fresh runtime venv installs the CPU ``onnxruntime`` (transitive via
    fastembed); when the prior runtime ran an accelerated flavor it is
    re-applied so the new runtime keeps GPU embedding rather than silently
    dropping to CPU."""
    proc = subprocess.run(
        [python_exe, '-c',
         "import onnxruntime; print(';'.join(onnxruntime.get_available_providers()))"],
        capture_output=True, text=True, encoding='utf-8', errors='replace',
    )
    if proc.returncode != 0:
        return None
    providers = proc.stdout.strip()
    if 'DmlExecutionProvider' in providers:
        return 'onnxruntime-directml'
    if 'CUDAExecutionProvider' in providers:
        return 'onnxruntime-gpu'
    return None


def _gc_runtimes(runtime_root: Path, *, keep: set[Path]) -> list[str]:
    """Remove stale ``runtime/daecore-*`` dirs, keeping ``keep`` (current +
    rollback).

    Rename-first (``dir -> dir.gc-tmp``) so a dir a straggler process still
    holds open is skipped cleanly instead of half-deleted: the rename fails
    atomically on a locked dir (reported as a ▲ note), and ``.gc-tmp`` dirs are
    ignored by ``runtime.find_repair_target`` so a rename-then-crash never
    resurrects one. Returns the names of dirs that could not be reclaimed."""
    import shutil
    notes: list[str] = []
    if not runtime_root.exists():
        return notes
    keep_resolved = {p.resolve() for p in keep if p is not None}
    for cand in sorted(runtime_root.glob('daecore-*')):
        if not cand.is_dir() or cand.name.endswith('.gc-tmp'):
            continue
        try:
            if cand.resolve() in keep_resolved:
                continue
        except OSError:
            continue
        tmp = cand.with_name(cand.name + '.gc-tmp')
        try:
            cand.rename(tmp)  # atomic; fails if a process holds the dir open
        except OSError:
            notes.append(cand.name)
            continue
        shutil.rmtree(tmp, ignore_errors=True)
    return notes


def _update_receipt(
    version_before: str | None,
    version_after: str | None,
    mode: str,
    elapsed: str,
    *,
    had_workspace: bool,
    reconcile_rc: int,
    host_rc: int,
    restarted: bool,
    ok: bool,
) -> None:
    """One closing summary (canon § 6.7): version transition, mode, reconcile
    outcome, daemon state. Quiet-instrument shape; the recurring update moment
    earns the density-ramp brand banner (interactive TTY only — silent when
    piped, so machine consumers see only data)."""
    if not ok:
        term.summary('update finished with errors', elapsed=elapsed, ok=False, stream=sys.stdout)
        if host_rc:
            print(term.style('  host config refresh failed — re-run `daecore setup` '
                             '(see output above)', 'dim', stream=sys.stdout))
        if reconcile_rc:
            print(term.style('  re-run `daecore reconcile` to retry (see output above)',
                             'dim', stream=sys.stdout))
        return

    if version_before and version_after and version_before != version_after:
        ver = f'{version_before} {term.arrow(sys.stdout)} {version_after}'
    else:
        ver = version_after or version_before or 'unknown'
    rows = [('version', ver), ('mode', mode)]
    if had_workspace:
        rows.append(('reconcile', 'ok' if reconcile_rc == 0 else 'see output above'))
    rows.append(('daemon',
                 'restarted on new runtime' if restarted else 'relaunches on next tool call'))
    term.panel('changed', rows, stream=sys.stdout)
    term.summary('update complete', elapsed=elapsed, stream=sys.stdout)
    from daecore.term import brand_banner
    brand_banner(version=version_after, tagline='updated', stream=sys.stdout)


def cmd_update(args) -> int:
    """Update daecore side-by-side, then reconcile daemon, templates, and index.

    Two modes on one verb: ``--enable``/``--disable`` configure the daemon's
    background auto-update policy and exit; a bare invocation installs a new
    runtime BESIDE the current one and flips ``runtime/current`` to it.

    Side-by-side, never in place (canon § 6): the update runs FROM the current
    runtime and provisions a fresh ``~/.daecore/runtime/daecore-<version>/``
    without touching a single file in the running one, so there is no busy-exe
    lock to dodge and no detached handoff on any platform. The first update on a
    legacy pipx-only install provisions the runtime root (the one-time
    migration); every later update installs beside the active runtime and flips.

    Exit codes: OK on a clean install (a schema change that needs a full rebuild
    is not an error — it exits OK with a ``daecore refresh`` hint); FAILED when
    the install, host-config, or reconcile step fails; USAGE for a bad
    ``--source``.
    """
    from daecore.cli import exit_codes

    # --- Auto-update policy toggle (no install). ---
    if getattr(args, 'enable', False) or getattr(args, 'disable', False):
        from daecore.daemon.update_config import set_auto_update
        project_root = Path(getattr(args, 'project_root', None) or Path.cwd()).resolve()
        enabled = bool(getattr(args, 'enable', False))
        changed_path = set_auto_update(project_root=project_root, enabled=enabled)
        state = 'enabled' if enabled else 'disabled'
        print(f'daecore update: auto-update {state} ({changed_path})')
        return exit_codes.OK

    try:
        plan = build_plan(args)
    except ValueError as e:
        print(f'ERROR: {e}', file=sys.stderr)
        return exit_codes.USAGE

    from daecore.daemon import auto_update, runtime

    current_rt = runtime.current_target()
    migrating = current_rt is None and _is_pipx_venv(plan.venv_root)
    # The pre-update executable: the active runtime's, or (first migration) this
    # pipx venv's. Used only for the currency probe and the GPU-flavor carry-over.
    pre_venv = current_rt if current_rt is not None else plan.venv_root
    daecore_exe_pre = str(_exe(pre_venv, 'daecore'))

    mode = 'from source' if os.path.isdir(plan.install_spec) else 'from PyPI'
    term.header('daecore update', mode, stream=sys.stdout)
    term.panel('target', [
        ('version', plan.current_version or 'unknown'),
        ('source', plan.install_spec),
        ('workspace', plan.workspace_label or 'not absorbed (run `daecore absorb`)'),
        ('runtime',
         current_rt.name if current_rt is not None else 'pipx venv (first update migrates)'),
    ], stream=sys.stdout)

    # Workspace presence gates the reconcile steps. The registry label covers the
    # zero-config case (absorbed directory, no local daecore.toml) — gating on the
    # toml alone silently skipped reconcile on exactly the default setup.
    has_workspace = plan.workspace is not None or plan.workspace_label is not None
    reconcile_cwd = str(plan.workspace or Path.cwd())

    # --- Currency probe (before any install). ---
    source_hash = _source_tree_hash(plan.install_spec)
    full = bool(getattr(args, 'full', False))
    up_to_date = (not full) and _is_up_to_date(plan, daecore_exe_pre, source_hash, current_rt)
    reconcile_pending = (
        _reconcile_pending(args)
        if (has_workspace and not getattr(args, 'no_reconcile', False))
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
        return exit_codes.OK

    if up_to_date:
        if reconcile_pending:
            # Code current, only a reconcile pending — run it directly through the
            # current runtime's exe. No reinstall: reconcile touches data, not the
            # executables, so a persistently-failing reconcile never loops installs.
            term.summary('code up to date — running the pending reconcile', stream=sys.stdout)
            print()
            reconcile_cmd = [daecore_exe_pre]
            if getattr(args, 'config', None):
                reconcile_cmd += ['--config', str(args.config)]
            reconcile_cmd.append('reconcile')
            rc = _run(reconcile_cmd, check=False, quiet=False, cwd=reconcile_cwd)
            return exit_codes.OK if rc == 0 else exit_codes.FAILED
        term.summary('already up to date — nothing to install', stream=sys.stdout)
        return exit_codes.OK

    if migrating:
        term.step('info', 'one-time migration',
                  detail='provisioning the side-by-side runtime root', stream=sys.stdout)

    # --- Resolve the target: build the wheel (--source) or PyPI latest. ---
    t_start = time.monotonic()
    try:
        built = _build_wheel_once(plan.install_spec)
    except RuntimeError as e:
        print(f'ERROR: {e}', file=sys.stderr)
        return exit_codes.FAILED
    if built is not None:
        artifact, base_version = built
        # A same-version rebuild of a local tree (changed source, unchanged
        # version) must still land in a fresh runtime dir rather than no-op on
        # the version match, so disambiguate the dir by a source-content hash.
        target_version = f'{base_version}+src{source_hash[:8]}' if source_hash else base_version
        pip_install = _runtime_pip_install(artifact)
    else:
        poll = auto_update.poll_pypi_latest()
        if poll.error or not poll.latest_version:
            print(f'ERROR: could not resolve a PyPI version to install: '
                  f'{poll.error or "no version returned"}', file=sys.stderr)
            return exit_codes.FAILED
        target_version = poll.latest_version
        pip_install = None  # the default seam installs daecore==<version>

    runtime_root = auto_update.default_runtime_root()
    # --full forces a fresh rebuild even when the target dir already exists
    # (install_side_by_side otherwise no-ops on a present dir).
    if full:
        existing = runtime_root / f'daecore-{target_version}'
        current_resolved = current_rt.resolve() if current_rt is not None else None
        if existing.exists() and existing.resolve() == current_resolved:
            # Never delete-then-rebuild the LIVE runtime to "force" a rebuild:
            # that opens a BROKEN window (current -> deleted dir) and cannot
            # replace the busy interpreter on Windows anyway. Side-by-side
            # rebuilds happen beside the active runtime, never in place. Leave
            # it; install_side_by_side no-ops on the already-current dir.
            term.step('info', 'full rebuild skipped',
                      detail='target is the active runtime — cannot rebuild in place',
                      stream=sys.stdout)
        elif existing.exists():
            auto_update._safe_remove_tree(existing)

    lock = _update_lock_path()
    lock.write_text(json.dumps({'pid': os.getpid()}), encoding='utf-8')
    host_rc = 0
    reconcile_rc = 0
    new_venv: Path | None = None
    try:
        # 1. Install side-by-side + flip current (writes the rollback marker and
        #    emits update.installed). Never touches the running runtime.
        with _stage(f'install runtime daecore-{target_version}') as step:
            outcome = auto_update.install_side_by_side(
                target_version=target_version,
                runtime_root=runtime_root,
                pip_install=pip_install,
            )
            if outcome.status == 'error':
                step.stop('fail', detail=outcome.detail)
                print(f'ERROR: {outcome.detail}', file=sys.stderr)
                return exit_codes.FAILED
            _touch_lock(lock)
            step.stop('ok', detail=None if outcome.status == 'installed' else outcome.status)
        new_venv = outcome.target_dir
        new_exe = str(_exe(new_venv, 'daecore'))
        new_python = str(_exe(new_venv, 'python'))

        # 2. Re-apply an accelerated ONNX flavor the fresh venv lost (its deps
        #    pull the CPU runtime). Best-effort — a failed restore renders ✗ but
        #    never aborts; the runtime still serves on CPU.
        gpu_package = _accelerated_gpu_package(str(_exe(pre_venv, 'python')))
        if gpu_package and _accelerated_gpu_package(new_python) is None:
            with _stage(f'restore {gpu_package}') as step:
                restore_rc = _run([new_python, '-m', 'pip', 'install', '--force-reinstall',
                                   '--no-deps', gpu_package], check=False, quiet=True)
                _touch_lock(lock)
                step.stop('ok') if restore_rc == 0 else step.stop(
                    'fail', detail=f'restore exit {restore_rc}')

        # 3. Stop the daemon AFTER the flip — the next MCP call / the restart
        #    below relaunches from the freshly flipped runtime.
        with _stage('stop daemon') as step:
            step.stop('ok') if _stop_daemon() else step.stop('skip', detail='not running')
        _touch_lock(lock)

        # 4. Warm the new runtime's models THROUGH the new exe, BEFORE reconcile,
        #    so the first reconcile does not ambush a cold classifier (canon § 6).
        if not getattr(args, 'skip_warm', False):
            with _stage('warm models') as step:
                warm_rc = _run([new_exe, 'warm'], check=False, quiet=True)
                _touch_lock(lock)
                step.stop('ok') if warm_rc == 0 else step.stop(
                    'fail', detail='models will warm on first use')

        # 5. Host configs — global; refresh through the NEW exe.
        with _stage('host configs') as step:
            host_rc = _run([new_exe, 'setup', '--host', 'all', '--yes'],
                           check=False, quiet=True)
            _touch_lock(lock)
            step.stop('ok') if host_rc == 0 else step.stop(
                'fail', detail=f'setup exit {host_rc} — host configs may be stale')

        # 6. Reconcile — streamed through the NEW exe, cwd=workspace (cwd when the
        #    workspace is registry-known without a local toml), forwarding
        #    --config (parity with the pre-side-by-side flow).
        if has_workspace and not getattr(args, 'no_reconcile', False):
            print()
            reconcile_cmd = [new_exe]
            if getattr(args, 'config', None):
                reconcile_cmd += ['--config', str(args.config)]
            reconcile_cmd.append('reconcile')
            reconcile_rc = _run(reconcile_cmd, check=False, quiet=False, cwd=reconcile_cwd)
            _touch_lock(lock)

        # 7. GC old runtimes, keeping whatever `current` and `rollback` point
        #    at RIGHT NOW — never `new_venv`. On the happy path current ==
        #    new_venv, but keying GC off new_venv while `current` is elsewhere
        #    (a build the pointer was never flipped onto) would delete the live
        #    `current` and brick the pointer. One health() snapshot yields both.
        rt_health = runtime.health()
        keep = {p for p in (rt_health.current_target, rt_health.rollback_target) if p is not None}
        locked = _gc_runtimes(runtime_root, keep=keep)
        if locked:
            term.step('warn', 'runtime gc',
                      detail=f'{len(locked)} dir(s) still in use — kept', stream=sys.stdout)
    finally:
        try:
            lock.unlink()
        except OSError:
            pass

    total = term._fmt_secs(time.monotonic() - t_start)
    version_after = _installed_version(new_venv) if new_venv is not None else None
    # Record currency bound to the FLIPPED runtime target (not the source venv),
    # so a later `_is_up_to_date` compares against runtime.current_target() —
    # otherwise every post-flip run reads a stale binding and reinstalls (R8).
    if host_rc == 0:
        current_after = runtime.current_target()
        _write_update_marker(
            source_hash, version_after,
            str(current_after) if current_after is not None else '',
            source=plan.install_spec,
        )

    final_rc = exit_codes.OK if (host_rc == 0 and reconcile_rc == 0) else exit_codes.FAILED

    # 8. Restart the daemon on the new runtime (unless opted out) — best-effort.
    restarted = False
    if final_rc == exit_codes.OK and not getattr(args, 'no_restart', False) and new_venv is not None:
        with _stage('restart daemon') as step:
            rc = _run([new_exe, 'restart'], check=False, quiet=True)
            if rc == 0:
                restarted = True
                step.stop('ok')
            else:
                step.stop('fail', detail='daemon will relaunch on the next tool call')

    # 9. Receipt.
    _update_receipt(
        plan.current_version, version_after, mode, total,
        had_workspace=has_workspace,
        reconcile_rc=reconcile_rc, host_rc=host_rc,
        restarted=restarted, ok=(final_rc == exit_codes.OK),
    )
    return final_rc


__all__ = [
    'UpdatePlan', 'build_plan', 'cmd_update', 'resolve_source',
]
