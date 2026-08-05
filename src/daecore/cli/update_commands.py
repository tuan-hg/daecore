"""`daecore update` — one-command version promotion, side-by-side.

Composes the whole activation sequence that otherwise takes manual steps:
install a new runtime, flip the pointer, stop the running daemon, re-render
the workspace's host templates, and reconcile the index against the freshly
installed code.

Side-by-side, never in place: the update runs FROM the current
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
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from daecore import term
from daecore.cli import data

# Terminal presentation rides `daecore.term` exclusively: the captured
# install stages flow through one live phase group, with `term.step`/
# `summary`/`panel` for results. No cursor repositioning outside term's live
# regions: subprocess output (pip, reconcile) streams between step lines, so
# the transcript stays readable in logs and CI.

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


_PUBLISHED_PIN_RE = re.compile(r'daecore==(?P<version>[A-Za-z0-9.!+]+)')


def _published_pin(spec: str) -> str | None:
    """The pinned version of an explicit published spec (``daecore==X``),
    else None. An explicit pin is the operator's override lane — it names
    the exact version, so the bare-run same-major guard does not apply
    (mirroring the local-tree rule: an explicit source IS the policy)."""
    m = _PUBLISHED_PIN_RE.fullmatch(spec)
    return m.group('version') if m else None


def resolve_source(source: str | None) -> str:
    """The pip/pipx install spec: an explicit local tree (validated to look like
    one), an explicit pinned published spec (``daecore==X``), else the source
    recorded by the LAST successful update, else the published package name.

    The marker fallback lets a local-only / pipx-installed-from-path daecore run a
    bare `daecore update` without re-passing --source. Without it, a bare update
    resolves to the published name `daecore`, which is on no registry, and fails
    with a confusing "daecore was not found in the package registry" resolver
    error."""
    if not source:
        recorded = _read_update_marker().get('source')
        if recorded and (Path(recorded) / 'pyproject.toml').exists():
            # `cmd_update` renders the recalled tree as a visible info line
            # after its header — resolution itself stays silent.
            return str(Path(recorded).resolve())
        return 'daecore'
    if _published_pin(source) is not None:
        return source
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
    # a local daecore.toml (an optional override).
    workspace = Path.cwd() if (Path.cwd() / 'daecore.toml').exists() else None
    return UpdatePlan(
        venv_root=venv_root,
        install_spec=install_spec,
        current_version=current,
        workspace=workspace,
        workspace_label=_cwd_workspace_label(),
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
        term.step(
            'warn', f'workspace probe failed ({exc.__class__.__name__})',
            detail=(
                'treating cwd as not a workspace; reconcile will be skipped. '
                'Run `daecore reconcile` manually'
            ),
            stream=sys.stderr,
        )
        return None


def _update_marker_path() -> Path:
    """Where the last installed source fingerprint is recorded so a re-run with
    no source change short-circuits to a clean 'already up to date' result."""
    from daecore.paths import home
    return home() / 'update-state.json'


_HASH_SKIP_DIRS = {'__pycache__'}
_HASH_SKIP_SUFFIXES = {'.pyc', '.pyo'}
_HASH_SKIP_NAMES = {'.DS_Store'}


def source_tree_hash(install_spec: str) -> str | None:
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
    ``runtime/current`` target lets ``_code_current`` refuse a no-op only while
    that exact runtime is still active — after a side-by-side flip, a stale
    binding to the source venv would make every run reinstall. ``source`` (the
    resolved install spec) is recorded so a later bare ``daecore update`` can
    reuse it instead of defaulting to the unpublished ``daecore`` package name."""
    if not source_hash:
        return
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect

    require_operation_authority(Authority.CONFIGURATION, Effect.MUTATE)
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
        [daecore_exe, 'setup', '--check'],
        cwd=str(workspace), capture_output=True, text=True,
        encoding='utf-8', errors='replace',  # daecore emits UTF-8 glyphs; never cp1252-decode
    )
    return proc.returncode == 0


def _code_current(source_hash: str | None, current_rt: Path | None) -> bool:
    """True when the active runtime already carries exactly this source tree:
    the recorded install fingerprint matches the tree AND is bound to the
    ACTIVE runtime target — after a side-by-side flip the marker names the
    flipped target, so a stale binding to the source venv can't make every
    post-flip run reinstall.

    Fail-safe toward DOING the update: any unknown (published spec — no
    inspectable tree, missing marker, marker bound to a different runtime)
    returns False, so the only path that skips the install is provably current.

    Deliberately CODE currency only. Stale host templates and pending
    fingerprint reconciles are not code staleness — each converges through its
    own verb (`setup` / `reconcile`) in ``cmd_update``; folding them in here
    made every run reinstall identical code without fixing what was actually
    stale."""
    if source_hash is None:
        return False
    marker = _read_update_marker()
    if marker.get('source_hash') != source_hash:
        return False
    return marker.get('runtime_target') == (str(current_rt) if current_rt is not None else '')


def _published_code_current(
    target_version: str,
    current_rt: Path | None,
) -> bool:
    """True when the active managed runtime is exactly the published target.

    A matching package version in the pipx seed is insufficient: the first
    managed update must still migrate that seed into ``runtime/current``.
    Requiring both the runtime-directory identity and its out-of-process
    distribution version also prevents a same-base local ``+src`` runtime from
    being mistaken for the published artifact.
    """
    if current_rt is None:
        return False
    if current_rt.name != f'daecore-{target_version}':
        return False
    return _installed_version(current_rt) == target_version


def _reconcile_pending(args) -> bool:
    """True when a fingerprint reconcile (schema / embedder / classifier) is
    pending for the current workspace — the drift `daecore reconcile` resolves.

    Separate from `_code_current` on purpose: the install marker records CODE
    currency, not reconcile currency, so a prior post-install reconcile that
    failed (e.g. the classifier bundle could not stage) leaves a fingerprint
    mismatch the code-currency check can't see. Detecting it lets `update` re-run
    just the reconcile without reinstalling identical code. Best-effort: any
    probe failure reads as 'not pending', so it never wedges or falsely triggers
    an update."""
    try:
        from daecore.cli.common import _load_config
        from daecore.cli.reconcile_commands import (
            _eligible_rules,
            _package_fingerprints,
            _stored_fingerprints_for,
        )
        from daecore.cli.update_reconcile import plan_reconciliations
        # Resolve the config ONCE and thread it to every leg. The stored anchors,
        # the eligible-rule filter, and the package fingerprints must all read the
        # SAME config: a config-dependent rule's package fingerprint (the embedder)
        # otherwise resolves from the ambient workspace-launch env while the stored
        # side read the resolved config -- a spurious mismatch that reports a
        # reconcile that isn't pending (or, symmetrically, masks a real one). The
        # detection pass (`drift_state.capture`) threads config the same way.
        config = _load_config(args)
        rules = _eligible_rules(config)
        return bool(plan_reconciliations(
            _stored_fingerprints_for(config),
            _package_fingerprints(rules, config),
            rules=rules,
        ))
    except Exception:  # noqa: BLE001 — a currency probe must never wedge update
        return False


def _reconcile_plan_empty(new_exe: str, config, cwd: str) -> bool:
    """True only when the NEW runtime's ``reconcile --check`` provably plans
    nothing: the no-drift exit code AND its no-op verdict text (belt and
    suspenders — an older runtime predating the drift exit code still reports
    the verdict text). Anything else — drift exit, probe crash, unexpected
    output — returns False so the real reconcile still streams: fail-safe
    toward reconciling, never toward silently skipping one."""
    cmd = [new_exe]
    if config:
        cmd += ['--config', str(config)]
    cmd += ['reconcile', '--check']
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              encoding='utf-8', errors='replace', cwd=cwd)
    except OSError:
        return False
    return proc.returncode == 0 and 'nothing to reconcile' in (proc.stdout or '')


def _remaining_reconcile_rules(new_exe: str, config, cwd: str) -> list[str] | None:
    """Names of the rules the NEW runtime still plans, or ``None`` on any
    probe failure.

    Distinguishes what a DRIFT exit from ``reconcile`` means: the classifier
    rule can only converge through ``daecore memory reclassify --all`` (an
    explicit offline operation), so the receipt must not send the operator
    back to a ``daecore reconcile`` that will return DRIFT forever."""
    cmd = [new_exe]
    if config:
        cmd += ['--config', str(config)]
    cmd += ['reconcile', '--json']
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              encoding='utf-8', errors='replace', cwd=cwd)
        payload = json.loads(proc.stdout or '{}')
        planned = payload.get('planned')
        if payload.get('ok') is not True or not isinstance(planned, list):
            return None
        return [
            str(rule.get('name'))
            for rule in planned
            if isinstance(rule, dict) and rule.get('name')
        ]
    except (OSError, ValueError):
        return None


def _pending_reconcile_hint(manual_rules: list[str] | None) -> str:
    """The command sequence that actually converges the remaining drift."""
    if manual_rules is not None and manual_rules and set(manual_rules) == {'classifier'}:
        return 'run `daecore memory reclassify --all`'
    if manual_rules and 'classifier' in manual_rules:
        return (
            'run `daecore reconcile`, then `daecore memory reclassify --all` '
            'for the classifier anchor'
        )
    return 'run `daecore reconcile`'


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
                rendered = tail if tail.endswith('\n') else tail + '\n'
                data.emit(rendered, stream=sys.stderr, end='', flush=True)
    else:
        proc = subprocess.run(cmd, env=merged_env, cwd=cwd)
    if check and proc.returncode != 0:
        raise RuntimeError(f'command failed (exit {proc.returncode}): {" ".join(cmd)}')
    return proc.returncode


def _refresh_host_configs(exe: str) -> int:
    """Converge Daecore-owned host blocks through ``exe``.

    ``--force`` is safe here because setup rewrites only sentinel-owned blocks
    and preserves surrounding user content; files without a Daecore marker are
    not overwritten. Both no-install healing and post-install refresh use this
    exact command so their ownership semantics cannot drift.
    """
    return _run(
        [exe, 'setup', '--refresh-templates', '--yes', '--force'],
        check=False,
        quiet=True,
    )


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
    """The launcher refuses to spawn daemons/relays while this lock is held
    by a live updater pid — hosts reconnecting mid-update would re-lock the
    executables being replaced (see scripts/mcp_launcher._update_in_progress,
    which reads the lock's JSON ``state``/``pid`` and the pid's liveness,
    never mtime). ``_touch_lock`` still refreshes mtime across long steps as
    a legacy, non-authoritative hint — no in-repo reader ages the lock out
    by elapsed time any more."""
    from daecore.paths import home
    return home() / 'update.lock'


def _touch_lock(lock: Path) -> None:
    """Refresh the update lock's mtime as a legacy, non-authoritative
    freshness hint across long install steps. Neither
    ``mcp_launcher._update_in_progress`` nor
    ``auto_update._manual_update_lock_is_fresh`` ages the lock out by
    mtime — both key on the JSON ``state``/``pid`` written at acquire time
    and the recorded pid's liveness, checked fresh on every read. Best-
    effort: a touch failure (or skipping this call) never fails the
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
    # Keep the child program simple to inspect by using an explicit exception-
    # tolerant distribution probe instead of importing packaging machinery in
    # this runtime process.  Some environments retain accelerated distribution
    # metadata while a newer CPU wheel owns the shared import namespace.
    probe = (
        "import importlib.metadata as m\n"
        "import json\n"
        "import sys\n"
        "import onnxruntime\n"
        "installed = []\n"
        "for name in ('onnxruntime', 'onnxruntime-directml', 'onnxruntime-gpu'):\n"
        "    try:\n"
        "        m.version(name)\n"
        "    except m.PackageNotFoundError:\n"
        "        continue\n"
        "    installed.append(name)\n"
        "print(json.dumps({\n"
        "    'providers': onnxruntime.get_available_providers(),\n"
        "    'distributions': installed,\n"
        "    'platform': sys.platform,\n"
        "}))\n"
    )
    proc = subprocess.run(
        [python_exe, '-c', probe],
        capture_output=True, text=True, encoding='utf-8', errors='replace',
        timeout=30,
    )
    if proc.returncode != 0:
        return None
    try:
        payload = json.loads(proc.stdout)
        providers = set(payload.get('providers') or ())
        distributions = set(payload.get('distributions') or ())
        platform = str(payload.get('platform') or sys.platform)
    except (TypeError, ValueError):
        return None
    if 'DmlExecutionProvider' in providers:
        return 'onnxruntime-directml'
    if 'CUDAExecutionProvider' in providers:
        return 'onnxruntime-gpu'
    if 'onnxruntime-directml' in distributions and platform == 'win32':
        return 'onnxruntime-directml'
    if 'onnxruntime-gpu' in distributions:
        return 'onnxruntime-gpu'
    if 'onnxruntime-directml' in distributions:
        return 'onnxruntime-directml'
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
    elapsed: str,
    *,
    reconcile_rc: int | None,
    host_rc: int,
    restarted: bool,
    ok: bool,
    reconcile_deferred: bool = False,
    reconcile_hint: str | None = None,
    connected: bool = False,
) -> None:
    """One closing summary: version transition, reconcile outcome
    (only when a reconcile actually ran — ``None`` means none was planned),
    daemon state. Quiet-instrument shape; the update moment closes with the
    Daecore wordmark (interactive TTY only — silent when piped, so
    machine consumers see only data).

    ``reconcile_deferred`` is the install-succeeded-but-reconcile-pending story:
    the code landed, but the post-install reconcile was held off (another lock
    holder) and is still owed. That is NOT an error (so it does not print the
    error tail), but it is NOT fully converged either — the verb exits DRIFT and
    the receipt says a `daecore reconcile` is pending."""
    if not ok and not reconcile_deferred:
        if host_rc:
            term.fix_hint('daecore setup', stream=sys.stdout)
        if reconcile_rc:
            term.fix_hint('daecore reconcile', stream=sys.stdout)
        if not connected:
            term.summary(
                'update failed',
                elapsed=elapsed,
                ok=False,
                stream=sys.stdout,
            )
        return

    if version_before and version_after and version_before != version_after:
        ver = f'{version_before} {term.arrow(sys.stdout)} {version_after}'
    else:
        ver = version_after or version_before or 'unknown'
    rows = [('version', ver)]
    if reconcile_deferred:
        rows.append((
            'reconcile',
            f"pending — {reconcile_hint or 'run `daecore reconcile`'}",
        ))
    elif reconcile_rc is not None:
        rows.append(('reconcile', 'ok' if reconcile_rc == 0 else 'see output above'))
    rows.append(('daemon',
                 'restarted on new runtime' if restarted else 'relaunches on next tool call'))
    term.panel('changed', rows, stream=sys.stdout)
    from daecore.term import brand_banner
    with term.suspend_live_output(stream=sys.stdout):
        brand_banner(
            version=version_after,
            tagline='runtime updated',
            stream=sys.stdout,
        )
    if not connected:
        term.summary(
            'runtime updated — reconcile pending'
            if reconcile_deferred
            else 'runtime updated and current',
            elapsed=elapsed, stream=sys.stdout,
        )


_UPDATE_JSON_SCHEMA = 1


def _emit_update_json(
    *,
    code_current: bool,
    templates_stale: bool,
    reconcile_pending: bool,
    seed_drift,
) -> int:
    """Machine-contract surface: the update-check assessment as a versioned
    JSON object (``update --check --json`` -- mirrors the ``reconcile --check
    --json`` pilot's shape and drift mapping).

    Reports pending work without ever installing (``--json`` implies
    ``--check``); exit mirrors the styled ``--check`` branch's findings so a
    consumer can key on either the code or the payload fields. Payload
    (additive-only from here):

    - ``code_current`` (bool): the active runtime already carries the
      resolved source tree.
    - ``templates_stale`` (bool): host templates need `daecore setup`.
      Always ``False`` when ``code_current`` is ``False`` -- the probe only
      runs on a code-current tree (mirrors the styled ``--check`` branch).
    - ``reconcile_pending`` (bool): a fingerprint reconcile (schema /
      embedder / classifier) is pending for the workspace. Always ``False``
      when ``code_current`` is ``False``, for the same reason -- and when no
      workspace is registered.
    - ``update_pending`` (bool): ``not code_current`` -- a bare
      ``daecore update`` would install something.
    - ``seed_drift`` (``{"seed_version": str, "active_version": str}`` or
      ``None``): non-null only when an external ``pipx upgrade`` put a newer
      base version in the pipx seed than the active runtime.

    Exit is ``DRIFT`` (3) when anything above is pending (an update,
    templates, a reconcile, or seed drift); ``OK`` (0) only when every field
    reads current/clear.
    """
    from daecore.cli import exit_codes, machine

    update_pending = not code_current
    drift = update_pending or templates_stale or reconcile_pending or seed_drift is not None
    machine.emit_success({
        'code_current': code_current,
        'templates_stale': templates_stale,
        'reconcile_pending': reconcile_pending,
        'update_pending': update_pending,
        'seed_drift': (
            {'seed_version': seed_drift.seed_version, 'active_version': seed_drift.active_version}
            if seed_drift is not None else None
        ),
    }, schema_version=_UPDATE_JSON_SCHEMA)
    return exit_codes.DRIFT if drift else exit_codes.OK


def cmd_update(args) -> int:
    """Run a managed update, using a lifecycle rail for mutating convergence."""
    from daecore.cli import exit_codes

    read_only = bool(getattr(args, 'json', False) or getattr(args, 'check', False))
    policy_toggle = getattr(args, 'auto', None) is not None
    if read_only or policy_toggle:
        return _cmd_update(args)

    rail = None

    def _activate_flow():
        nonlocal rail
        if rail is None:
            rail = term.lifecycle('daecore update', stream=sys.stdout)
            rail.__enter__()
        return rail

    try:
        rc = _cmd_update(args, activate_flow=_activate_flow)
        if rail is not None and not rail.finished:
            rail.finish(
                'complete'
                if rc == exit_codes.OK
                else 'partial'
                if rc == exit_codes.DRIFT
                else 'failed',
                detail='update did not reach a verified receipt',
            )
        return rc
    finally:
        if rail is not None:
            rail.__exit__(*sys.exc_info())


def _cmd_update(args, *, activate_flow=None) -> int:
    """Update daecore side-by-side, then reconcile daemon, templates, and index.

    Two modes on one verb: ``--auto on``/``--auto off`` configure the daemon's
    background auto-update policy and exit; a bare invocation installs a new
    runtime BESIDE the current one and flips ``runtime/current`` to it.

    Side-by-side, never in place: the update runs FROM the current
    runtime and provisions a fresh ``~/.daecore/runtime/daecore-<version>/``
    without touching a single file in the running one, so there is no busy-exe
    lock to dodge and no detached handoff on any platform. The first update on a
    legacy pipx-only install provisions the runtime root (the one-time
    migration); every later update installs beside the active runtime and flips.

    Exit codes: OK on a clean install (a schema change that needs a full rebuild
    is not an error — it exits OK with a ``daecore refresh`` hint); FAILED when
    the install, host-config, or reconcile step fails; USAGE for a bad
    ``--source``. ``--json`` emits the update-check assessment as a versioned
    JSON object and exits (implies ``--check``, never installs); see
    :func:`_emit_update_json` for the payload and its DRIFT/OK exit mapping.
    """
    from daecore.cli import exit_codes

    flow = None
    as_json = getattr(args, 'json', False)

    # --- Auto-update policy toggle (no install). ---
    auto = getattr(args, 'auto', None)
    if auto is not None:
        if as_json:
            from daecore.cli import machine
            machine.emit_error(
                '--auto cannot be combined with --json; the policy toggle writes '
                'config while --json must emit a read-only report.',
                schema_version=_UPDATE_JSON_SCHEMA,
            )
            return exit_codes.USAGE
        if getattr(args, 'check', False):
            term.step(
                'fail', '--auto cannot be combined with --check',
                detail='the policy toggle writes config while --check is read-only',
                stream=sys.stderr,
            )
            term.fix_hint('daecore update --help', stream=sys.stderr)
            term.summary('update request refused', ok=False, stream=sys.stderr)
            return exit_codes.USAGE
        from daecore.daemon.update_config import set_auto_update
        project_root = Path(getattr(args, 'project_root', None) or Path.cwd()).resolve()
        enabled = auto == 'on'
        changed_path = set_auto_update(project_root=project_root, enabled=enabled)
        state = 'enabled' if enabled else 'disabled'
        term.summary(f'auto-update {state} ({changed_path})', stream=sys.stdout)
        return exit_codes.OK

    try:
        plan = build_plan(args)
    except ValueError as e:
        if as_json:
            from daecore.cli import machine
            machine.emit_error(str(e), schema_version=_UPDATE_JSON_SCHEMA)
            return exit_codes.USAGE
        term.step('fail', 'invalid update source', detail=str(e), stream=sys.stderr)
        term.fix_hint('daecore update --help', stream=sys.stderr)
        term.summary('update request refused', ok=False, stream=sys.stderr)
        return exit_codes.USAGE
    except Exception as e:  # noqa: BLE001 — json contract: one envelope on ANY fault
        # `build_plan` touches the filesystem (source resolution, the update
        # marker, the workspace registry), so a PermissionError/OSError is
        # realistic. In `--json` mode it must still emit ONE parseable envelope —
        # unhandled, it would escape to the styled human boundary and hand a
        # machine consumer prose on stderr with empty stdout. A non-usage fault
        # is FAILED, not USAGE. The non-json path re-raises exactly as before
        # (no prior catch existed for a non-ValueError here).
        if as_json:
            from daecore.cli import machine
            machine.emit_error(str(e), schema_version=_UPDATE_JSON_SCHEMA)
            return exit_codes.FAILED
        raise

    from daecore.daemon import auto_update, runtime

    current_rt = runtime.current_target()
    migrating = current_rt is None and _is_pipx_venv(plan.venv_root)
    # The pre-update executable: the active runtime's, or (first migration) this
    # pipx venv's. Used only for the currency probe and the GPU-flavor carry-over.
    pre_venv = current_rt if current_rt is not None else plan.venv_root
    daecore_exe_pre = str(_exe(pre_venv, 'daecore'))

    # `--json` implies `--check` and never installs (the machine-readable
    # contract) -- every human-facing print from here through the currency probes
    # below is gated on it, so a `--json` run's stdout carries the versioned
    # envelope and NOTHING else (see `daecore.cli.machine`). The guard only
    # SKIPS these prints for `--json`; it never reorders them, so the styled
    # path keeps its exact output and timing.
    # Workspace presence gates the reconcile steps. The registry label covers the
    # zero-config case (absorbed directory, no local daecore.toml) — gating on the
    # toml alone silently skipped reconcile on exactly the default setup.
    has_workspace = plan.workspace is not None or plan.workspace_label is not None
    reconcile_cwd = str(plan.workspace or Path.cwd())

    def _stage(kind: str, label: str, detail: str | None = None) -> None:
        if flow is not None:
            flow.stage(kind, label, detail=detail)
        else:
            term.step('info', label, detail=detail, stream=sys.stdout)

    # --- Currency probes (before any install). Code currency alone decides
    # whether to install; stale host templates and pending fingerprint
    # reconciles converge through their own verbs (setup / reconcile) below —
    # reinstalling identical code never fixed either, it only looped installs.
    # The whole block is wrapped so a `--json` run reports a probe crash as a
    # versioned error envelope instead of a raw traceback; a non-json run
    # re-raises exactly as before (`raise` with no argument preserves it).
    published_poll = None
    published_target_version: str | None = None
    try:
        source_hash = source_tree_hash(plan.install_spec)
        full = bool(getattr(args, 'full', False))
        code_current = (not full) and _code_current(source_hash, current_rt)
        if source_hash is None and not full and not code_current:
            published_target_version = _published_pin(plan.install_spec)
            if published_target_version is None:
                published_poll = auto_update.poll_pypi_latest()
                if not published_poll.error:
                    published_target_version = published_poll.latest_version
            if published_target_version is not None:
                code_current = _published_code_current(
                    published_target_version,
                    current_rt,
                )
        seed_drift = None
        try:
            from daecore.daemon.auto_update import detect_seed_drift
            seed_drift = detect_seed_drift()
        except Exception:  # noqa: BLE001 — a currency probe must never wedge update
            seed_drift = None
        if seed_drift is not None:
            # An external `pipx upgrade` put newer code in the seed (drift is
            # newer-only by contract); the marker still matches the old runtime,
            # so the marker-based currency check cannot see it. A newer seed
            # means the code is NOT current — the normal install path converges
            # (side-by-side install + flip).
            code_current = False
        templates_stale = False
        reconcile_pending = False
        if code_current:
            # Host templates are global — probe regardless of a workspace toml,
            # falling back to cwd (`setup --check` does not require one).
            probe_cwd = plan.workspace if plan.workspace is not None else Path.cwd()
            templates_stale = not _templates_current(daecore_exe_pre, probe_cwd)
            if has_workspace and not getattr(args, 'no_reconcile', False):
                reconcile_pending = _reconcile_pending(args)
    except Exception as exc:  # noqa: BLE001 — a --json probe must fail as JSON,
        # not as a traceback, so a machine consumer always parses an envelope.
        if as_json:
            from daecore.cli import exit_codes, machine
            machine.emit_error(str(exc), schema_version=_UPDATE_JSON_SCHEMA)
            return exit_codes.FAILED
        raise

    if as_json:
        return _emit_update_json(
            code_current=code_current,
            templates_stale=templates_stale,
            reconcile_pending=reconcile_pending,
            seed_drift=seed_drift,
        )

    if getattr(args, 'check', False):
        mode = 'from source' if os.path.isdir(plan.install_spec) else 'from PyPI'
        term.header('daecore update', mode, stream=sys.stdout)
        if seed_drift is not None:
            term.step('warn', 'seed drift',
                      detail=(f'pipx-installed {seed_drift.seed_version} is '
                              f'newer than the active runtime '
                              f'{seed_drift.active_version} — `daecore update` converges'),
                      stream=sys.stdout)
        if not code_current:
            term.step('warn', 'update available',
                      detail='run `daecore update` to apply', stream=sys.stdout)
        else:
            if templates_stale:
                term.step('warn', 'host configs stale',
                          detail='`daecore update` refreshes them', stream=sys.stdout)
            if reconcile_pending:
                term.step('warn', 'reconcile pending',
                          detail='code is current — run `daecore reconcile`',
                          stream=sys.stdout)
            if not templates_stale and not reconcile_pending and seed_drift is None:
                term.summary('already up to date', stream=sys.stdout)
        drift = (
            (not code_current) or templates_stale or reconcile_pending
            or seed_drift is not None
        )
        if drift:
            term.summary(
                'changes pending',
                stream=sys.stdout,
            )
        return exit_codes.DRIFT if drift else exit_codes.OK

    if code_current and not templates_stale and not reconcile_pending:
        term.summary('all up to date — nothing to install', stream=sys.stdout)
        return exit_codes.OK

    if activate_flow is not None:
        flow = activate_flow()
        mode = 'source tree' if os.path.isdir(plan.install_spec) else 'published package'
        flow.stage(
            'resolved',
            'Resolve update plan',
            detail=f'{mode} · {plan.install_spec}',
        )
        flow.stage(
            'preflight',
            'Assess update currency',
            detail=(
                'code update required'
                if not code_current
                else 'host or data convergence required'
            ),
        )
        if not getattr(args, 'source', None) and os.path.isdir(plan.install_spec):
            term.step(
                'info',
                'using recorded source',
                detail=plan.install_spec,
                stream=sys.stdout,
            )

    if code_current:
        # Nothing to install. Converge whatever else went stale — templates
        # through setup, fingerprint drift through reconcile — and say so; a
        # run with nothing pending stays a one-line no-op.
        setup_rc = 0
        if templates_stale:
            if flow is not None:
                flow.stage(
                    'apply',
                    'Refresh host configurations',
                    detail='template drift on current runtime',
                )
            setup_rc = _refresh_host_configs(daecore_exe_pre)
            if setup_rc != 0:
                term.step(
                    'fail',
                    'host configuration refresh',
                    detail=f'setup exit {setup_rc} — host configs may be stale',
                    stream=sys.stdout,
                )
                term.fix_hint(
                    'daecore setup --refresh-templates --yes --force',
                    stream=sys.stdout,
                )
        rec_rc = 0
        if reconcile_pending:
            # Run it directly through the current runtime's exe. No reinstall:
            # reconcile touches data, not executables, so a persistently-
            # failing reconcile never loops installs.
            reconcile_cmd = [daecore_exe_pre]
            if getattr(args, 'config', None):
                reconcile_cmd += ['--config', str(args.config)]
            reconcile_cmd.append('reconcile')
            if flow is not None:
                flow.stage(
                    'apply',
                    'Reconcile data fingerprints',
                    detail='current runtime',
                )
            with term.suspend_live_output(stream=sys.stdout):
                rec_rc = _run(
                    reconcile_cmd,
                    check=False,
                    quiet=False,
                    cwd=reconcile_cwd,
                    env={'DAECORE_CLI_PARENT_FLOW': '1'},
                )
            if rec_rc == exit_codes.DRIFT:
                # Deferred, NOT converged: either another holder has
                # reconcile.lock, or the classifier anchor remains — that one
                # converges only through its dedicated offline verb, so the
                # owed action must name a command that can actually succeed.
                pending_hint = _pending_reconcile_hint(_remaining_reconcile_rules(
                    daecore_exe_pre, getattr(args, 'config', None), reconcile_cwd,
                ))
                term.step('warn', 'reconcile pending',
                          detail=f'{pending_hint} to converge',
                          stream=sys.stdout)
        if setup_rc != 0:
            if flow is None:
                term.summary('update failed', ok=False, stream=sys.stdout)
            return exit_codes.FAILED
        if rec_rc == exit_codes.DRIFT:
            if flow is not None:
                flow.finish('partial', detail=f'reconcile pending; {pending_hint}')
            else:
                term.summary(f'reconcile pending — {pending_hint}',
                             ok=True, stream=sys.stdout)
            return exit_codes.DRIFT
        if rec_rc != 0:
            if flow is None:
                term.summary('update failed', ok=False, stream=sys.stdout)
            return exit_codes.FAILED
        if flow is not None:
            flow.stage('verify', 'Verify convergence', detail='code current; drift cleared')
            flow.finish('complete', detail='all up to date')
        else:
            term.summary('already up to date', ok=True, stream=sys.stdout)
        return exit_codes.OK

    if migrating:
        term.step('info', 'one-time migration',
                  detail='provisioning the side-by-side runtime root', stream=sys.stdout)

    # --- Resolve the target: build the wheel (--source) or PyPI latest. ---
    t_start = time.monotonic()
    if flow is not None:
        flow.stage(
            'preflight',
            'Resolve update artifact',
            detail='build one wheel or pin a published version',
        )
    try:
        built = _build_wheel_once(plan.install_spec)
    except RuntimeError as e:
        term.step(
            'fail', 'update artifact build failed',
            detail=f'{e}; the active runtime is unchanged', stream=sys.stderr,
        )
        return exit_codes.FAILED
    if built is not None:
        artifact, base_version = built
        # A same-version rebuild of a local tree (changed source, unchanged
        # version) must still land in a fresh runtime dir rather than no-op on
        # the version match, so disambiguate the dir by a source-content hash.
        target_version = f'{base_version}+src{source_hash[:8]}' if source_hash else base_version
        pip_install = _runtime_pip_install(artifact)
    else:
        pinned = _published_pin(plan.install_spec)
        if pinned is not None:
            # Explicit `daecore==X`: the operator named the exact version, so
            # no policy gate applies — this is the override lane for a
            # breaking-version update after reviewing the changelog.
            target_version = pinned
        else:
            poll = published_poll or auto_update.poll_pypi_latest()
            if poll.error or not poll.latest_version:
                term.step(
                    'fail', 'could not resolve a PyPI version to install',
                    detail=(
                        f'{poll.error or "no version returned"}; the active '
                        'runtime is unchanged'
                    ),
                    stream=sys.stderr,
                )
                return exit_codes.FAILED
            target_version = poll.latest_version
            # Compatibility policy on the bare published run — the same rule the
            # auto-updater enforces (`evaluate_install_policy`) and the doctor
            # `update-available` check advertises. A breaking-version bump
            # (cross-major, or cross-minor under 0.x) can carry breaking changes;
            # crossing it must be an informed, explicit act.
            # FAIL CLOSED: if the installed version cannot be read (corrupted
            # dist-info on an already-degraded install), the compatibility
            # relationship is UNKNOWN, so the bare path is refused rather than
            # risking a silent breaking-version jump. The pinned
            # `--source daecore==X` lane stays open for an informed override in
            # both cases.
            if plan.current_version is None:
                term.step(
                    'fail', 'update policy',
                    detail=(
                        'cannot read the installed version, so a compatibility '
                        f'guarantee for {target_version} is not possible — '
                        'refusing the automatic update'
                    ),
                    stream=sys.stdout,
                )
                term.fix_hint(
                    f'daecore update --source daecore=={target_version}',
                    stream=sys.stdout,
                )
                return exit_codes.FAILED
            if not auto_update.is_same_major(target_version, plan.current_version):
                term.step(
                    'fail', 'breaking-version release',
                    detail=(f'{target_version} crosses a breaking version '
                            f'boundary (installed {plan.current_version}; under '
                            '0.x a minor bump is breaking) — not installed '
                            'automatically'),
                    stream=sys.stdout,
                )
                term.step(
                    'info', 'review the changelog before crossing a breaking version boundary',
                    stream=sys.stdout,
                )
                term.fix_hint(
                    f'daecore update --source daecore=={target_version}',
                    stream=sys.stdout,
                )
                return exit_codes.FAILED
        pip_install = None  # the default seam installs daecore==<version>

    runtime_root = auto_update.default_runtime_root()
    full_remove: Path | None = None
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
            full_remove = existing

    lock = _update_lock_path()
    _stage('preflight', 'Acquire update lock', str(lock))
    lock_handle = auto_update.acquire_update_lock(lock)
    if lock_handle is None:
        term.step(
            'fail',
            'another daecore update is already in flight '
            '(update.lock is held); wait for it to finish',
            detail=(
                'then re-run `daecore update`; the active runtime is unchanged'
            ),
            stream=sys.stderr,
        )
        return exit_codes.FAILED

    # Linearize managed runtime mutation against full uninstall/purge. The
    # update lock still arbitrates updater-vs-updater contention; this external
    # lease independently ensures either update owns the runtime/daemon window
    # or destructive maintenance owns the home-removal window, never both.
    from daecore.daemon.lifecycle_gate import (
        LifecycleGateError,
        LifecycleMode,
        acquire_lifecycle_lease,
    )
    _stage(
        'preflight',
        'Acquire maintenance lease',
        'exclude uninstall and purge during runtime mutation',
    )
    try:
        lifecycle_attempt = acquire_lifecycle_lease(
            LifecycleMode.MAINTENANCE,
            operation='update',
        )
    except (LifecycleGateError, OSError) as exc:
        lock_handle.release()
        with term.suspend_live_output(stream=sys.stderr):
            data.emit(json.dumps({
                'kind': 'daecore.lifecycle.maintenance',
                'active': True,
                'mode': None,
                'operation': 'update',
                'retryable': True,
                'reason': f'lifecycle control unavailable: {type(exc).__name__}: {exc}',
            }, sort_keys=True), stream=sys.stderr)
        return exit_codes.FAILED
    if lifecycle_attempt.lease is None:
        lock_handle.release()
        with term.suspend_live_output(stream=sys.stderr):
            data.emit(json.dumps({
                'kind': 'daecore.lifecycle.maintenance',
                **lifecycle_attempt.decision.as_dict(),
            }, sort_keys=True), stream=sys.stderr)
        return exit_codes.FAILED
    lifecycle_lease = lifecycle_attempt.lease

    host_rc = 0
    reconcile_rc: int | None = None   # None = no reconcile ran (nothing planned / skipped)
    reconcile_hint: str | None = None
    new_venv: Path | None = None
    try:
        if full_remove is not None:
            _stage('apply', 'Remove stale target runtime', str(full_remove))
            auto_update._safe_remove_tree(full_remove)
        # 1. Install and validate side-by-side before flipping current. The
        # candidate must import its real MCP server and pass `pip check`;
        # otherwise the previously selected runtime remains current.
        _stage(
            'apply',
            f'Install runtime daecore-{target_version}',
            'side-by-side install + readiness gate + atomic pointer flip',
        )
        from daecore.inference.accelerator import (
            CUDA_RUNTIME_PACKAGE,
            CUDA_RUNTIME_REQUIREMENT,
        )

        gpu_package = _accelerated_gpu_package(str(_exe(pre_venv, 'python')))

        def _prepare_candidate(candidate: Path) -> None:
            candidate_python = str(_exe(candidate, 'python'))
            if gpu_package and _accelerated_gpu_package(candidate_python) is None:
                install_requirement = (
                    CUDA_RUNTIME_REQUIREMENT
                    if gpu_package == CUDA_RUNTIME_PACKAGE
                    else gpu_package
                )
                _stage(
                    'apply',
                    f'Restore {gpu_package}',
                    'preserve accelerator flavor and dependencies',
                )
                restore_rc = _run(
                    [
                        candidate_python,
                        '-m',
                        'pip',
                        'install',
                        install_requirement,
                    ],
                    check=False,
                    quiet=True,
                )
                _touch_lock(lock)
                if restore_rc != 0:
                    term.step(
                        'warn',
                        f'{gpu_package} restore deferred',
                        detail=f'exit {restore_rc}; runtime serves on CPU',
                        stream=sys.stdout,
                    )
            auto_update.validate_runtime_candidate(candidate)

        outcome = auto_update.install_side_by_side(
            target_version=target_version,
            runtime_root=runtime_root,
            pip_install=pip_install,
            pre_activate=_prepare_candidate,
        )
        if outcome.status == 'error':
            term.step(
                'fail', 'side-by-side runtime installation failed',
                detail=(
                    f'{outcome.detail}; the current runtime pointer was '
                    'not promoted. Re-run `daecore update` after fixing the cause'
                ),
                stream=sys.stderr,
            )
            return exit_codes.FAILED
        _touch_lock(lock)
        if outcome.operation == 'adopted-existing':
            term.step(
                'info',
                'runtime target',
                detail=f'adopted existing daecore-{target_version}',
                stream=sys.stdout,
            )
        new_venv = outcome.target_dir
        new_exe = str(_exe(new_venv, 'daecore'))

        # 2. Stop the daemon AFTER the flip — the next MCP call / restart below
        # relaunches from the freshly flipped runtime.
        _stage('apply', 'Stop daemon', 'quiesce the previous runtime')
        if not _stop_daemon():
            term.step('info', 'daemon', detail='already stopped', stream=sys.stdout)
        _touch_lock(lock)

        # 3. Warm the new runtime before data reconciliation.
        if not getattr(args, 'skip_warm', False):
            _stage('apply', 'Warm runtime models', 'new runtime bundles')
            warm_rc = _run(
                [new_exe, 'runtime', 'warm'],
                check=False,
                quiet=True,
            )
            _touch_lock(lock)
            if warm_rc != 0:
                term.step(
                    'warn',
                    'model warmup deferred',
                    detail='models will warm on first use',
                    stream=sys.stdout,
                )

        # 4. Host configs — global; refresh through the NEW exe.
        _stage('apply', 'Refresh host configurations', 'run through the new runtime')
        host_rc = _refresh_host_configs(new_exe)
        _touch_lock(lock)
        if host_rc != 0:
            term.step(
                'fail',
                'host configuration refresh',
                detail=f'setup exit {host_rc}; host configs may be stale',
                stream=sys.stdout,
            )
            term.fix_hint(
                'daecore setup --refresh-templates --yes --force',
                stream=sys.stdout,
            )

        # 5. Reconcile — only when the NEW runtime actually plans work: a
        #    captured `reconcile --check` probe first, so a no-op never nests a
        #    'nothing to reconcile' screen inside the update (conditional steps
        #    render only when they run). Real work still streams through the
        #    NEW exe, cwd=workspace (cwd when the workspace is registry-known
        #    without a local toml), forwarding --config.
        if has_workspace and not getattr(args, 'no_reconcile', False):
            if _reconcile_plan_empty(new_exe, getattr(args, 'config', None), reconcile_cwd):
                _touch_lock(lock)
            else:
                _stage(
                    'apply',
                    'Reconcile data fingerprints',
                    'stream through the new runtime',
                )
                reconcile_cmd = [new_exe]
                if getattr(args, 'config', None):
                    reconcile_cmd += ['--config', str(args.config)]
                reconcile_cmd.append('reconcile')
                with term.suspend_live_output(stream=sys.stdout):
                    reconcile_rc = _run(
                        reconcile_cmd,
                        check=False,
                        quiet=False,
                        cwd=reconcile_cwd,
                        env={'DAECORE_CLI_PARENT_FLOW': '1'},
                    )
                if reconcile_rc == exit_codes.DRIFT:
                    # Deferred, NOT converged: either another holder has
                    # reconcile.lock, or a rule remains that only a dedicated
                    # verb can converge (the classifier anchor). Probe what
                    # the new runtime still plans so the owed action names a
                    # command that can actually succeed.
                    reconcile_hint = _pending_reconcile_hint(
                        _remaining_reconcile_rules(
                            new_exe, getattr(args, 'config', None), reconcile_cwd,
                        )
                    )
                    term.step('warn', 'reconcile pending',
                              detail=f'{reconcile_hint} to converge the new runtime',
                              stream=sys.stdout)
                _touch_lock(lock)

        # 6. GC old runtimes, keeping whatever `current` and `rollback` point
        #    at RIGHT NOW — never `new_venv`. On the happy path current ==
        #    new_venv, but keying GC off new_venv while `current` is elsewhere
        #    (a build the pointer was never flipped onto) would delete the live
        #    `current` and brick the pointer. One health() snapshot yields both.
        _stage('apply', 'Prune old runtimes', 'preserve current and rollback targets')
        rt_health = runtime.health()
        keep = {p for p in (rt_health.current_target, rt_health.rollback_target) if p is not None}
        locked = _gc_runtimes(runtime_root, keep=keep)
        if locked:
            term.step('warn', 'runtime gc',
                      detail=f'{len(locked)} dir(s) still in use — kept', stream=sys.stdout)

        version_after = _installed_version(new_venv) if new_venv is not None else None
        # Record currency while both mutation arbiters remain held. Otherwise
        # uninstall could acquire maintenance after runtime GC and remove the
        # home while this marker write recreated part of it.
        if host_rc == 0:
            _stage('apply', 'Record update currency', 'publish managed runtime receipt')
            current_after = runtime.current_target()
            _write_update_marker(
                source_hash, version_after,
                str(current_after) if current_after is not None else '',
                source=plan.install_spec,
            )
    finally:
        lock_handle.release()
        lifecycle_lease.release()

    # A post-install reconcile that returned DRIFT is DEFERRED, not converged:
    # another holder had reconcile.lock, so the new runtime's (possibly
    # expensive) schema/embedder drift is still pending — and the daemon will
    # NOT silently converge an expensive rebuild. Surface that as DRIFT (exit
    # 3 -- "detected but not fixed") instead of folding it into OK; the
    # install itself still succeeded, so it is not FAILED either.
    if host_rc != 0:
        final_rc = exit_codes.FAILED
    elif reconcile_rc == exit_codes.DRIFT:
        final_rc = exit_codes.DRIFT
    elif reconcile_rc in (None, 0):
        final_rc = exit_codes.OK
    else:
        final_rc = exit_codes.FAILED

    # 7. Restart the daemon on the new runtime (unless opted out).
    restarted = False
    if final_rc in (exit_codes.OK, exit_codes.DRIFT) and not getattr(args, 'no_restart', False) and new_venv is not None:
        _stage('apply', 'Restart daemon', 'serve the new runtime immediately')
        if _run([new_exe, 'restart'], check=False, quiet=True) == 0:
            restarted = True
        else:
            term.step(
                'fail',
                'daemon activation failed',
                detail='runtime installed but verified restart did not succeed',
                stream=sys.stdout,
            )
            final_rc = exit_codes.FAILED

    # 8. Receipt.
    total = term._fmt_secs(time.monotonic() - t_start)
    _stage(
        'verify',
        'Verify update receipt',
        f'target={version_after or "unknown"}; elapsed={total}',
    )
    _update_receipt(
        plan.current_version, version_after, total,
        reconcile_rc=reconcile_rc, host_rc=host_rc,
        restarted=restarted, ok=(final_rc == exit_codes.OK),
        reconcile_deferred=(final_rc == exit_codes.DRIFT),
        reconcile_hint=reconcile_hint,
        connected=flow is not None,
    )
    if flow is not None:
        complete_detail = (
            f'adopted existing daecore-{target_version}; runtime current'
            if outcome.operation == 'adopted-existing'
            else 'runtime updated and current'
        )
        flow.finish(
            'complete'
            if final_rc == exit_codes.OK
            else 'partial'
            if final_rc == exit_codes.DRIFT
            else 'failed',
            detail=(
                complete_detail
                if final_rc == exit_codes.OK
                else 'runtime updated; reconciliation remains pending'
                if final_rc == exit_codes.DRIFT
            else 'runtime receipt was not verified; inspect the preceding error'
            ),
        )
    return final_rc


__all__ = [
    'UpdatePlan', 'build_plan', 'cmd_update', 'resolve_source', 'source_tree_hash',
]
