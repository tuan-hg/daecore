"""`daecore update` — one-command version promotion, side-by-side.

Composes the whole activation sequence that otherwise takes manual steps:
install a new runtime, flip the pointer, stop the running daemon, re-render
installation-owned host templates, and converge any package-data fingerprints
the freshly installed code changed. Schema and embedder changes run the normal
cache-aware ``refresh --all`` path; classifier changes run ``memory reclassify
--all``. ``update`` never chooses ``refresh --all --cold`` because only the operator
may request a clean-room rebuild that discards reusable work.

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
the OLD runtime's, so every post-flip step (models, setup, drift planning, restart)
executes as a SUBPROCESS of the NEW runtime's executables; nothing after the
flip trusts in-process imports of daecore code.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from daecore import term
from daecore.cli import data

# Terminal presentation rides `daecore.term` exclusively: the captured
# install stages flow through one live phase group, with `term.step`/
# `summary`/`panel` for results. No cursor repositioning outside term's live
# regions. Routine child output is captured while the lifecycle row remains
# active; a child that genuinely needs the terminal temporarily suspends that
# row before it streams or prompts.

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
    """Resolve an explicit local tree, its recorded predecessor, or PyPI.

    The state record lets a local-only / pipx-installed-from-path daecore run a
    bare `daecore update` without re-passing --source. ``--source`` is
    intentionally local-only; published version pins and rollback belong to
    neither this flag nor this command.

    The registry is not the fallthrough. A runtime installed from an exact
    local artifact — a custody-verified wheel, an editable checkout — has no
    recorded source tree either, and resolving it to the published name would
    silently replace the exact artifact under test with whatever a registry
    serves. The published path therefore requires positive evidence that an
    index resolved this installation; without it the update refuses and names
    the source the operator must supply."""
    if not source:
        from daecore.daemon import update
        try:
            state = update.read_update_state()
        except update.UpdateStateError as exc:
            raise ValueError(
                f'{exc}; remove {update.update_state_path()} and rerun '
                '`daecore update` to use PyPI, or pass '
                '`--source <local-tree>` to record a local source'
            ) from exc
        recorded = state.source_path if state is not None and state.source_kind == 'local' else None
        if recorded and (Path(recorded) / 'pyproject.toml').is_file():
            # `cmd_update` renders the recalled tree as a visible info line
            # after its header — resolution itself stays silent.
            return str(Path(recorded).resolve())
        if recorded:
            raise ValueError(
                f'recorded local update source is unavailable: {recorded}; '
                'pass --source <local-tree>'
            )
        origin = update.direct_artifact_origin()
        if origin is not None:
            raise ValueError(
                f'this runtime was installed from {origin}, not from a package '
                'index, so an update cannot resolve a published replacement for '
                'it; pass --source <local-tree> to update from a source tree, '
                'or reinstall from the index first'
            )
        return 'daecore'
    src = Path(source).resolve()
    if not (src / 'pyproject.toml').exists():
        raise ValueError(
            f'--source must name a local source tree with pyproject.toml; '
            f'{source!r} does not'
        )
    return str(src)


@dataclass
class UpdatePlan:
    venv_root: Path
    install_spec: str
    current_version: str | None
    workspace: Path | None = None          # always None; repo-local config is inert
    workspace_label: str | None = None     # registered-workspace name (global registry; gates reconcile)


def build_plan(args) -> UpdatePlan:
    venv_root = _venv_root()
    install_spec = resolve_source(getattr(args, 'source', None))
    try:
        from importlib.metadata import version as _pkg_version
        current = _pkg_version('daecore')
    except Exception:  # noqa: BLE001 — version display is best-effort
        current = None
    # Workspace PRESENCE is `workspace_label`: the global registry knows
    # absorbed directories. Repository-local daecore.toml files are inert
    # under the configuration authority, so no cwd override exists anymore.
    return UpdatePlan(
        venv_root=venv_root,
        install_spec=install_spec,
        current_version=current,
        workspace=None,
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
                'treating cwd as not a workspace; data-migration detection will '
                'be skipped. Run `daecore doctor` from a registered workspace'
            ),
            stream=sys.stderr,
        )
        return None


_HASH_SKIP_DIRS = {'__pycache__'}
_HASH_SKIP_SUFFIXES = {'.pyc', '.pyo'}
_HASH_SKIP_NAMES = {'.DS_Store'}


def source_tree_hash(install_spec: str) -> str | None:
    """Stable content hash of a LOCAL source tree, or None for a published spec.

    Fingerprints EVERY file the wheel ships from ``src/`` — not just ``*.py``.
    The Hatch wheel sets ``packages = ["src/daecore"]``, so it carries package
    data (setup templates, ``canonical_source_paths.json``, admission model
    data, ...) alongside the modules. Hashing only ``*.py`` would let a
    template- or asset-only fix share a fingerprint with the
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
            env=_isolated_runtime_env(),
        )
    except OSError:
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None


def _isolated_runtime_env(overrides: dict | None = None) -> dict[str, str]:
    """Environment for commands that must execute installed Daecore code.

    A development invocation may need ``PYTHONPATH`` to start from source, but
    update's post-install probes and convergence steps must import from the
    executable they target. Preserve lifecycle authority and ordinary user
    environment while removing Python import overrides that could silently
    redirect that executable back into the source checkout.
    """
    env = {**os.environ, **(overrides or {})}
    env.pop('PYTHONPATH', None)
    env.pop('PYTHONHOME', None)
    return env


@contextmanager
def _isolated_setup_project():
    """Give managed update one empty project context for setup probes/applies."""
    import tempfile

    with tempfile.TemporaryDirectory(prefix='daecore-update-setup-') as project_root:
        yield project_root


def _templates_current(daecore_exe: str) -> bool:
    """True when installation-owned host templates need no refresh.

    Check the exact same empty project context that managed refresh applies.
    Inheriting the launch directory made the probe see project instruction
    files that update deliberately does not own, so every no-change update
    repeated a no-op host refresh and never reached its true no-op result.
    """
    with _isolated_setup_project() as project_root:
        proc = subprocess.run(
            [daecore_exe, 'setup', '--check'],
            cwd=project_root, capture_output=True, text=True,
            encoding='utf-8', errors='replace',
            env=_isolated_runtime_env(),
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
    fingerprint migrations are not code staleness — each converges through its
    own owner (`setup`, `refresh --all`, or `memory reclassify --all`) in
    ``cmd_update``; folding them in here
    made every run reinstall identical code without fixing what was actually
    stale."""
    if source_hash is None:
        return False
    from daecore.daemon.update import UpdateStateError, read_update_state
    try:
        state = read_update_state()
    except UpdateStateError:
        return False
    if state is None or state.source_kind != 'local' or state.source_hash != source_hash:
        return False
    return state.runtime_target == (str(current_rt) if current_rt is not None else '')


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
    return _installed_version(current_rt) == target_version


@dataclass(frozen=True)
class _ReconcileAction:
    name: str
    command: tuple[str, ...]


_SAFE_RECONCILE_COMMANDS = frozenset({
    ('refresh', '--all'),
    ('memory', 'reclassify', '--all'),
})


def _remaining_reconcile_rules(
    new_exe: str, cwd: str,
) -> list[_ReconcileAction] | None:
    """Actions the NEW runtime still plans (``[]`` = provably
    nothing), or ``None`` on any probe failure.

    The probe is plan-only (the hidden ``_drift-plan`` bridge) and runs
    through the NEW runtime so the hint reflects the fingerprints the installed
    code actually carries. Rule identity matters: the classifier rule can only
    converge through ``daecore memory reclassify --all`` (an explicit offline
    operation), so the hint always names the actual owning command."""
    cmd = [new_exe, '_drift-plan']
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              encoding='utf-8', errors='replace', cwd=cwd,
                              env=_isolated_runtime_env())
        payload = json.loads(proc.stdout or '{}')
        planned = payload.get('planned')
        if payload.get('ok') is not True or not isinstance(planned, list):
            return None
        actions: list[_ReconcileAction] = []
        for rule in planned:
            if not isinstance(rule, dict):
                return None
            name = rule.get('name')
            command = rule.get('command')
            if (
                not isinstance(name, str)
                or not name
                or not isinstance(command, list)
                or not command
                or not all(isinstance(part, str) and part for part in command)
            ):
                return None
            command_tuple = tuple(command)
            if command_tuple not in _SAFE_RECONCILE_COMMANDS:
                return None
            actions.append(_ReconcileAction(name, command_tuple))
        return actions
    except (OSError, ValueError):
        return None


def _config_migrate_apply_command(exe: str) -> list[str]:
    """The bridge apply invocation, granting prompts only on a real TTY.

    The migration's overlap and conflict decisions are hard interactive
    prompts a generic --yes cannot answer; ``--interactive`` is passed only
    when this update itself has an operator terminal to forward.
    """
    cmd = [exe, '_config-migrate', '--apply']
    try:
        if sys.stdin.isatty():
            cmd.append('--interactive')
    except Exception:  # noqa: BLE001 — an unknown stdin is non-interactive
        pass
    return cmd


def _config_migration_needed(exe: str) -> bool:
    """True when `_config-migrate --check` reports a pending migration.

    Fail-soft toward not-pending: a runtime too old to carry the bridge (or
    an unreadable probe) cannot block the currency check — the install path
    always runs the migration through the freshly installed runtime, so a
    real pending migration still converges on the next code update.
    """
    try:
        proc = subprocess.run(
            [exe, '_config-migrate', '--check'],
            capture_output=True, text=True, encoding='utf-8', errors='replace',
            env=_isolated_runtime_env(),
        )
        payload = json.loads(proc.stdout or '{}')
        return payload.get('ok') is True and bool(payload.get('needed'))
    except (OSError, ValueError):
        return False


def _pending_reconcile_hint(
    manual_rules: list[_ReconcileAction] | None,
) -> str:
    """The command sequence that actually converges the remaining drift."""
    if manual_rules is None:
        return 'run `daecore doctor` to inspect required data migrations'
    commands = [
        f'`{" ".join(command)}`'
        for command in _migration_commands('daecore', manual_rules)
    ]
    if not commands:
        return 'run `daecore doctor` to inspect required data migrations'
    return 'run ' + ', then '.join(commands)


def _migration_commands(
    new_exe: str,
    rules: list[_ReconcileAction],
) -> list[list[str]]:
    """Return each distinct owning command, with normal cache reuse enabled."""
    commands: list[list[str]] = []
    seen: set[tuple[str, ...]] = set()
    for action in rules:
        if action.command in seen:
            continue
        seen.add(action.command)
        commands.append([new_exe, *action.command])
    return commands


def _converge_data_migrations(
    new_exe: str,
    cwd: str,
    rules: list[_ReconcileAction] | None,
) -> tuple[bool, str | None]:
    """Run planned migrations and prove the new runtime now plans nothing.

    ``None`` means the read-only plan could not be obtained and fails closed.
    No command constructed here contains ``--cold``; a normal rebuild either
    converges or update stops with the failing command still visible.
    """
    if rules is None:
        return False, 'the new runtime could not inspect required data migrations'
    if not rules:
        return True, None
    for command in _migration_commands(new_exe, rules):
        rc = _run(
            command,
            check=False,
            quiet=True,
            isolated_python=True,
            cwd=cwd,
        )
        if rc != 0:
            rendered = ' '.join(command[1:])
            return False, f'`daecore {rendered}` failed with exit {rc}'
    remaining = _remaining_reconcile_rules(new_exe, cwd)
    if remaining is None:
        return False, 'the new runtime could not verify data migration convergence'
    if remaining:
        return False, (
            'data migration remains after the normal rebuild; '
            f'{_pending_reconcile_hint(remaining)}'
        )
    return True, None


def _refresh_stable_launcher(target_runtime: Path) -> str | None:
    """Refresh the small pipx handoff module, not a second full runtime."""
    from daecore.daemon import update

    try:
        status = update.inspect_seed_launcher()
    except RuntimeError as exc:
        return str(exc)
    if status.launcher_executable is None:
        # Direct venv/source invocations have no pipx handoff to maintain.
        return None
    if status.current:
        return None
    try:
        update.refresh_seed_launcher(target_runtime)
    except RuntimeError as exc:
        return str(exc)
    return None


def _stop_daemon() -> bool:
    """Terminate the running daemon via its pidfile so the next MCP call
    relaunches from the updated install. Returns True when one was stopped.

    The daemon writes daemon.pid as a JSON document with a pid field. An
    invalid or stale file is treated as no running daemon; retired pidfile
    formats are not a second runtime contract."""
    try:
        from daecore.cli.daemon_commands import _default_pidfile_path
        from daecore.scripts.mcp_launcher import _terminate_pid
        pidfile = _default_pidfile_path()
        if not pidfile.exists():
            return False
        raw = pidfile.read_text(encoding='utf-8').strip()
        pid = int(json.loads(raw)['pid'])
        return bool(_terminate_pid(pid))
    except Exception:  # noqa: BLE001 — a missing/stale pidfile must not block the update
        return False


def _run(
    cmd: list[str],
    *,
    check: bool = True,
    quiet: bool = False,
    env: dict | None = None,
    isolated_python: bool = False,
    cwd: Path | str | None = None,
) -> int:
    """Run a subprocess as one update step.

    ``quiet=True`` captures output and surfaces it only on failure — keeps the
    fast install steps to a single clean status line. ``quiet=False`` streams,
    used for the genuinely long rebuild so the operator sees progress.
    ``env`` is merged on top of the current environment when provided, not used
    as a full replacement (a bare env= dict would drop PATH and break discovery).
    ``isolated_python`` removes import-path overrides for commands that must run
    the installed runtime rather than this process's source checkout.
    """
    merged_env = (
        _isolated_runtime_env(env)
        if isolated_python
        else ({**os.environ, **env} if env else None)
    )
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
                with term.suspend_live_output(stream=sys.stdout):
                    data.emit(rendered, stream=sys.stderr, end='', flush=True)
    else:
        # A subprocess inherits the physical console but cannot participate in
        # this process's Rich live-region registry. Release the update row
        # before an interactive child writes or prompts, then reclaim it when
        # the child exits. Automatic long-running children use quiet=True and
        # leave the outer update row as the sole loader.
        with term.suspend_live_output(stream=sys.stdout):
            proc = subprocess.run(cmd, env=merged_env, cwd=cwd)
    if check and proc.returncode != 0:
        raise RuntimeError(f'command failed (exit {proc.returncode}): {" ".join(cmd)}')
    return proc.returncode


def _refresh_host_configs(exe: str) -> int:
    """Converge Daecore-owned host blocks through ``exe``.

    ``--force`` is safe here because setup rewrites only sentinel-owned blocks
    and preserves surrounding user content; files without a Daecore marker are
    not overwritten. Both no-install healing and post-install refresh use this
    exact command so their ownership semantics cannot drift. Managed update is
    installation-wide, not project-scoped, so resolve the ownership-backed
    host plan from an empty temporary directory instead of inheriting the
    operator's cwd.
    """
    with _isolated_setup_project() as project_root:
        return _run(
            [exe, 'setup', '--refresh-templates', '--yes', '--force'],
            check=False,
            quiet=True,
            isolated_python=True,
            cwd=project_root,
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
        from daecore.daemon.update import _venv_pip_executable
        venv_python = str(_exe(venv_dir, 'python'))
        uv = _uv_exe()
        if uv:
            _run([uv, 'pip', 'install', '--python', venv_python, artifact], quiet=True)
        else:
            _run([str(_venv_pip_executable(venv_dir)), 'install', artifact], quiet=True)
    return _install


class _ConfigUnavailableError(RuntimeError):
    """Configuration could not load — a hard stop, not compat uncertainty.

    Distinct from an unreadable index on purpose: the staged-pending path's
    completion command (`daecore refresh --all`) needs this same
    configuration, so failing closed into pending would hand the operator a
    repair that fails on the identical fault. The update refuses up front
    and names the configuration problem instead.
    """


@dataclass(frozen=True)
class _ServedEmbeddingIdentity:
    contract: str
    corpus_provider: str
    corpus_realization: str
    query_realization: str
    generation: int | None


_UNREADABLE_EMBEDDING_IDENTITY = _ServedEmbeddingIdentity(
    contract='unreadable',
    corpus_provider='unreadable',
    corpus_realization='unreadable',
    query_realization='unreadable',
    generation=None,
)


def _embedding_transition_required(
    served: _ServedEmbeddingIdentity | None,
    target_profile,
) -> bool:
    """Whether activating ``target_profile`` first owes new corpus vectors."""
    if served is None:
        return False
    from daecore.inference.profile import ModelRole

    target_corpus = target_profile.placement(ModelRole.CORPUS_EMBEDDING)
    target_query = target_profile.placement(ModelRole.QUERY_EMBEDDING)
    return (
        served.contract != target_profile.embedding_compatibility.contract_id
        or served.corpus_provider != target_corpus.provider
        or served.corpus_realization != target_corpus.realization
        or served.query_realization != target_query.realization
    )


def _runtime_targets_match(recorded: object, current: Path | None) -> bool:
    if recorded is None or current is None:
        return recorded is None and current is None
    try:
        return Path(str(recorded)).resolve() == Path(current).resolve()
    except OSError:
        return False


def _profile_record_needs_rewrite(
    record,
    *,
    target_profile,
    requested_mode: str,
    requested_source: str,
    current_runtime: Path | None,
    runtime_version: str,
    runtime_distribution: str,
) -> bool:
    """Whether verified runtime reality differs from the persisted authority."""
    if record is None:
        return True
    runtime = record.active_runtime
    return bool(
        record.active_profile != target_profile.profile_id
        or record.requested_mode != requested_mode
        or record.requested_source != requested_source
        or runtime.get('onnx_runtime_version') != runtime_version
        or runtime.get('distribution') != runtime_distribution
        or not _runtime_targets_match(runtime.get('runtime_target'), current_runtime)
        or record.verification.get('result') != 'pass'
        or record.acceleration_unfinished is not None
        or record.suspect is not None
    )


def _skip_models_refusal_reason(
    *,
    skip_models: bool,
    accelerator_pending: bool,
    profile_state_pending: bool,
    embedding_execution_change: bool,
) -> str | None:
    if skip_models and (
        accelerator_pending or profile_state_pending or embedding_execution_change
    ):
        return (
            '--skip-models cannot be used while the execution profile or its '
            'persisted state is changing; candidate model probes are an '
            'activation prerequisite'
        )
    return None


def _index_embedding_identity() -> _ServedEmbeddingIdentity | None:
    """The complete execution identity of the served index.

    ``None`` means no index exists. A present generation must carry every
    execution field; missing or unreadable metadata returns one explicit
    unreadable identity so the caller refuses before staging and names the
    index repair. There is no pre-stamp compatibility path in this unreleased
    schema.
    """
    from daecore.config import load_config

    try:
        config = load_config()
    except Exception as exc:  # noqa: BLE001 - the caller names the fault
        raise _ConfigUnavailableError(
            f'{type(exc).__name__}: {exc}'
        ) from exc
    try:
        from daecore import storage
        from daecore.storage.index_generations import index_exists

        if not index_exists(config.index_path):
            return None
        from daecore.storage.index_generations import read_pointer

        pointer = read_pointer(config.index_path)
        conn = storage.open_db(config.index_path)
        try:
            values = {
                key: storage.get_meta(conn, key)
                for key in (
                    'embed_compat_contract',
                    'corpus_embed_provider',
                    'corpus_embed_realization',
                    'query_embed_realization',
                )
            }
        finally:
            conn.close()
        if any(value is None for value in values.values()):
            return _UNREADABLE_EMBEDDING_IDENTITY
        return _ServedEmbeddingIdentity(
            contract=str(values['embed_compat_contract']),
            corpus_provider=str(values['corpus_embed_provider']),
            corpus_realization=str(values['corpus_embed_realization']),
            query_realization=str(values['query_embed_realization']),
            generation=pointer.generation if pointer is not None else None,
        )
    except Exception:  # noqa: BLE001 - uncertainty must not skip the gate
        return _UNREADABLE_EMBEDDING_IDENTITY


def _verify_activated_daemon(new_exe: str, expected_profile: str) -> bool:
    """Immediately after activation, prove the daemon serves the activated
    profile with a reachable health surface.

    Bounded to a few status polls — the restart command already verified
    liveness; this confirms the REALIZED state: the reported execution
    profile matches what was activated and the health snapshot (which carries
    generation and per-role state) is being served. The window is generous
    relative to a normal boot (five polls over ~12s of sleep, each probe
    itself bounded at 30s) because a false negative here triggers a full
    automatic rollback of a runtime that installed successfully.
    """
    import subprocess

    from daecore.subprocesses import no_window_kwargs

    for attempt in range(5):
        if attempt:
            time.sleep(3.0)
        try:
            probe = subprocess.run(
                [new_exe, 'status', '--json'],
                capture_output=True,
                text=True,
                timeout=30.0,
                check=False,
                **no_window_kwargs(),
            )
            payload = json.loads(probe.stdout) if probe.returncode == 0 else None
        except (OSError, subprocess.SubprocessError, ValueError):
            payload = None
        if not isinstance(payload, dict) or not payload.get('alive'):
            continue
        if payload.get('health_error'):
            continue
        reported = payload.get('execution_profile')
        if (
            isinstance(reported, dict)
            and reported.get('active_profile') == expected_profile
        ):
            return True
    return False


def _undo_activation(*, previous_record, execution_profile) -> str:
    """Restore the previous runtime/profile pair after a failed activation.

    Returns a one-line outcome for the update report. Messages starting with
    'previous' mean the old pair is back; anything else names the manual
    repair still required.
    """
    from daecore.daemon import runtime as _runtime

    try:
        restored = _runtime.rollback()
    except Exception as exc:  # noqa: BLE001 - the report carries the repair
        return (
            f'rollback failed: {exc}; the new runtime remains active — run '
            '`daecore runtime rollback`'
        )
    if restored is None:
        # First-ever managed provisioning: there is no previous runtime to
        # return to, so a rollback command would also find nothing. The new
        # runtime stays active; diagnosis is the honest next step.
        return (
            'no previous runtime exists to roll back to; the new runtime '
            'remains active — run `daecore doctor` and `daecore restart`'
        )
    try:
        if previous_record is not None:
            execution_profile.restore_record(previous_record)
        else:
            execution_profile.remove_state()
    except Exception as exc:  # noqa: BLE001
        return (
            f'previous runtime restored, but the profile record was not '
            f'({exc}); run `daecore update --accelerator auto`'
        )
    restored_exe = str(_exe(restored, 'daecore'))
    if _run([restored_exe, 'restart'], check=False, quiet=True,
            isolated_python=True) == 0:
        return f'previous runtime restored and serving ({restored.name})'
    return (
        f'previous runtime restored ({restored.name}) but its daemon restart '
        'failed; run `daecore restart`'
    )


def _update_lock_path() -> Path:
    """The launcher refuses to spawn daemons/relays while this lock is held
    by a live updater pid — hosts reconnecting mid-update would re-lock the
    executables being replaced (see scripts/mcp_launcher._update_in_progress,
    which reads the lock's JSON ``state``/``pid`` and the pid's liveness,
    never mtime). ``_touch_lock`` still refreshes mtime across long steps as
    a diagnostic hint; no reader ages the lock out by elapsed time."""
    from daecore.paths import home
    return home() / 'update.lock'


def _touch_lock(lock: Path) -> None:
    """Refresh update.lock's diagnostic timestamp across long install steps.

    Ownership is determined only from the recorded pid's liveness. A touch
    failure therefore never changes update correctness.
    """
    try:
        lock.touch()
    except OSError:
        pass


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


def _human_version(version: str | None) -> str | None:
    """Return the package version without a content-addressed source suffix."""
    if version is None:
        return None
    return version.partition('+src')[0]


def _update_receipt(
    version_before: str | None,
    version_after: str | None,
    elapsed: str,
    *,
    host_rc: int,
    restarted: bool,
    ok: bool,
    release_notes_url: str | None = None,
    connected: bool = False,
) -> None:
    """Render one closing summary for the version transition and daemon state.

    A data migration failure is an update failure even when the runtime pointer
    already moved. It must not receive the same panel or wording as a fully
    converged update."""
    if not ok:
        if host_rc:
            term.fix_hint('daecore setup', stream=sys.stdout)
        if not connected:
            term.summary(
                'update failed',
                elapsed=elapsed,
                ok=False,
                stream=sys.stdout,
            )
        return

    version_before = _human_version(version_before)
    version_after = _human_version(version_after)
    if version_before and version_after and version_before != version_after:
        ver = f'{version_before} {term.arrow(sys.stdout)} {version_after}'
    else:
        ver = version_after or version_before or 'unknown'
    rows = [('version', ver)]
    if release_notes_url is not None:
        rows.append(('release notes', release_notes_url))
    rows.append(('daemon',
                 'restarted on new runtime' if restarted else 'relaunches on next tool call'))
    term.panel('changed', rows, stream=sys.stdout)
    if not connected:
        term.summary(
            'runtime updated and current',
            elapsed=elapsed, stream=sys.stdout,
        )


def _note_embed_graph_posture(plan, candidate_python: str) -> None:
    """Say at accelerator-switch time how the registered embedder will serve.

    A provider can pass its execution check while the registered embedder
    graph has no realization on it — the registry then demotes bulk
    embedding at build time. The switch is the moment the operator chooses,
    so the demotion belongs here, not only in a later build's warning. The
    declaration is authoritative; the strict-placement probe runs only to
    check the declaration for staleness (native placement on a declared-
    unsupported provider means the runtime gained kernels and the spec
    deserves a fresh look). Advisory only: never fails the switch.
    """
    try:
        from daecore import storage
        from daecore.inference.accelerator import probe_graph_native_placement
        from daecore.inference.model.registry import (
            get_embed_spec,
            staged_embed_onnx_path,
        )

        spec = get_embed_spec(storage.EMBED_MODEL)
        if spec is None or plan.provider not in spec.unsupported_providers:
            return
        hint = (
            " — `daecore update --accelerator dml` serves it on GPU"
            if sys.platform == "win32" and plan.provider_mode != "dml"
            else ""
        )
        term.step(
            "warn",
            f"{plan.label} does not serve the registered embedder",
            detail=(
                f"{spec.model_id} has no {plan.label} realization; bulk "
                f"embedding will run on CPU under {plan.label}{hint}"
            ),
            stream=sys.stderr,
        )
        staged = staged_embed_onnx_path(storage.EMBED_MODEL)
        if staged is None:
            return
        native, _detail = probe_graph_native_placement(
            staged, plan.provider, python_executable=candidate_python,
        )
        if native is True:
            term.step(
                "info",
                "declared exclusion may be stale",
                detail=(
                    f"{spec.model_id} now places natively on {plan.label}; "
                    "the registered spec's provider exclusion deserves a "
                    "fresh measurement"
                ),
                stream=sys.stderr,
            )
    except Exception:  # noqa: BLE001 - advisory must never break the switch
        pass


def _assurance_intent_reconciliation_pending() -> bool:
    """Return whether update-owned acceleration intent needs reconciliation."""
    from daecore.assurance.intent import (
        ActivationIntent,
        intent_registry_path,
        read_intent_registry,
    )

    registry = read_intent_registry(intent_registry_path())
    record = registry.records.get("models.acceleration")
    return (
        record is None
        or (
            record.source != "operator"
            and record.intent is not ActivationIntent.ENABLED
        )
    )


def _reconcile_assurance_intents() -> str | None:
    from daecore import _version
    from daecore.assurance.intent import reconcile_builtin_intents

    try:
        reconcile_builtin_intents(
            source="update",
            source_version=_version.__version__,
            managed_capability_ids=frozenset({"models.acceleration"}),
            enabled_capability_ids=frozenset({"models.acceleration"}),
        )
    except (OSError, ValueError, RuntimeError) as exc:
        return f"{type(exc).__name__}: {exc}"
    return None


def cmd_update(args) -> int:
    """Run a managed update, using a lifecycle rail for mutating convergence."""
    from daecore.cli import exit_codes

    rail = None

    def _activate_flow():
        nonlocal rail
        if rail is None:
            rail = term.lifecycle('Update installation', stream=sys.stdout)
            rail.__enter__()
        return rail

    try:
        rc = _cmd_update(args, activate_flow=_activate_flow)
        if rail is not None and not rail.finished:
            rail.finish(
                'complete' if rc == exit_codes.OK else 'failed',
                detail='update did not reach a verified receipt',
            )
        return rc
    finally:
        if rail is not None:
            rail.__exit__(*sys.exc_info())


def _cmd_update(args, *, activate_flow=None) -> int:
    """Explicitly update Daecore side-by-side, then converge host templates.

    Side-by-side, never in place: the update runs FROM the current
    runtime and provisions a fresh ``~/.daecore/runtime/daecore-<version>/``
    without touching a single file in the running one, so there is no busy-exe
    lock to dodge and no detached handoff on any platform. The first update on a
    legacy pipx-only install provisions the runtime root (the one-time
    migration); every later update installs beside the active runtime and flips.

    Package data migration is part of update completion. The freshly installed
    runtime runs the owning normal rebuild commands and must re-plan cleanly.
    Clean-room ``refresh --all --cold`` remains operator-triggered only.

    Exit codes: OK only after code, launcher, host configuration, and package
    data agree; FAILED when any installation or convergence step fails; USAGE
    for a bad ``--source``.
    """
    from daecore.cli import exit_codes

    flow = None

    try:
        plan = build_plan(args)
    except ValueError as e:
        term.step(
            'fail',
            'update source could not be resolved',
            detail=str(e),
            stream=sys.stderr,
        )
        term.fix_hint('daecore update --help', stream=sys.stderr)
        term.summary('update request refused', ok=False, stream=sys.stderr)
        return exit_codes.USAGE

    from daecore.daemon import runtime, update

    current_rt = runtime.current_target()
    migrating = current_rt is None and _is_pipx_venv(plan.venv_root)
    # The pre-update executable: the active runtime's, or (first migration) this
    # pipx venv's. Used only for the currency probe and the GPU-flavor carry-over.
    pre_venv = current_rt if current_rt is not None else plan.venv_root
    daecore_exe_pre = str(_exe(pre_venv, 'daecore'))

    reconcile_cwd = str(plan.workspace or Path.cwd())

    def _stage(kind: str, label: str, detail: str | None = None) -> None:
        if flow is not None:
            flow.stage(kind, label, detail=detail)
        else:
            term.step('info', label, detail=detail, stream=sys.stdout)

    # --- Live currency and runtime checks (before any install). ---
    # A bare explicit update always polls PyPI when it owns a published runtime;
    # DAECORE_UPDATE_CHECK controls passive notices only. Local trees use their
    # exact packaged bytes for install currency and committed Git revision only
    # for passive awareness.
    source_hash = source_tree_hash(plan.install_spec)
    accelerator = getattr(args, 'accelerator', None)
    pre_python = str(_exe(pre_venv, 'python'))
    from daecore.inference import profile as execution_profile
    from daecore.inference.accelerator import (
        detect_runtime_mode,
        inspect_runtime_identity,
        runtime_install_plan,
        verify_runtime_provider,
    )
    from daecore.inference.profile import transition as profile_transition

    # Converge any transition a previous update crashed inside before
    # reasoning about currency; the journal decides by pointer position.
    try:
        recovered_transition = profile_transition.recover_incomplete_transition()
    except Exception as exc:  # noqa: BLE001 - journal damage fails closed
        term.step(
            'fail',
            'profile transition recovery failed',
            detail=(
                f'{exc}; no new transition was started. Preserve the journal '
                'and run `daecore doctor` before retrying the update'
            ),
            stream=sys.stderr,
        )
        return exit_codes.FAILED
    if recovered_transition:
        term.step(
            'info',
            'profile transition recovery',
            detail=recovered_transition,
            stream=sys.stdout,
        )

    profile_view = execution_profile.load_state()
    profile_record = profile_view.record
    profile_activation_unproven = (
        profile_record is None
        or profile_record.verification.get('result') != 'pass'
        or profile_record.acceleration_unfinished is not None
        or profile_record.suspect is not None
    )
    try:
        if accelerator:
            # An explicit override may select only a release-registered
            # profile this machine supports; `auto` re-resolves from hardware.
            resolution = execution_profile.resolve_requested(accelerator)
            target_profile = resolution.profile
            selection_reason = resolution.reason
            requested_mode, requested_source = accelerator, 'explicit'
        elif profile_record is not None:
            # Ordinary update preserves the working execution profile: the
            # persisted record is the authority, never a fresh hardware probe.
            requested_mode = profile_record.requested_mode
            requested_source = profile_record.requested_source
            selection_reason = profile_record.selection_reason
            target_profile = execution_profile.get_profile(
                profile_record.active_profile,
            )
            if target_profile is None:
                resolution = execution_profile.resolve_requested(requested_mode)
                target_profile = resolution.profile
                selection_reason = f're-resolved: {resolution.reason}'
        else:
            # No record yet (first update on this release) or an unreadable
            # one: adopt the mode the active runtime actually realizes, once,
            # as an explicit migration — afterwards the record is authoritative.
            adopted_mode = detect_runtime_mode(pre_python)
            target_profile = execution_profile.profile_for_mode(adopted_mode)
            requested_mode, requested_source = 'auto', 'auto'
            selection_reason = f'adopted from the active runtime ({adopted_mode})'
    except execution_profile.ProfileNotSupported as exc:
        term.step(
            'fail',
            'accelerator override is not supported on this machine',
            detail=f'{exc}; the active runtime is unchanged',
            stream=sys.stderr,
        )
        for supported_mode in exc.supported_modes:
            term.fix_hint(
                f'daecore update --accelerator {supported_mode}',
                stream=sys.stderr,
            )
        term.summary('update request refused', ok=False, stream=sys.stderr)
        return exit_codes.USAGE
    except RuntimeError as exc:
        term.step(
            'fail',
            'current accelerator could not be verified',
            detail=f'{exc}; the active runtime is unchanged',
            stream=sys.stderr,
        )
        term.fix_hint('daecore update --accelerator auto', stream=sys.stderr)
        term.fix_hint('daecore update --accelerator cpu', stream=sys.stderr)
        return exit_codes.FAILED
    target_accelerator_mode = target_profile.mode
    target_runtime_plan = runtime_install_plan(target_accelerator_mode)
    accelerator_satisfied, _accelerator_detail = verify_runtime_provider(
        target_runtime_plan,
        python_executable=pre_python,
    )
    accelerator_pending = not accelerator_satisfied
    # The record must exist and name the target profile; anything else is
    # repairable state drift the update converges (a plain rewrite when the
    # runtime already realizes the profile).
    profile_state_pending = _profile_record_needs_rewrite(
        profile_record,
        target_profile=target_profile,
        requested_mode=requested_mode,
        requested_source=requested_source,
        current_runtime=current_rt,
        runtime_version=target_runtime_plan.runtime_version,
        runtime_distribution=execution_profile.distribution_for_mode(
            target_profile.mode,
        ),
    )
    # A corpus execution change may never activate against the served index:
    # the candidate is staged and recorded pending. `daecore refresh`
    # re-embeds the existing chunks through it and moves runtime/index/profile
    # together under one journal. Installations with no index activate
    # directly. Contract, provider, realization, and query identity are all
    # compared; a broad compatibility label cannot bypass the rebuild.
    try:
        served_embedding = _index_embedding_identity()
    except _ConfigUnavailableError as exc:
        term.step(
            'fail',
            'configuration could not be loaded',
            detail=(
                f'{exc}; the update cannot prove embedding compatibility for '
                'the served index, and the staged-pending completion would '
                'fail on the same configuration. Fix the configuration '
                '(`daecore doctor`), then re-run `daecore update`'
            ),
            stream=sys.stderr,
        )
        return exit_codes.FAILED
    if served_embedding == _UNREADABLE_EMBEDDING_IDENTITY:
        term.step(
            'fail',
            'served index execution identity is incomplete',
            detail=(
                'repair the index with `daecore refresh --all`, then rerun '
                'the accelerator update; no runtime candidate was staged'
            ),
            stream=sys.stderr,
        )
        return exit_codes.FAILED
    if served_embedding is not None and served_embedding.generation is None:
        term.step(
            'fail',
            'served index is not generation-managed',
            detail=(
                'run `daecore refresh --all` to publish a governed generation '
                'before changing execution profile'
            ),
            stream=sys.stderr,
        )
        return exit_codes.FAILED
    embedding_execution_change = _embedding_transition_required(
        served_embedding, target_profile,
    )
    skip_models_refusal = _skip_models_refusal_reason(
        skip_models=bool(getattr(args, 'skip_models', False)),
        accelerator_pending=accelerator_pending,
        profile_state_pending=profile_state_pending,
        embedding_execution_change=embedding_execution_change,
    )
    if skip_models_refusal is not None:
        term.step(
            'fail', 'model preparation cannot be skipped',
            detail=skip_models_refusal, stream=sys.stderr,
        )
        term.fix_hint('daecore update', stream=sys.stderr)
        return exit_codes.USAGE

    published_poll = None
    published_target_version: str | None = None
    code_current = _code_current(source_hash, current_rt)
    if source_hash is None:
        published_poll = update.poll_pypi_latest()
        if published_poll.error or published_poll.latest_version is None:
            term.step(
                'fail',
                'could not resolve the latest stable PyPI release',
                detail=(
                    f'{published_poll.error or "no stable version returned"}; '
                    'the active runtime is unchanged'
                ),
                stream=sys.stderr,
            )
            return exit_codes.FAILED
        active_version = _installed_version(pre_venv) or plan.current_version
        published_target_version = published_poll.latest_version
        if (
            active_version is not None
            and not update.version_is_newer(published_target_version, active_version)
        ):
            published_target_version = active_version
        code_current = _published_code_current(published_target_version, current_rt)

    seed_drift = None
    try:
        seed_drift = update.detect_seed_drift()
    except Exception:  # noqa: BLE001 — a seed probe must never wedge update
        seed_drift = None
    if seed_drift is not None:
        code_current = False

    runtime_repair_detail: str | None = None
    if code_current:
        try:
            update.validate_runtime_candidate(pre_venv)
        except RuntimeError as exc:
            runtime_repair_detail = str(exc)
    runtime_repair_pending = runtime_repair_detail is not None
    if code_current and runtime_repair_detail is None and profile_activation_unproven:
        runtime_repair_detail = (
            'execution profile has no completed provider-and-model proof'
        )
        runtime_repair_pending = True

    try:
        launcher_status = update.inspect_seed_launcher()
        launcher_pending = (
            current_rt is not None
            and launcher_status.launcher_executable is not None
            and not launcher_status.current
        )
    except RuntimeError:
        launcher_pending = current_rt is not None

    templates_stale = False
    reconcile_pending = False
    config_pending = False
    try:
        intent_pending = _assurance_intent_reconciliation_pending()
    except (OSError, ValueError, RuntimeError):
        intent_pending = True
    reconcile_rules: list[_ReconcileAction] | None = []
    if code_current:
        templates_stale = not _templates_current(daecore_exe_pre)
        config_pending = _config_migration_needed(daecore_exe_pre)
        reconcile_rules = _remaining_reconcile_rules(
            daecore_exe_pre,
            reconcile_cwd,
        )
        reconcile_pending = reconcile_rules is None or bool(reconcile_rules)

    if (
        code_current
        and not templates_stale
        and not reconcile_pending
        and not config_pending
        and not accelerator_pending
        and not runtime_repair_pending
        and not launcher_pending
        and not intent_pending
        and not profile_state_pending
    ):
        term.summary('Daecore is already up to date', stream=sys.stdout)
        return exit_codes.OK

    if activate_flow is not None:
        flow = activate_flow()
        mode = 'source tree' if os.path.isdir(plan.install_spec) else 'published package'
        if not code_current:
            convergence_detail = 'code update required'
        elif runtime_repair_pending:
            convergence_detail = f'runtime repair required · {runtime_repair_detail}'
        elif accelerator_pending:
            convergence_detail = 'accelerator runtime update required'
        else:
            convergence_detail = 'host or data convergence required'
        flow.stage(
            'resolved',
            'Resolving update plan',
            detail=f'{mode} · {plan.install_spec}',
        )
        flow.stage(
            'preflight',
            'Assessing update currency',
            detail=convergence_detail,
        )
        if not getattr(args, 'source', None) and os.path.isdir(plan.install_spec):
            term.step(
                'info',
                'using recorded source',
                detail=plan.install_spec,
                stream=sys.stdout,
            )

    if code_current and not accelerator_pending and not runtime_repair_pending:
        # Nothing to install. Converge every remaining owned surface through
        # the active runtime; a run with nothing pending stays a one-line no-op.
        setup_rc = 0
        config_rc = 0
        restart_rc = 0
        daemon_was_stopped = False
        launcher_error: str | None = None
        if profile_state_pending:
            # The runtime already realizes the target profile (the provider
            # check above passed); only the record needs converging.
            _stage(
                'apply',
                'Recording execution profile',
                f'{target_profile.label} ({target_profile.profile_id})',
            )
            try:
                execution_profile.write_activation(
                    requested_mode=requested_mode,
                    requested_source=requested_source,
                    profile=target_profile,
                    runtime_target=(
                        str(current_rt) if current_rt is not None else None
                    ),
                    onnx_runtime_version=target_runtime_plan.runtime_version,
                    selection_reason=selection_reason,
                    verification_detail=(
                        'active runtime passed the provider execution check'
                    ),
                )
            except execution_profile.ProfileError as exc:
                term.step(
                    'fail',
                    'execution-profile record was not written',
                    detail=str(exc),
                    stream=sys.stderr,
                )
                return exit_codes.FAILED
        if config_pending:
            # Configuration must converge before any data migration: the
            # owning rebuild commands resolve workspaces through the
            # authority file. The bridge requires a stopped daemon, and a
            # daemon stop is runtime mutation — it runs only under the same
            # maintenance lease the install path holds, so uninstall/purge
            # can never interleave with the stop+migrate window.
            from daecore.daemon.lifecycle_gate import (
                LifecycleGateError,
                LifecycleMode,
                acquire_lifecycle_lease,
            )

            if flow is not None:
                flow.stage(
                    'apply',
                    'Migrating configuration authority',
                    detail='pending schema-v2 migration on the current runtime',
                )
            config_lease = None
            try:
                config_attempt = acquire_lifecycle_lease(
                    LifecycleMode.MAINTENANCE,
                    operation='update',
                )
                config_lease = config_attempt.lease
            except (LifecycleGateError, OSError):
                config_lease = None
            if config_lease is None:
                config_rc = 1
                term.step(
                    'fail',
                    'configuration migration blocked',
                    detail=(
                        'the lifecycle maintenance lease is unavailable; '
                        'retry after the conflicting operation finishes'
                    ),
                    stream=sys.stderr,
                )
            else:
                try:
                    daemon_was_stopped = _stop_daemon()
                    config_rc = _run(
                        _config_migrate_apply_command(daecore_exe_pre),
                        check=False,
                        quiet=False,
                        isolated_python=True,
                    )
                finally:
                    config_lease.release()
                if config_rc != 0:
                    term.step(
                        'fail',
                        'configuration migration did not converge',
                        detail=(
                            f'`daecore _config-migrate --apply` exited '
                            f'{config_rc}; resolve the reported configuration '
                            'state and re-run `daecore update`'
                        ),
                        stream=sys.stderr,
                    )
        if templates_stale:
            if flow is not None:
                flow.stage(
                    'apply',
                    'Refreshing host configurations',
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
        if launcher_pending and current_rt is not None:
            launcher_error = _refresh_stable_launcher(current_rt)
            if launcher_error is not None:
                term.step(
                    'fail', 'stable launcher refresh', detail=launcher_error,
                    stream=sys.stderr,
                )
        migration_error: str | None = None
        if reconcile_pending and config_rc == 0:
            _ok, migration_error = _converge_data_migrations(
                daecore_exe_pre,
                reconcile_cwd,
                reconcile_rules,
            )
            if migration_error is not None:
                term.step(
                    'fail', 'data migration', detail=migration_error,
                    stream=sys.stderr,
                )
        if daemon_was_stopped and not bool(getattr(args, 'no_restart', False)):
            restart_rc = _run(
                [daecore_exe_pre, 'restart'],
                check=False,
                quiet=False,
                isolated_python=True,
            )
            if restart_rc != 0:
                term.step(
                    'fail',
                    'daemon restart',
                    detail=(
                        f'restart exited {restart_rc}; run `daecore restart` '
                        'after resolving the reported update failure'
                    ),
                    stream=sys.stderr,
                )
        intent_error = _reconcile_assurance_intents() if intent_pending else None
        if intent_error is not None:
            term.step(
                'fail',
                'assurance intent registry',
                detail=intent_error,
                stream=sys.stderr,
            )
        if (
            setup_rc != 0
            or config_rc != 0
            or restart_rc != 0
            or launcher_error is not None
            or migration_error is not None
            or intent_error is not None
        ):
            if flow is None:
                term.summary('update failed', ok=False, stream=sys.stdout)
            return exit_codes.FAILED
        if flow is not None:
            flow.stage('verify', 'Verifying convergence', detail='code current; drift cleared')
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
            'Resolving update artifact',
            detail='building one local wheel, or selecting the newest stable release',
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
        target_version = f'{base_version}+src{source_hash}' if source_hash else base_version
        pip_install = _runtime_pip_install(artifact)
    else:
        if published_target_version is None:
            term.step(
                'fail',
                'could not resolve a published update target',
                detail='the active runtime is unchanged',
                stream=sys.stderr,
            )
            return exit_codes.FAILED
        target_version = published_target_version
        pip_install = None  # the default seam installs daecore==<version>

    # What pip is asked to resolve, fixed BEFORE any flavor suffix is added.
    # The suffix names a directory, never a published distribution.
    requirement_version = target_version
    runtime_root = update.default_runtime_root()
    repair_needed = accelerator_pending or runtime_repair_pending
    if repair_needed:
        # A provider switch or same-version runtime repair must land beside the
        # active directory. The suffix names a directory only; pip still receives
        # the real published/source version above.
        separator = '.' if '+' in target_version else '+'
        target_version = f'{target_version}{separator}{target_accelerator_mode}'
        target_dir = runtime_root / f'daecore-{target_version}'
        if target_dir.exists() or (
            current_rt is not None
            and target_dir.resolve() == current_rt.resolve()
        ):
            # Never reuse an occupied flavor target after the active runtime
            # failed its contract: a complete stale candidate would only fail
            # pre-activation again, while an active or dangling pointer target
            # cannot be rebuilt safely in place.
            target_version = f'{target_version}.repair{time.time_ns():x}'
    display_target_version = _human_version(target_version) or target_version

    lock = _update_lock_path()
    _stage('preflight', 'Acquiring update lock', str(lock))
    lock_handle = update.acquire_update_lock(lock)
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
        'Acquiring maintenance lease',
        'excludes uninstall and purge during runtime mutation',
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
    new_venv: Path | None = None
    state_error: str | None = None
    launcher_error: str | None = None
    migration_rules: list[_ReconcileAction] | None = []
    runtime_phase_complete = False
    transient_pending_recorded = False
    activation_previous_record = profile_record
    daemon_was_running_before_activation = False

    def _ensure_baseline_profile_record():
        """Record the serving reality before any pending marker references it.

        A pending marker presumes an authoritative active pair; a first-ever
        transition on an unrecorded installation adopts what the active
        runtime actually realizes.
        """
        nonlocal activation_previous_record
        existing = execution_profile.load_state().record
        if existing is not None:
            activation_previous_record = existing
            return existing
        try:
            current_mode, current_onnx_version = inspect_runtime_identity(pre_python)
            baseline_profile = execution_profile.profile_for_mode(current_mode)
            baseline_unfinished = {
                'profile': target_profile.profile_id,
                'reason': 'no prior completed provider-and-model proof exists',
                'repair': f'daecore update --accelerator {requested_mode}',
                'recorded_at': dt.datetime.now(dt.UTC).isoformat(),
            }
            baseline_reason = (
                f'adopted from the active runtime ({current_mode}) '
                'ahead of a staged transition'
            )
            baseline_detail = (
                'runtime identity recorded for rollback; model proof remains '
                'unfinished'
            )
        except RuntimeError as exc:
            # An explicit repair must still be able to replace an ONNX runtime
            # that no longer imports. Keep serving on the deterministic CPU
            # floor and record the unresolved target plainly; never invent a
            # provider or stamp the candidate's version onto the old runtime.
            current_onnx_version = 'unverified'
            baseline_profile = execution_profile.FLOOR_PROFILE
            baseline_reason = 'safe CPU floor while repairing an unreadable runtime'
            baseline_detail = f'active runtime could not be inspected: {exc}'
            baseline_unfinished = {
                'profile': target_profile.profile_id,
                'reason': str(exc),
                'repair': f'daecore update --accelerator {requested_mode}',
                'recorded_at': dt.datetime.now(dt.UTC).isoformat(),
            }
        activation_previous_record = execution_profile.write_activation(
            requested_mode=requested_mode,
            requested_source=requested_source,
            profile=baseline_profile,
            runtime_target=(
                str(current_rt) if current_rt is not None else None
            ),
            onnx_runtime_version=current_onnx_version,
            selection_reason=baseline_reason,
            verification_detail=baseline_detail,
            acceleration_unfinished=baseline_unfinished,
        )
        return activation_previous_record

    try:
        # 1. Install and validate side-by-side before flipping current. The
        # candidate must import its real MCP server and pass `pip check`;
        # otherwise the previously selected runtime remains current.
        _stage(
            'apply',
            f'Installing runtime daecore-{display_target_version}',
            'side-by-side install + readiness gate + atomic pointer flip',
        )
        from daecore.inference.accelerator import ensure_runtime_provider
        from daecore.testing.crashpoints import crashpoint

        def _prepare_candidate(candidate: Path) -> None:
            nonlocal activation_previous_record
            nonlocal daemon_was_running_before_activation
            nonlocal transient_pending_recorded
            candidate_python = str(_exe(candidate, 'python'))
            _stage(
                'apply',
                f'Verifying {target_runtime_plan.label} runtime',
                'fixed version + provider execution check',
            )

            def _install(requirement: str) -> int:
                result = _run(
                    [candidate_python, '-m', 'pip', 'install', requirement],
                    check=False,
                    quiet=True,
                )
                _touch_lock(lock)
                return result

            ensure_runtime_provider(
                target_runtime_plan,
                python_executable=candidate_python,
                install=_install,
            )
            _note_embed_graph_posture(target_runtime_plan, candidate_python)
            update.validate_runtime_candidate(candidate)
            # The persisted record still names the OLD profile mid-transition,
            # so record the TARGET as pending, keyed to this candidate's own
            # path: the pending-candidate provenance makes the candidate's
            # subprocesses — and only them — realize the target profile,
            # while every other process keeps the authoritative old pair.
            # Without this, model preparation below would resolve the OLD
            # placements (breaking accelerator downgrades outright and
            # leaving the target's realizations unprobed on upgrades). A
            # completed activation replaces the record wholesale, clearing
            # the marker; a failed or abandoned transition clears it
            # explicitly.
            _ensure_baseline_profile_record()
            execution_profile.record_pending(
                profile=target_profile,
                runtime_target=str(candidate),
                reason=(
                    'corpus-execution-change'
                    if embedding_execution_change
                    else 'runtime-transition'
                ),
                served_generation=(
                    served_embedding.generation
                    if served_embedding is not None
                    else None
                ),
                requested_mode=requested_mode,
                requested_source=requested_source,
                selection_reason=selection_reason,
                onnx_runtime_version=target_runtime_plan.runtime_version,
            )
            transient_pending_recorded = True
            # Prepare the models THROUGH the candidate BEFORE any pointer
            # moves: the exact bundles the target profile serves are
            # downloaded, verified, and functionally probed while the active
            # runtime (and its own leased models) keeps serving. `-m daecore`
            # bypasses the console stub's re-exec into `runtime/current`, so
            # this genuinely runs the candidate's interpreter. Exit 4 is the
            # documented degradation (fusion-only reranking / deterministic
            # stamping); any other failure refuses activation outright.
            if not getattr(args, 'skip_models', False):
                _stage(
                    'apply',
                    'Preparing runtime models',
                    'through the staged candidate, before activation',
                )
                models_rc = _run(
                    [candidate_python, '-m', 'daecore', 'models', 'prepare'],
                    check=False,
                    quiet=True,
                    isolated_python=True,
                )
                _touch_lock(lock)
                if models_rc == exit_codes.PARTIAL:
                    term.step(
                        'warn',
                        'models prepared with degradation',
                        detail='a documented model fallback is in effect',
                        stream=sys.stdout,
                    )
                elif models_rc != 0:
                    raise RuntimeError(
                        'model preparation through the candidate runtime '
                        f'exited {models_rc}; the active runtime and its '
                        'models are unchanged'
                    )
            if not embedding_execution_change:
                # Journal the activation so the pointer flip and the profile
                # record converge as one pair across any interruption.
                new_record = execution_profile.build_activation_record(
                    requested_mode=requested_mode,
                    requested_source=requested_source,
                    profile=target_profile,
                    runtime_target=str(candidate),
                    onnx_runtime_version=target_runtime_plan.runtime_version,
                    selection_reason=selection_reason,
                    verification_detail=(
                        'candidate passed the provider execution check and '
                        'model preparation'
                    ),
                )
                from daecore.daemon.status import build_snapshot

                try:
                    daemon_was_running_before_activation = bool(
                        build_snapshot().get('alive')
                    )
                except Exception as exc:  # noqa: BLE001 - uncertainty blocks a flip
                    raise RuntimeError(
                        f'daemon state could not be inspected before runtime flip: {exc}'
                    ) from exc
                profile_transition.write_transition_journal(
                    profile_transition.TransitionJournal(
                        phase='runtime-flip',
                        owner_pid=os.getpid(),
                        daemon_was_running=daemon_was_running_before_activation,
                        old_runtime_target=(
                            str(current_rt) if current_rt is not None else None
                        ),
                        new_runtime_target=str(candidate),
                        new_record=new_record.payload(),
                        previous_record=(
                            activation_previous_record.payload()
                            if activation_previous_record is not None
                            else None
                        ),
                    ),
                )
                crashpoint('profile-transition-journal-written')
                stopped = _stop_daemon()
                daemon_was_running_before_activation = bool(
                    daemon_was_running_before_activation or stopped
                )
                for _attempt in range(20):
                    try:
                        still_alive = bool(build_snapshot().get('alive'))
                    except Exception as exc:  # noqa: BLE001 - uncertainty blocks a flip
                        raise RuntimeError(
                            f'daemon shutdown could not be verified before runtime flip: {exc}'
                        ) from exc
                    if not still_alive:
                        break
                    time.sleep(0.1)
                else:
                    raise RuntimeError('the daemon stayed live before the runtime flip')

        outcome = update.install_side_by_side(
            target_version=target_version,
            requirement_version=requirement_version,
            runtime_root=runtime_root,
            pip_install=pip_install,
            pre_activate=_prepare_candidate,
            activate=not embedding_execution_change,
        )
        if outcome.status == 'error':
            profile_transition.clear_transition_journal()
            profile_restore_error = None
            if transient_pending_recorded:
                # The candidate this run staged is dead; its pending marker
                # must not report a rebuild-gated transition that no longer
                # exists. A pre-existing staged transition from an earlier
                # run is untouched — this flag is set only after THIS run
                # recorded its own marker.
                try:
                    if activation_previous_record is not None:
                        execution_profile.restore_record(activation_previous_record)
                    else:
                        execution_profile.remove_state()
                except Exception as exc:  # noqa: BLE001 - report incomplete rollback
                    profile_restore_error = str(exc)
            daemon_repair = None
            if daemon_was_running_before_activation:
                if _run(
                    [daecore_exe_pre, 'restart'], check=False, quiet=True,
                    isolated_python=True,
                ) != 0:
                    daemon_repair = 'the previous daemon did not restart'
            term.step(
                'fail', 'side-by-side runtime installation failed',
                detail=(
                    f'{outcome.detail}; the current runtime pointer was '
                    'not promoted. Re-run `daecore update` after fixing the cause'
                    + (
                        '; run `daecore restart` first'
                        if daemon_repair is not None else ''
                    )
                    + (
                        '; prior profile state was not restored '
                        f'({profile_restore_error}); run `daecore doctor`'
                        if profile_restore_error is not None else ''
                    )
                ),
                stream=sys.stderr,
            )
            return exit_codes.FAILED
        _touch_lock(lock)
        if outcome.operation == 'adopted-existing':
            term.step(
                'info',
                'runtime target',
                detail=f'adopted existing daecore-{display_target_version}',
                stream=sys.stdout,
            )
        new_venv = outcome.target_dir
        new_exe = str(_exe(new_venv, 'daecore'))

        if embedding_execution_change:
            # Staged, verified, models prepared — but corpus execution differs
            # from the served index, so no pointer moved. A plain refresh
            # re-embeds and activates both pointers together.
            _stage(
                'apply',
                'Recording pending profile transition',
                f'{target_profile.profile_id} staged; rebuild required',
            )
            # Also recorded inside `_prepare_candidate` (so the candidate's
            # model preparation realizes the target); re-recording here is
            # an idempotent overwrite that keeps the durable staging even
            # when an install seam bypassed pre-activation.
            _ensure_baseline_profile_record()
            execution_profile.record_pending(
                profile=target_profile,
                runtime_target=str(new_venv),
                reason='corpus-execution-change',
                served_generation=(
                    served_embedding.generation
                    if served_embedding is not None
                    else None
                ),
                requested_mode=requested_mode,
                requested_source=requested_source,
                selection_reason=selection_reason,
                onnx_runtime_version=target_runtime_plan.runtime_version,
            )
            crashpoint('profile-pending-recorded')
            term.step(
                'warn',
                'profile transition is pending an index rebuild',
                detail=(
                    'the staged runtime uses a different corpus embedding '
                    'execution than the served index; the active runtime and '
                    'index keep serving unchanged'
                ),
                stream=sys.stdout,
            )
            term.fix_hint('daecore refresh', stream=sys.stdout)
            term.summary(
                'candidate staged; run `daecore refresh` to activate',
                stream=sys.stdout,
            )
            return exit_codes.OK
        crashpoint('profile-runtime-flipped')
        _stage(
            'apply',
            'Recording execution profile',
            f'{target_profile.label} ({target_profile.profile_id})',
        )
        # The journal's recovery IS the normal completion: the pointer now
        # sits at the candidate, so recovery writes the journaled record and
        # clears the journal — the same convergence a crash would get. A
        # missing journal (an install seam that bypassed pre-activation, or a
        # journal already consumed) still owes the record: the flip happened.
        try:
            transition_finish = profile_transition.recover_incomplete_transition()
            if transition_finish is None:
                execution_profile.write_activation(
                    requested_mode=requested_mode,
                    requested_source=requested_source,
                    profile=target_profile,
                    runtime_target=str(new_venv),
                    onnx_runtime_version=target_runtime_plan.runtime_version,
                    selection_reason=selection_reason,
                    verification_detail=(
                        'candidate passed the provider execution check and '
                        'model preparation'
                    ),
                )
                transition_finish = 'completed'
        except execution_profile.ProfileError as exc:
            transition_finish = f'error: {exc}'
        if transition_finish != 'completed':
            state_error = (
                'the execution-profile record was not activated '
                f'(transition {transition_finish})'
            )
        crashpoint('profile-state-recorded')

        # The old daemon was stopped inside pre-activation, before either the
        # runtime pointer or profile record moved. It therefore never observes
        # the new profile through old process code.
        _stage('apply', 'Daemon quiesced', 'stopped before runtime activation')
        _touch_lock(lock)

        # 2b. Migrate the configuration authority through the NEW runtime —
        # the only code guaranteed to understand the target schema. The
        # daemon is stopped and the maintenance lease is held. The command
        # streams (not quiet): its overlap and conflict decisions are hard
        # interactive prompts a generic --yes cannot answer. A failed or
        # refused migration stops the update here, before any further
        # convergence step runs against an unmigrated configuration.
        _stage(
            'apply',
            'Migrating configuration authority',
            'single-file schema-v2 migration through the new runtime',
        )
        migrate_rc = _run(
            _config_migrate_apply_command(new_exe),
            check=False,
            quiet=False,
            isolated_python=True,
        )
        _touch_lock(lock)
        if migrate_rc != 0:
            term.step(
                'fail',
                'configuration migration did not converge',
                detail=(
                    f'`daecore _config-migrate --apply` exited {migrate_rc}; '
                    'resolve the reported configuration state and re-run '
                    '`daecore update`'
                ),
                stream=sys.stderr,
            )
            return exit_codes.FAILED

        # 3. Model preparation already happened through the candidate BEFORE
        # the flip (see `_prepare_candidate`): a candidate whose models could
        # not be delivered and probed never becomes the active runtime.

        # 4. Host configs — global; refresh through the NEW exe.
        _stage('apply', 'Refreshing host configurations', 'through the new runtime')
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

        # 5. Keep the stable pipx entry deliberately small and current. The
        # seed's full dependency set is not a second runtime contract; only its
        # stdlib handoff module is copied and then re-read for verification.
        _stage('apply', 'Refreshing stable launcher', 'verified pipx handoff')
        launcher_error = _refresh_stable_launcher(new_venv)
        if launcher_error is not None:
            term.step(
                'fail', 'stable launcher refresh', detail=launcher_error,
                stream=sys.stderr,
            )
        _touch_lock(lock)

        # 6. Ask the NEW runtime for its global data plan. This is not gated on
        # cwd being a workspace: the index and memory store are installation
        # state, and `refresh --all` resolves registered workspaces itself.
        migration_rules = _remaining_reconcile_rules(new_exe, reconcile_cwd)
        _touch_lock(lock)

        # 7. GC old runtimes, keeping whatever `current` and `rollback` point
        #    at RIGHT NOW — never `new_venv`. On the happy path current ==
        #    new_venv, but keying GC off new_venv while `current` is elsewhere
        #    (a build the pointer was never flipped onto) would delete the live
        #    `current` and brick the pointer. One health() snapshot yields both.
        _stage('apply', 'Pruning old runtimes', 'keeping the current and rollback targets')
        rt_health = runtime.health()
        keep = {p for p in (rt_health.current_target, rt_health.rollback_target) if p is not None}
        # A staged pending candidate is owned by the recorded transition and
        # must survive ordinary collection until the transition completes,
        # fails, or is cancelled (clearing pending releases it).
        pending_view = execution_profile.load_state()
        pending_record = pending_view.record
        if pending_record is not None and pending_record.pending is not None:
            pending_target = pending_record.pending.get('runtime_target')
            if pending_target:
                keep.add(Path(str(pending_target)))
        locked = _gc_runtimes(runtime_root, keep=keep)
        if locked:
            term.step('warn', 'runtime gc',
                      detail=f'{len(locked)} dir(s) still in use — kept', stream=sys.stdout)

        version_after = _installed_version(new_venv) if new_venv is not None else None
        # Record provenance while both mutation arbiters remain held. Host
        # template convergence is independent: even if setup failed, the runtime
        # pointer already changed and the state must describe that truth so a
        # retry repairs templates instead of reinstalling identical code.
        _stage('apply', 'Recording update currency', 'publishing the managed runtime receipt')
        current_after = runtime.current_target()
        if version_after is None or current_after is None:
            state_error = 'the promoted runtime identity could not be read'
        else:
            state = update.UpdateState(
                source_kind='local' if source_hash is not None else 'published',
                installed_version=version_after,
                runtime_target=str(current_after),
                source_path=plan.install_spec if source_hash is not None else None,
                source_hash=source_hash,
                source_revision=(
                    update.committed_revision(plan.install_spec)
                    if source_hash is not None else None
                ),
                checked_at=time.time(),
            )
            try:
                update.write_update_state(state)
            except (OSError, update.UpdateStateError, ValueError) as exc:
                state_error = str(exc)
        if state_error is not None:
            term.step(
                'fail',
                'update receipt publication failed',
                detail=(
                    f'{state_error}; the runtime was installed, but its source '
                    'provenance was not recorded'
                ),
                stream=sys.stderr,
            )
        runtime_phase_complete = True
    finally:
        try:
            lifecycle_lease.release()
        except BaseException:
            lock_handle.release()
            raise
        if not runtime_phase_complete:
            lock_handle.release()

    # Child migration commands own their own index/store admission and may need
    # the offline maintenance fence, so that lease is now free. Keep update.lock
    # held until convergence and restart finish: host relays use it to avoid
    # launching a competing daemon against half-migrated package data.
    try:
        migration_error: str | None = None
        if new_venv is not None:
            if migration_rules:
                _stage(
                    'apply', 'Converging package data',
                    'normal cache-aware rebuild; --cold is never automatic',
                )
            _migration_ok, migration_error = _converge_data_migrations(
                str(_exe(new_venv, 'daecore')),
                reconcile_cwd,
                migration_rules,
            )
            if migration_error is not None:
                term.step(
                    'fail', 'data migration did not converge',
                    detail=(
                        f'{migration_error}. `refresh --all --cold` was not run; use it '
                        'only when an explicit clean-room rebuild is intended'
                    ),
                    stream=sys.stderr,
                )

        # Package-data convergence is part of explicit update completion. The
        # runtime pointer may already have moved, but an unreadable plan, failed
        # owner command, or non-empty re-probe keeps the overall verdict failed.
        # Daemon bootstrap remains detection-only and never starts these builds.
        intent_error = _reconcile_assurance_intents()
        if intent_error is not None:
            term.step(
                'fail',
                'assurance intent registry',
                detail=intent_error,
                stream=sys.stderr,
            )
        if (
            host_rc != 0
            or state_error is not None
            or launcher_error is not None
            or migration_error is not None
            or intent_error is not None
        ):
            final_rc = exit_codes.FAILED
        else:
            final_rc = exit_codes.OK

        # 7. Restart the daemon on the new runtime (unless opted out) and
        # verify the realized profile. An immediate failure automatically
        # undoes the activation: the previous runtime and profile record are
        # restored and proven to serve again. Later steady-state failures are
        # never auto-rolled-back — that boundary belongs to the degradation
        # policy, not the updater.
        restarted = False
        if not getattr(args, 'no_restart', False) and new_venv is not None:
            _stage('apply', 'Restarting daemon', 'new runtime serves immediately')
            restart_ok = _run(
                [new_exe, 'restart'],
                check=False,
                quiet=True,
                isolated_python=True,
            ) == 0
            if restart_ok and not _verify_activated_daemon(
                new_exe, target_profile.profile_id,
            ):
                restart_ok = False
                term.step(
                    'fail',
                    'activated daemon did not verify its profile state',
                    stream=sys.stdout,
                )
            if restart_ok:
                restarted = True
            else:
                term.step(
                    'fail',
                    'daemon activation failed',
                    detail=(
                        'runtime installed but verified startup did not '
                        'succeed; undoing the activation'
                    ),
                    stream=sys.stdout,
                )
                final_rc = exit_codes.FAILED
                rollback_detail = _undo_activation(
                    previous_record=activation_previous_record,
                    execution_profile=execution_profile,
                )
                term.step(
                    'warn' if rollback_detail.startswith('previous') else 'fail',
                    'activation rollback',
                    detail=rollback_detail,
                    stream=sys.stdout,
                )

        # 8. Receipt.
        total = term._fmt_secs(time.monotonic() - t_start)
        _stage(
            'verify',
            'Verifying update receipt',
            f'target={version_after or "unknown"}; elapsed={total}',
        )
        # Content-addressed source identity stays in the update-state receipt
        # and runtime directory; normal CLI copy shows the package version.
        display_version = display_target_version if source_hash else version_after
        _update_receipt(
            plan.current_version, display_version, total,
            host_rc=host_rc,
            restarted=restarted, ok=(final_rc == exit_codes.OK),
            release_notes_url=update.CHANGELOG_URL if source_hash is None else None,
            connected=flow is not None,
        )
        if flow is not None:
            complete_detail = (
                f'adopted existing daecore-{display_target_version}; runtime current'
                if outcome.operation == 'adopted-existing'
                else 'runtime updated and current'
            )
            failure_detail = (
                'runtime receipt was not verified; inspect the preceding error'
                if state_error is not None
                else 'runtime updated; stable launcher refresh failed'
                if launcher_error is not None
                else 'runtime updated; required data migration failed'
                if migration_error is not None
                else 'runtime updated; host configuration refresh failed'
                if host_rc != 0
                else 'runtime updated; daemon restart failed'
            )
            flow.finish(
                'complete' if final_rc == exit_codes.OK else 'failed',
                detail=complete_detail if final_rc == exit_codes.OK else failure_detail,
            )
        return final_rc
    finally:
        lock_handle.release()


__all__ = [
    'UpdatePlan', 'build_plan', 'cmd_update', 'resolve_source', 'source_tree_hash',
]
