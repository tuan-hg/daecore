"""`daecore update` — one-command version promotion, side-by-side.

This module is the update command's adapter: it resolves what should be
installed (a local source tree or the newest stable release), probes what is
already current, invokes the one owning transition interface —
``daecore.daemon.activation`` — with the resolved plan, and renders its typed
outcome. The transition owner controls the complete journaled sequence:
authority acquisition, candidate staging and proof, daemon stop, the atomic
pointer/record pair swap, daemon verification, commit, and automatic
predecessor restoration. Convergence that follows a committed pair — host
templates, the stable pipx launcher, package-data migrations, and assurance
intents — remains here because it is installation currency, not pair state.
Schema and embedder changes run the normal cache-aware ``refresh --all``
path; classifier changes run ``memory reclassify``. ``update`` never
chooses ``refresh --all --cold`` because only the operator may request a
clean-room rebuild that discards reusable work.

Side-by-side, never in place: the update runs FROM the current runtime and
provisions a fresh ``~/.daecore/runtime/daecore-<version>/`` without touching
a single file in the running one. Because no busy executable is ever
overwritten, there is no detached handoff and no platform split — one
continuous process on Windows and POSIX alike. The first update from a
pipx-only install provisions the side-by-side runtime root; every later
update installs beside the active runtime.

Self-replacement discipline still holds: this process's in-memory modules are
the OLD runtime's, so everything that must observe the candidate — model
preparation before activation, and the post-commit convergence steps (setup,
drift planning, migrations) — executes as a SUBPROCESS of the candidate
runtime's executables; nothing trusts in-process imports of daecore code to
describe the new runtime.
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterable
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path

from daecore import term
from daecore._atomic_file import atomic_copy_file, atomic_write_bytes
from daecore.cli import data
from daecore.package_install import runtime_executable as _exe
from daecore.relay import maintenance_refusal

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
        from daecore.workspace.scope import current_process_scope
        scope = current_process_scope()
        return scope.display_name if scope.resolved else None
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


def _build_inputs(directory: Path, *, output: Path | None = None) -> list[Path]:
    """Every file under ``directory`` that is a build input.

    Build noise (``__pycache__``, bytecode, ``.DS_Store``), a nested ``.git``
    and the compiler's ``output`` tree are not inputs; none is traversed.
    """
    files: list[Path] = []
    for current, directories, names in os.walk(directory):
        directories[:] = [
            name for name in directories
            if name not in _HASH_SKIP_DIRS and name != '.git' and Path(current) / name != output
        ]
        files.extend(
            Path(current) / name for name in names
            if Path(name).suffix not in _HASH_SKIP_SUFFIXES and name not in _HASH_SKIP_NAMES
        )
    return files


def _digest_inputs(files: list[Path], *, root: Path, seed: bytes = b'') -> str:
    """SHA-256 over each file's ``root``-relative path and content, in path order."""
    import hashlib

    digest = hashlib.sha256(seed)
    for path in sorted(files):
        digest.update(str(path.relative_to(root)).replace(os.sep, '/').encode('utf-8'))
        digest.update(b'\0')
        digest.update(path.read_bytes())
        digest.update(b'\0')
    return digest.hexdigest()


def source_tree_hash(install_spec: str) -> str | None:
    """Stable content hash of a LOCAL source tree, or None for a published spec.

    Fingerprints EVERY file the wheel ships from ``src/`` — not just ``*.py``.
    The Hatch wheel sets ``packages = ["src/daecore"]``, so it carries package
    data (setup templates, ``canonical_source_paths.json``, admission model
    data, ...) alongside the modules. Hashing only ``*.py`` would let a
    template- or asset-only fix share a fingerprint with the
    installed build, so the no-op fast path would wrongly skip shipping it. Build
    noise (``__pycache__``/``*.pyc``/``.DS_Store``) is excluded so the hash is
    deterministic. Native source and package metadata inputs are included; the
    native compiler's target directory is not. Each file's repo-relative path
    is hashed too, so a rename alone changes it.

    A published install carries no inspectable tree → None → never short-circuits.
    """
    if not os.path.isdir(install_spec):
        return None
    root = Path(install_spec)
    src = root / 'src'
    if not src.is_dir():
        return None
    native = root / 'native'
    files = [*_build_inputs(src), *_build_inputs(native, output=native / 'target')]
    files.extend(
        root / name for name in ('pyproject.toml', 'README.md', 'LICENSE', 'NOTICE')
        if (root / name).is_file()
    )
    return _digest_inputs(files, root=root)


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
    executable they target. Preserve the ordinary user environment while
    removing Python import overrides that could silently redirect that
    executable back into the source checkout.
    """
    env = {**os.environ, **(overrides or {})}
    env.pop('PYTHONPATH', None)
    env.pop('PYTHONHOME', None)
    return env


def _update_convergence_env() -> dict[str, str]:
    """Mark candidate children that belong to this live update process."""
    from daecore.daemon.update import UPDATE_CONVERGENCE_ENV_VAR

    return {UPDATE_CONVERGENCE_ENV_VAR: '1'}


def _installation_fenced_for_update() -> bool:
    """Keep the shared daemon down only for the installation-wide fence.

    A workspace-only disable must not stop other workspaces from regaining the
    shared daemon after an installation update. An unreadable user sentinel
    fails closed and keeps the daemon stopped.
    """
    from daecore.sentinel.lifecycle import sentinel_state

    return sentinel_state(scope='user') != 'enabled'


def _templates_current(daecore_exe: str) -> bool:
    """True when installation-owned host templates need no refresh.

    Setup's host inventory is entirely user scoped. Its check and apply use
    the target runtime with no source Python overrides or temporary project.
    """
    proc = subprocess.run(
        [daecore_exe, 'setup', '--check'],
        capture_output=True, text=True,
        encoding='utf-8', errors='replace',
        env=_isolated_runtime_env(_update_convergence_env()),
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
    own owner (`setup`, `refresh --all`, or `memory reclassify`) in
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


def _versions_equal(left: str, right: str) -> bool:
    """PEP 440 equality, not string equality.

    One side comes from ``importlib.metadata`` (normalized at build time)
    and the other from the raw ``__version__`` literal, so a valid but
    non-canonical release string (``0.3.0-rc1`` vs ``0.3.0rc1``) must not
    fail the runtime-identity gate. Unparseable strings fall back to exact
    equality, keeping the gate fail-closed on a genuine mismatch."""
    if left == right:
        return True
    try:
        from packaging.version import Version

        return Version(left) == Version(right)
    except Exception:  # noqa: BLE001 - an unparseable version cannot match
        return False


@dataclass(frozen=True)
class _ReconcileAction:
    name: str
    command: tuple[str, ...]


_SAFE_RECONCILE_COMMANDS = frozenset({
    ('refresh', '--all'),
    ('memory', 'reclassify'),
    ('update',),
})

# The bridge answer is a plan over already-persisted fingerprints: config
# load plus a handful of index/store meta reads, with no model work. The
# bound is generous because a cold candidate venv pays full interpreter and
# import start-up; a probe that cannot answer inside it is treated as failed
# and the update fails closed.
_DRIFT_PLAN_TIMEOUT_SEC = 300.0

# The internal `_drift-plan` protocol version this updater understands. A
# candidate emitting a different integer changed the protocol deliberately;
# the probe fails closed rather than guessing at its plan.
_DRIFT_PLAN_SCHEMA = 2


def _remaining_reconcile_rules(
    new_exe: str, cwd: str, *, expected_version: str | None,
) -> list[_ReconcileAction] | None:
    """Actions the NEW runtime still plans (``[]`` = provably
    nothing), or ``None`` on any probe failure.

    The probe is plan-only (the hidden ``_drift-plan`` bridge) and runs
    through the NEW runtime so the hint reflects the fingerprints the installed
    code actually carries. Rule identity matters: the classifier rule can only
    converge through ``daecore memory reclassify`` (an explicit offline
    operation), so the hint always names the actual owning command.

    Fail closed on every irregular answer: a timeout, an exit code other than
    the plan verdicts (0 clean / 3 drift), stdout that is not exactly one JSON
    object, an unexpected protocol version, an answer from a runtime other
    than ``expected_version``, or a planned command outside the closed safe
    vocabulary."""
    if not isinstance(expected_version, str) or not expected_version:
        # Without an independently read distribution version, the caller
        # cannot prove that the subprocess answer came from the runtime it
        # intended to probe.
        return None
    cmd = [new_exe, '_drift-plan']
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              encoding='utf-8', errors='replace', cwd=cwd,
                              env=_isolated_runtime_env(_update_convergence_env()),
                              timeout=_DRIFT_PLAN_TIMEOUT_SEC)
        if proc.returncode not in (0, 3):
            return None
        # One JSON object and nothing else: json.loads refuses trailing text,
        # and any leading chrome breaks the parse, so a noisy child cannot
        # smuggle a plan past this read.
        payload = json.loads(proc.stdout)
        if not isinstance(payload, dict):
            return None
        if payload.get('ok') is not True:
            return None
        if payload.get('schema_version') != _DRIFT_PLAN_SCHEMA:
            return None
        responder = payload.get('runtime_version')
        if not isinstance(responder, str) or not responder:
            return None
        if not _versions_equal(responder, expected_version):
            return None
        planned = payload.get('planned')
        if not isinstance(planned, list):
            return None
        drift = payload.get('drift')
        if not isinstance(drift, bool) or drift != bool(planned):
            return None
        if proc.returncode != (3 if drift else 0):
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
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def _converge_data_migrations(
    new_exe: str,
    rules: list[_ReconcileAction] | None,
    *,
    expected_version: str | None,
    update_lock,
    skip_models: bool,
    restart_daemon: bool,
) -> tuple[bool, str | None]:
    """Use the same candidate-owned transaction for an already-current package."""
    if rules is None:
        return False, 'the runtime could not inspect required data migrations'
    if not rules:
        return True, None
    from types import SimpleNamespace

    from daecore.daemon import update, update_transaction
    from daecore.inference import profile

    candidate = Path(new_exe).resolve().parent.parent
    receipt = update.read_update_state()
    record = profile.load_state_strict()
    if receipt is None or record is None or expected_version is None:
        return False, 'installed runtime provenance is required before data migration'
    request = SimpleNamespace(
        candidate_version=expected_version, predecessor_exe=new_exe,
        requested_mode=record.requested_mode, requested_source=record.requested_source,
        skip_models=skip_models, restart_daemon=restart_daemon,
        new_update_state=update.update_state_payload(receipt),
    )
    update_transaction.verify_protocol(candidate)
    journal_id = update_transaction.prepare_request(request, candidate)
    outcome = update_transaction.dispatch(update_lock=update_lock, journal_id=journal_id)
    return outcome.status == 'committed', None if outcome.status == 'committed' else outcome.detail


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
        from tempfile import TemporaryFile

        from daecore.subprocesses import failure_output

        # Compiler output can be large. Keep it off the heap and preserve one
        # complete log per failure, while the terminal shows only its final detail.
        with TemporaryFile() as transcript:
            proc = subprocess.run(cmd, stdout=transcript, stderr=subprocess.STDOUT,
                                  env=merged_env, cwd=cwd)
            if proc.returncode != 0:
                detail = failure_output(transcript)
                if detail:
                    with term.suspend_live_output(stream=sys.stdout):
                        data.emit(detail + '\n', stream=sys.stderr, end='', flush=True)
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
    installation-wide: the host inventory resolves only user-owned targets.
    """
    return _run(
        [exe, 'setup', '--refresh-templates', '--yes', '--force'],
        check=False,
        quiet=True,
        env=_update_convergence_env(),
        isolated_python=True,
    )


# Three entries cover the working revision, the one before it, and a branch
# an operator moves between; beyond that a stale wheel is only disk.
_CORE_WHEEL_CACHE_KEEP = 3
# A writer's staging directory lives for one file copy; an hour-old one was
# left by a process that died before renaming it into place.
_CORE_WHEEL_STAGING_GRACE = 3600.0


@dataclass(frozen=True)
class _CompiledCore:
    """The compiled core an update installs.

    ``built`` is the wheel compiled by this run when no published entry matched
    ``identity``. It is published for reuse only once a runtime recording this
    identity has been validated and selected, so the cache never serves a core
    that no update has run. Deleting ``core-wheels/<identity>`` under the
    Daecore home forces a rebuild.
    """

    identity: str
    built: Path | None


def native_core_identity(native: Path) -> str:
    """Content hash of every native build input, with the tags its wheel carries.

    Deliberately a superset of the build backend's own staging identity: the
    backend hashes its manifests and ``src/``, this hashes the whole tree it
    builds from. A superset can only miss a reuse opportunity; it can never
    serve a wheel built from different source inputs. The compiler's target
    directory is excluded because it is output, not input. The interpreter tag
    and machine belong in the key because the wheel is specific to both. The
    host toolchain is not part of the key: a compiler or linker upgrade leaves
    a published wheel valid, and the next native source change rebuilds with
    the new one.
    """
    seed = f'{sys.implementation.cache_tag}\0{platform.machine()}\0'.encode()
    return _digest_inputs(_build_inputs(native, output=native / 'target'), root=native, seed=seed)


def _core_wheel_cache() -> Path:
    from daecore.paths import home

    return home() / 'core-wheels'


def _cached_core_wheel(identity: str) -> Path | None:
    """The one core wheel published for these native inputs, or None.

    A directory holding anything but exactly one ``daecore-core`` wheel is not
    a usable entry: publication is a directory rename, so a partial entry
    cannot appear under this name, and an ambiguous or foreign one is a reason
    to rebuild rather than guess.
    """
    from packaging.utils import parse_wheel_filename

    entry = _core_wheel_cache() / identity
    try:
        wheels = sorted(entry.glob('*.whl')) if entry.is_dir() else []
    except OSError:
        return None
    if len(wheels) != 1:
        return None
    try:
        name = parse_wheel_filename(wheels[0].name)[0]
    except ValueError:
        return None
    return wheels[0] if name == 'daecore-core' else None


def _store_core_wheel(identity: str, wheel: Path) -> str | None:
    """Publish one core wheel for reuse; the reason when it could not be.

    The entry is assembled under a private temporary name and renamed into
    place, so a reader either sees a complete entry or none and two writers
    never share a staging directory. A cache never fails an update: the caller
    reports the reason and carries on.
    """
    cache = _core_wheel_cache()
    entry = cache / identity
    staging: Path | None = None
    try:
        if entry.exists():
            return None
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f'.{identity}.', dir=cache))
        if not atomic_copy_file(wheel, staging / wheel.name):
            return f'could not copy {wheel.name} into {cache}'
        staging.replace(entry)
        staging = None
        _prune_core_wheels(cache, keep=_CORE_WHEEL_CACHE_KEEP)
        return None
    except OSError as exc:
        return f'{cache}: {exc}'
    finally:
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)


def _prune_core_wheels(cache: Path, *, keep: int):
    """Keep the entries most recently published or reused; remove the rest.

    A staging directory older than the grace period was left by a writer that
    died before renaming it into place, and goes too. Returns what was removed
    or could not be, as work results.
    """
    from daecore.work import WorkResult

    try:
        children = list(cache.iterdir())
    except OSError as exc:
        return (WorkResult(cache, 'failed', str(exc)),)
    entries: list[tuple[float, Path]] = []
    stale: list[tuple[Path, str]] = []
    now = time.time()
    for path in children:
        try:
            if not path.is_dir():
                continue
            modified = path.stat().st_mtime
        except OSError:
            continue
        if not path.name.startswith('.'):
            entries.append((modified, path))
        elif now - modified > _CORE_WHEEL_STAGING_GRACE:
            stale.append((path, 'staging left by an interrupted publication'))
    entries.sort(reverse=True)
    stale.extend((path, 'superseded compiled core') for _modified, path in entries[keep:])
    results = []
    for path, reason in stale:
        size = _tree_bytes(path)
        try:
            shutil.rmtree(path)
        except OSError as exc:
            results.append(WorkResult(path, 'failed', str(exc)))
        else:
            results.append(WorkResult(path, 'removed', reason, bytes_removed=size))
    return tuple(results)


def _tree_bytes(path: Path) -> int:
    try:
        return sum(item.stat().st_size for item in path.rglob('*') if item.is_file())
    except OSError:
        return 0


def collect_core_wheels(home: Path):
    """Bound the compiled-core cache under ``home`` for the artifact janitor."""
    cache = Path(home) / 'core-wheels'
    if not cache.is_dir():
        return ()
    return _prune_core_wheels(cache, keep=_CORE_WHEEL_CACHE_KEEP)


def _record_core_identity(venv_dir: Path, identity: str) -> None:
    """Bind an installed runtime to the native inputs its core was built from.

    Written beside the runtime rather than into shared update state: the claim
    is about this artifact, and it stays true for as long as the artifact does.
    The installed payload digest covers the Daecore package only, so this file
    changes no fingerprint. The update publishes a built core only when this
    record names its identity, so a record that could not be written keeps the
    core out of the cache.
    """
    atomic_write_bytes(
        venv_dir / 'core-identity.json',
        json.dumps({'schema': 1, 'core_identity': identity}, indent=2).encode('utf-8') + b'\n',
    )


def _installed_core_identity(runtime: Path) -> str | None:
    """The identity a runtime's install recorded, or None when it recorded none."""
    try:
        payload = json.loads((runtime / 'core-identity.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    identity = payload.get('core_identity') if isinstance(payload, dict) and payload.get('schema') == 1 else None
    return identity if isinstance(identity, str) else None


@contextmanager
def _build_source_wheels(install_spec: str):
    """Keep locally built distributions alive through installation, then clean up.

    A checkout includes the compiled companion; a standalone Daecore source
    archive does not. Build every local package present, without substituting a
    registry version when its build fails. Published installs have no local work.
    A compiled core whose inputs match a published build is reused rather than
    rebuilt; one built here is published by the update once a runtime it was
    installed into has been validated and selected.
    """
    if not os.path.isdir(install_spec):
        yield None
        return
    from packaging.utils import parse_wheel_filename

    from daecore.package_install import pip_command
    from daecore.paths import home
    from daecore.work import WorkArea

    source = Path(install_spec).resolve()
    projects = [('daecore', source, 'Building the Python package')]
    native = source / 'native'
    core_identity = None
    if native.exists():
        if not (native / 'pyproject.toml').is_file():
            raise RuntimeError(f'compiled source is incomplete: {native / "pyproject.toml"} is missing')
        projects.insert(0, ('daecore-core', native, 'Building the compiled core'))
        core_identity = native_core_identity(native)
    with WorkArea(home()).allocate('source-wheels', reason='local package installation finished') as work:
        wheel_dir = work.payload
        wheel_dir.mkdir(mode=0o700)
        cached = _cached_core_wheel(core_identity) if core_identity else None
        if cached is not None:
            # The copy is the reuse; a failed copy is an ordinary cache miss.
            with term.task('Reusing the compiled core', stream=sys.stdout) as progress:
                if atomic_copy_file(cached, wheel_dir / cached.name):
                    # Retention follows use: a revision an operator returns to stays published.
                    with suppress(OSError):
                        os.utime(cached.parent)
                else:
                    progress.set_note('the published wheel could not be copied; rebuilding')
                    cached = None
        for name, project, label in projects:
            if name == 'daecore-core' and cached is not None:
                continue
            with term.task(label, stream=sys.stdout):
                rc = _run(
                    pip_command(sys.executable, ('wheel', '--no-deps', '-w', str(wheel_dir), str(project)),
                                work_path=work.path),
                    check=False, quiet=True,
                )
            if rc != 0:
                raise RuntimeError(f'failed to build {name} from {project}; see the build error above')
        wheels = sorted(wheel_dir.glob('*.whl'))
        try:
            identities = [parse_wheel_filename(path.name) for path in wheels]
        except ValueError as exc:
            raise RuntimeError('source build produced an invalid wheel filename') from exc
        if sorted(item[0] for item in identities) != sorted(name for name, _, _ in projects):
            raise RuntimeError('source build did not produce exactly the requested local packages')
        version = next(str(item[1]) for item in identities if item[0] == 'daecore')
        core = None
        if core_identity is not None:
            built = None if cached is not None else next(
                path for path, item in zip(wheels, identities, strict=True) if item[0] == 'daecore-core'
            )
            core = _CompiledCore(core_identity, built)
        yield tuple(str(path) for path in wheels), version, core


def _runtime_pip_install(artifacts: tuple[str, ...], *, core_identity: str | None = None):
    """Bind both local wheels to the runtime installer.

    The installer reads the wheels from a private temporary copy made by the
    process that owns the shared work group, so no shared file is read from
    another process and the candidate never carries the copy. uv links every
    unchanged distribution from its cache and writes console scripts for the
    candidate interpreter, so an update whose dependencies did not change
    copies almost nothing; it resolves against uv's index settings, not pip's.
    Without uv, pip installs the same copies.
    """
    def _install(venv_dir: Path, _target_version: str) -> None:
        from daecore.package_install import install_packages

        python = str(_exe(venv_dir, 'python'))
        with tempfile.TemporaryDirectory(prefix='daecore-install-', ignore_cleanup_errors=True) as staging:
            copies = tuple(str(shutil.copy2(artifact, Path(staging) / Path(artifact).name)) for artifact in artifacts)
            install_packages(python, copies, prefer_uv=True, compile=True)
        if core_identity is not None:
            _record_core_identity(venv_dir, core_identity)
    return _install


class _ConfigUnavailableError(RuntimeError):
    """Configuration could not load — a hard stop, not compat uncertainty.

    Candidate convergence needs this same configuration. An unreadable index
    can require a fenced rebuild, but invalid configuration must be repaired
    before the updater can plan that work.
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
        served.generation is None
        or served.contract != target_profile.embedding_compatibility.contract_id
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
    profile_suspect: bool,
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
        or profile_suspect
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
    unreadable identity so the caller requires candidate-owned convergence.
    This never treats incomplete stamps as a compatible no-op.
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
        conn = storage.open_db_readonly(config.index_path, allow_wal=True)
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
    remains_disabled: bool = False,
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
    if remains_disabled:
        daemon_state = 'remains stopped until `daecore enable`'
    else:
        daemon_state = (
            'restarted with the updated version'
            if restarted
            else 'will start on the next tool call'
        )
    rows.append(('daemon', daemon_state))
    term.panel('updated', rows, stream=sys.stdout)
    if not connected:
        term.summary(
            'Daecore is updated',
            elapsed=elapsed, stream=sys.stdout,
        )


def _unfinished_update_detail(
    *,
    host_rc: int = 0,
    relay_error: str | None = None,
    launcher_error: str | None = None,
    migration_error: str | None = None,
    intent_error: str | None = None,
    state_error: str | None = None,
) -> str:
    """Name every unfinished post-install step in one plain closing line."""
    unfinished: list[str] = []
    if host_rc:
        unfinished.append('agent connections')
    if relay_error is not None:
        unfinished.append('the MCP relay')
    if launcher_error is not None:
        unfinished.append('the Daecore command')
    if migration_error is not None:
        unfinished.append('stored data')
    if intent_error is not None:
        unfinished.append('health-check settings')
    if state_error is not None:
        unfinished.append('the installed-version record')
    joined = ', '.join(unfinished) if unfinished else 'final verification'
    return f'Daecore was installed, but setup did not finish: {joined}'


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


def _pending_update_target() -> Path | None:
    """The runtime dir a pending update record still names, if any."""
    from daecore.daemon import update

    state = update.read_pending_update_state()
    if state is None or not state.runtime_target:
        return None
    return Path(state.runtime_target)


def _resolve_candidate_target(
    runtime_root: Path,
    target_version: str,
    *,
    current_runtime: Path | None,
    protected: Iterable[Path],
) -> tuple[str, list[tuple[str, str, str]]]:
    """Name the flavored candidate directory for a provider switch or repair.

    The plain name is used whenever its directory is free. A directory the
    active pointer names (or dangles at) cannot be rebuilt in place, and a
    candidate a pending transition still names must not be torn down under
    it, so those take the shortest free ``.r<n>`` suffix. Anything else found
    there is an abandoned attempt (an interrupted or failed install) and is
    removed first, so the build lands under the plain name and the deepest
    installed file stays inside the classic Windows path limit. Returns the
    version string and ``(level, label, detail)`` notes for the operator.
    """
    from daecore.daemon import update

    def _same(a: Path, b: Path) -> bool:
        try:
            return a.resolve(strict=False) == b.resolve(strict=False)
        except OSError:
            return a == b

    notes: list[tuple[str, str, str]] = []
    target_dir = runtime_root / f'daecore-{target_version}'
    occupied = current_runtime is not None and _same(target_dir, current_runtime)
    if not occupied and target_dir.exists():
        if any(_same(target_dir, item) for item in protected):
            occupied = True
        elif update.remove_runtime_tree(target_dir):
            notes.append((
                'info', 'runtime staging',
                f'removed the abandoned candidate {target_dir.name}',
            ))
        else:
            occupied = True
            notes.append((
                'warn', 'runtime staging',
                f'{target_dir.name} could not be removed; staging beside it',
            ))
    if not occupied:
        return target_version, notes
    ordinal = 1
    while (runtime_root / f'daecore-{target_version}.r{ordinal}').exists():
        ordinal += 1
    return f'{target_version}.r{ordinal}', notes


def cmd_update(args) -> int:
    """Run a managed update, using a lifecycle rail for mutating convergence."""
    from daecore.cli import exit_codes
    from daecore.daemon import activation, update

    rail = None
    preflight = ExitStack()
    # An explicit update has one authority window, including currency reads
    # and the no-op convergence path. Acquiring later would let a peer update
    # change runtime/profile/host state between planning and activation. This
    # is never a background poll: passive release awareness uses its own short
    # read-compare-write lock and cannot enter this command.
    update_lock = update.acquire_update_lock(activation.update_lock_path())
    if update_lock is None:
        term.step(
            'fail',
            'another daecore update is already in flight',
            detail='wait for it to finish, then re-run `daecore update`',
            stream=sys.stderr,
        )
        return exit_codes.FAILED

    def _activate_flow():
        nonlocal rail
        if rail is None:
            preflight.close()
            rail = term.lifecycle('Update Daecore', stream=sys.stdout)
            rail.__enter__()
        return rail

    try:
        if sys.stdout.isatty():
            checking = preflight.enter_context(term.ChildFlow(stream=sys.stdout))
            checking.stage('preflight', 'Checking installed runtime and update requirements')
        from daecore.daemon.update_transaction import recover_pending

        recovered = recover_pending(update_lock=update_lock)
        if recovered is not None and recovered.status not in {'committed', 'failed-restored'}:
            term.step('fail', 'update recovery', detail=recovered.detail, stream=sys.stderr)
            return exit_codes.FAILED
        with ExitStack() as build_resources:
            rc = _cmd_update(
                args, activate_flow=_activate_flow, update_lock=update_lock,
                build_resources=build_resources,
            )
        if rail is not None and not rail.finished:
            rail.finish(
                'complete' if rc == exit_codes.OK else 'failed',
                detail=(
                    'update finished without a final check'
                    if rc == exit_codes.OK
                    else 'update stopped before it finished; see the error above'
                ),
            )
        return rc
    finally:
        try:
            preflight.close()
            if rail is not None:
                rail.__exit__(*sys.exc_info())
        finally:
            update_lock.release()


def _cmd_update(args, *, activate_flow=None, update_lock, build_resources: ExitStack) -> int:
    """Explicitly update Daecore side-by-side, then converge host templates.

    Side-by-side, never in place: the update runs FROM the current
    runtime and provisions a fresh ``~/.daecore/runtime/daecore-<version>/``
    without touching a single file in the running one, so there is no busy-exe
    lock to dodge and no detached handoff on any platform. The first update
    from a pipx-only install provisions the side-by-side runtime root; every
    later update installs beside the active runtime and flips.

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
    except ValueError as exc:
        term.step(
            'fail',
            'update source could not be resolved',
            detail=str(exc),
            stream=sys.stderr,
        )
        term.fix_hint('daecore update --help', stream=sys.stderr)
        term.summary('update request refused', ok=False, stream=sys.stderr)
        return exit_codes.USAGE

    from daecore.daemon import runtime, update

    current_rt = runtime.current_target()
    adopting_runtime = current_rt is None and _is_pipx_venv(plan.venv_root)
    # The pre-update executable: the active runtime's, or (first adoption) this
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
    from daecore.daemon import activation
    from daecore.inference import profile as execution_profile
    from daecore.inference.accelerator import (
        runtime_install_plan,
        verify_runtime_provider,
    )

    # Converge any transition a previous update crashed inside before
    # reasoning about currency: an uncommitted transition restores its exact
    # predecessor, so every later read describes a coherent pair. A journal a
    # live process owns is a concurrent transition, not damage.
    try:
        stale_journal = activation.read_transition_journal()
    except activation.ActivationError as exc:
        term.step(
            'fail',
            'runtime transition recovery failed',
            detail=(
                f'{exc}; no new transition was started. Preserve the journal '
                'and run `daecore doctor` before retrying the update'
            ),
            stream=sys.stderr,
        )
        return exit_codes.FAILED
    if stale_journal is not None:
        try:
            recovered_transition = activation.recover_incomplete_transition(
                update_lock_held=True,
            )
        except Exception as exc:  # noqa: BLE001 - render every recovery failure
            term.step(
                'fail',
                'runtime transition recovery failed',
                detail=(
                    f'{exc}; no new transition was started. Preserve the '
                    'journal and run `daecore doctor` before retrying the '
                    'update'
                ),
                stream=sys.stderr,
            )
            return exit_codes.FAILED
        if recovered_transition:
            term.step(
                'info',
                'runtime transition recovery',
                detail=(
                    f'{recovered_transition}; the previous runtime and '
                    'profile record are authoritative'
                ),
                stream=sys.stdout,
            )

    profile_view = execution_profile.load_state()
    profile_record = profile_view.record
    profile_suspect = execution_profile.effective_suspect(execution_profile.active_profile()) is not None
    profile_activation_unproven = (
        profile_record is None
        or profile_record.verification.get('result') != 'pass'
        or profile_record.acceleration_unfinished is not None
        or profile_suspect
    )
    try:
        (
            target_profile, requested_mode, requested_source, _,
        ) = execution_profile.select_update_target(accelerator, profile_record, pre_python)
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
    # state drift the candidate transaction converges under its own fence.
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
        profile_suspect=profile_suspect,
    )
    # This is a read-only currency probe. The candidate's own planner repairs
    # missing execution stamps or changed embedding identity under its fence.
    try:
        served_embedding = _index_embedding_identity()
    except _ConfigUnavailableError as exc:
        term.step(
            'fail',
            'configuration could not be loaded',
            detail=(
                f'{exc}; the update cannot prove embedding compatibility for '
                'the served index. Candidate convergence needs the same '
                'configuration. Fix the configuration '
                '(`daecore doctor`), then re-run `daecore update`'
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
        seed_drift = runtime.detect_seed_drift()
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

    # The stable relay copy and the pipx launcher must follow the active
    # runtime; custody reports which of them fell behind. An owned artifact
    # the runtime cannot vouch for is attempted too, so its publication fails
    # in the receipt instead of the update reporting success around it.
    launcher_pending = False
    relay_pending = False
    if current_rt is not None:
        artifacts = runtime.artifact_currency(current_rt)
        pending_artifacts = {*artifacts.stale, *artifacts.unassessable}
        launcher_pending = 'launcher' in pending_artifacts
        relay_pending = 'relay' in pending_artifacts

    templates_stale = False
    reconcile_pending = False
    try:
        intent_pending = _assurance_intent_reconciliation_pending()
    except (OSError, ValueError, RuntimeError):
        intent_pending = True
    reconcile_rules: list[_ReconcileAction] | None = []
    pre_installed_version = _installed_version(pre_venv)
    if code_current:
        templates_stale = not _templates_current(daecore_exe_pre)
        reconcile_rules = _remaining_reconcile_rules(
            daecore_exe_pre,
            reconcile_cwd,
            expected_version=pre_installed_version,
        )
        reconcile_pending = reconcile_rules is None or bool(reconcile_rules)

    if (
        code_current
        and not templates_stale
        and not reconcile_pending
        and not accelerator_pending
        and not runtime_repair_pending
        and not launcher_pending
        and not relay_pending
        and not intent_pending
        and not profile_state_pending
        and not embedding_execution_change
    ):
        term.summary('Daecore is already up to date', stream=sys.stdout)
        if sys.stdout.isatty():
            term.brand_banner(version=pre_installed_version, stream=sys.stdout)
        return exit_codes.OK

    if activate_flow is not None:
        flow = activate_flow()
        mode = 'source tree' if os.path.isdir(plan.install_spec) else 'published package'
        if not code_current:
            convergence_detail = 'code update required'
        elif runtime_repair_pending:
            convergence_detail = f'installed files need repair · {runtime_repair_detail}'
        elif accelerator_pending:
            convergence_detail = 'hardware support needs updating'
        else:
            convergence_detail = 'agent connections or stored data need updating'
        flow.stage(
            'resolved',
            'Checking the update source',
            detail=f'{mode} · {plan.install_spec}',
        )
        flow.stage(
            'preflight',
            'Checking what needs to change',
            detail=convergence_detail,
        )
        if not getattr(args, 'source', None) and os.path.isdir(plan.install_spec):
            term.step(
                'info',
                'using recorded source',
                detail=plan.install_spec,
                stream=sys.stdout,
            )

    if (code_current and not accelerator_pending and not runtime_repair_pending
            and not profile_state_pending and not embedding_execution_change):
        # Nothing to install. Converge every remaining owned surface through
        # the active runtime; a run with nothing pending stays a one-line no-op.
        setup_rc = 0
        launcher_error: str | None = None
        if templates_stale:
            if flow is not None:
                flow.stage(
                    'apply',
                    'Updating agent connections',
                    detail='installed connection files need an update',
                )
            setup_rc = _refresh_host_configs(daecore_exe_pre)
            if setup_rc != 0:
                term.step(
                    'fail',
                    'agent connection update',
                    detail=f'setup exited with code {setup_rc}',
                    stream=sys.stdout,
                )
                term.fix_hint(
                    'daecore setup --refresh-templates --yes --force',
                    stream=sys.stdout,
                )
        relay_error: str | None = None
        if relay_pending and current_rt is not None:
            try:
                runtime.publish_relay(current_rt)
            except RuntimeError as exc:
                relay_error = str(exc)
                term.step(
                    'fail', 'MCP relay update', detail=relay_error,
                    stream=sys.stderr,
                )
        if launcher_pending and current_rt is not None:
            try:
                runtime.publish_seed_launcher(current_rt)
            except RuntimeError as exc:
                launcher_error = str(exc)
                term.step(
                    'fail', 'Daecore command update', detail=launcher_error,
                    stream=sys.stderr,
                )
        migration_error: str | None = None
        if reconcile_pending:
            _ok, migration_error = _converge_data_migrations(
                daecore_exe_pre,
                reconcile_rules,
                expected_version=pre_installed_version,
                update_lock=update_lock,
                skip_models=bool(getattr(args, 'skip_models', False)),
                restart_daemon=not getattr(args, 'no_restart', False),
            )
            if migration_error is not None:
                term.step(
                    'fail', 'stored data update', detail=migration_error,
                    stream=sys.stderr,
                )
        intent_error = _reconcile_assurance_intents() if intent_pending else None
        if intent_error is not None:
            term.step(
                'fail',
                'health-check settings',
                detail=intent_error,
                stream=sys.stderr,
            )
        if (
            setup_rc != 0
            or relay_error is not None
            or launcher_error is not None
            or migration_error is not None
            or intent_error is not None
        ):
            detail = _unfinished_update_detail(
                host_rc=setup_rc,
                relay_error=relay_error,
                launcher_error=launcher_error,
                migration_error=migration_error,
                intent_error=intent_error,
            )
            if flow is None:
                term.summary(detail, ok=False, stream=sys.stdout)
            else:
                flow.finish('failed', detail=detail)
            return exit_codes.FAILED
        if flow is not None:
            flow.stage('verify', 'Checking the result', detail='all update steps finished')
            flow.finish('complete', detail='Daecore is updated')
            term.brand_banner(version=pre_installed_version, stream=sys.stdout)
        else:
            term.summary('Daecore is already up to date', ok=True, stream=sys.stdout)
        return exit_codes.OK

    if adopting_runtime:
        term.step(
            'info', 'preparing managed updates',
            detail='creating the versioned install directory', stream=sys.stdout,
        )

    # --- Resolve the target: build the wheel (--source) or PyPI latest. ---
    t_start = time.monotonic()
    if flow is not None:
        flow.stage(
            'preflight',
            'Preparing the update',
            detail='building the local source or selecting the newest stable release',
        )
    try:
        built = build_resources.enter_context(_build_source_wheels(plan.install_spec))
        if built is not None and source_tree_hash(plan.install_spec) != source_hash:
            raise RuntimeError('source files changed during the build; retry from a stable checkout')
    except RuntimeError as e:
        term.step(
            'fail', 'could not build the update',
            detail=f'{e}; the current version is unchanged', stream=sys.stderr,
        )
        return exit_codes.FAILED
    core: _CompiledCore | None = None
    if built is not None:
        artifacts, base_version, core = built
        candidate_version = base_version
        # A same-version rebuild of a local tree (changed source, unchanged
        # version) must still land in a fresh runtime dir rather than no-op on
        # the version match, so disambiguate the dir by a source-content hash.
        target_version = f'{base_version}+src{source_hash}' if source_hash else base_version
        pip_install = _runtime_pip_install(artifacts, core_identity=core.identity if core is not None else None)
    else:
        if published_target_version is None:
            term.step(
                'fail',
                'could not resolve a published update target',
                detail='the current version is unchanged',
                stream=sys.stderr,
            )
            return exit_codes.FAILED
        target_version = published_target_version
        candidate_version = published_target_version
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
        protected = [
            target
            for target in (
                activation.durable_pending_target(),
                _pending_update_target(),
            )
            if target is not None
        ]
        target_version, naming_notes = _resolve_candidate_target(
            runtime_root,
            target_version,
            current_runtime=current_rt,
            protected=protected,
        )
        for level, label, detail in naming_notes:
            term.step(level, label, detail=detail, stream=sys.stdout)
    display_target_version = _human_version(target_version) or target_version

    _stage(
        'apply',
        f'Installing Daecore {display_target_version}',
        'preparing and checking the new copy before switching',
    )

    def _notify(kind: str, label: str, detail: str | None = None) -> None:
        if kind == 'stage':
            _stage('apply', label, detail)
        elif kind == 'warn':
            term.step('warn', label, detail=detail, stream=sys.stdout)
        else:
            term.step('info', label, detail=detail, stream=sys.stdout)

    candidate_target = runtime_root / f'daecore-{target_version}'
    candidate_update_state = update.UpdateState(
        source_kind='local' if source_hash is not None else 'published',
        installed_version=candidate_version,
        runtime_target=str(candidate_target),
        source_path=plan.install_spec if source_hash is not None else None,
        source_hash=source_hash,
        source_revision=(
            update.committed_revision(plan.install_spec)
            if source_hash is not None else None
        ),
        checked_at=time.time(),
    )
    remains_disabled = _installation_fenced_for_update()
    request = activation.UpdateActivationRequest(
        target_version=target_version,
        candidate_version=candidate_version,
        requirement_version=requirement_version,
        runtime_root=runtime_root,
        requested_mode=requested_mode,
        requested_source=requested_source,
        skip_models=bool(getattr(args, 'skip_models', False)),
        restart_daemon=(
            not getattr(args, 'no_restart', False)
            and not remains_disabled
        ),
        predecessor_exe=daecore_exe_pre,
        new_update_state=update.update_state_payload(candidate_update_state),
        pip_install=pip_install,
        explicit_accelerator=bool(accelerator),
    )
    outcome = activation.run_update_transition(
        request,
        notify=_notify,
        update_lock=update_lock,
    )
    if (
        core is not None and core.built is not None and outcome.target_dir is not None
        and outcome.status in ('committed', 'committed-incomplete')
        and _installed_core_identity(outcome.target_dir) == core.identity
    ):
        # Only now has a runtime carrying this core been validated and selected.
        # The runtime's own record says so, whether this run installed it, a
        # retry adopted it, or a recovered transition selected it.
        failure = _store_core_wheel(core.identity, core.built)
        if failure is not None:
            term.step('warn', 'compiled core not kept for reuse', detail=failure, stream=sys.stdout)

    if outcome.status == 'refused-maintenance':
        payload = outcome.maintenance_payload or {
            'operation': 'update',
            'reason': outcome.detail,
        }
        with term.suspend_live_output(stream=sys.stderr):
            data.emit(json.dumps(
                maintenance_refusal(**payload), sort_keys=True,
            ), stream=sys.stderr)
        if flow is not None:
            flow.finish('failed', detail='another maintenance operation is active')
        return exit_codes.FAILED
    if outcome.status in ('refused-state', 'refused-downgrade'):
        for note in outcome.notes:
            term.step('warn', 'cleanup', detail=note, stream=sys.stderr)
        term.step(
            'fail',
            'could not switch to the new version'
            if outcome.status == 'refused-state'
            else 'older version refused',
            detail=outcome.detail,
            stream=sys.stderr,
        )
        if flow is not None:
            flow.finish(
                'failed',
                detail=(
                    'the new version is older than the running version'
                    if outcome.status == 'refused-downgrade'
                    else 'the new version could not be selected safely'
                ),
            )
        return exit_codes.FAILED
    if outcome.status == 'committed-incomplete':
        term.step('fail', 'new version selected; update completion needs a retry', detail=outcome.detail, stream=sys.stderr)
        term.fix_hint('daecore update', stream=sys.stderr)
        if flow is not None:
            flow.finish('failed', detail='stored data is committed; startup or cleanup remains incomplete')
        return exit_codes.FAILED
    if outcome.status == 'failed':
        for note in outcome.notes:
            term.step('warn', 'cleanup', detail=note, stream=sys.stderr)
        term.step(
            'fail',
            'could not switch to the new version',
            detail=outcome.detail,
            stream=sys.stderr,
        )
        if flow is not None:
            flow.finish('failed', detail='the new version could not be installed safely')
        return exit_codes.FAILED
    if outcome.status == 'restoration-failed':
        # A failed restoration is never an ordinary update failure: the
        # transition journal still holds the exact predecessor, and the next
        # update resumes recovery rather than starting fresh.
        for note in outcome.notes:
            term.step('warn', 'recovery', detail=note, stream=sys.stderr)
        term.step(
            'fail',
            'update failed and the previous version was not fully restored',
            detail=outcome.detail,
            stream=sys.stderr,
        )
        term.fix_hint('daecore update', stream=sys.stderr)
        term.fix_hint('daecore doctor', stream=sys.stderr)
        if flow is not None:
            flow.finish(
                'failed',
                detail=(
                    'recovery is incomplete; the recovery record was kept'
                ),
            )
        return exit_codes.FAILED
    if outcome.status == 'failed-restored':
        for note in outcome.notes:
            term.step('warn', 'recovery', detail=note, stream=sys.stdout)
        term.step(
            'fail',
            'update failed; the previous version was restored',
            detail=outcome.detail,
            stream=sys.stderr,
        )
        if flow is not None:
            flow.finish('failed', detail='the previous version is running again')
        return exit_codes.FAILED
    if outcome.status != 'committed':
        term.step(
            'fail',
            'runtime activation returned an unrecognized outcome',
            detail=f'status {outcome.status!r}; the update did not converge',
            stream=sys.stderr,
        )
        if flow is not None:
            flow.finish('failed', detail='the updater returned an unknown result')
        return exit_codes.FAILED
    new_venv = outcome.target_dir
    assert new_venv is not None
    new_exe = str(_exe(new_venv, 'daecore'))
    if outcome.reused_existing:
        term.step(
            'info',
            'runtime target',
            detail=f'adopted existing daecore-{display_target_version}',
            stream=sys.stdout,
        )

    # --- Post-commit convergence. The pair is committed and verified; these
    # steps make the rest of the installation current. A failure here is an
    # update failure, but it never rolls the committed pair back — a defect
    # after commit is corrected forward.
    state_error: str | None = None
    _stage('apply', 'Updating agent connections', 'using the new Daecore version')
    host_rc = _refresh_host_configs(new_exe)
    if host_rc != 0:
        term.step(
            'fail',
            'agent connection update',
            detail=f'setup exited with code {host_rc}',
            stream=sys.stdout,
        )
        term.fix_hint(
            'daecore setup --refresh-templates --yes --force',
            stream=sys.stdout,
        )

    _stage('apply', 'Updating the Daecore command', 'keeping the stable command current')
    launcher_error: str | None = None
    try:
        runtime.publish_seed_launcher(new_venv)
    except RuntimeError as exc:
        launcher_error = str(exc)
    if launcher_error is not None:
        term.step(
            'fail', 'Daecore command update', detail=launcher_error,
            stream=sys.stderr,
        )

    new_installed_version = _installed_version(new_venv)
    # The candidate verified data under its exclusive fence. New accepted
    # writes may accrue migration debt after reopening; that is not evidence
    # that the already-decided update failed and must not trigger a replay.
    migration_error = None

    intent_error = _reconcile_assurance_intents()
    if intent_error is not None:
        term.step(
            'fail',
            'health-check settings',
            detail=intent_error,
            stream=sys.stderr,
        )

    # Provenance is part of the journaled commit. Read it back here rather than
    # publishing a second, non-transactional receipt after the commit point.
    _stage('apply', 'Checking the installed version', 'reading back the update record')
    version_after = new_installed_version
    current_after = runtime.current_target()
    if version_after is None or current_after is None:
        state_error = 'the promoted runtime identity could not be read'
    else:
        try:
            state = update.read_update_state()
        except (OSError, update.UpdateStateError, ValueError) as exc:
            state_error = str(exc)
        else:
            expected_state = update.update_state_from_payload(
                request.new_update_state,
            )
            if (
                state is None
                or not update.same_update_provenance(state, expected_state)
                or Path(state.runtime_target).resolve() != current_after.resolve()
                or version_after != state.installed_version
            ):
                state_error = (
                    'the committed update receipt does not match the active runtime'
                )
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

    total = term._fmt_secs(time.monotonic() - t_start)
    _stage(
        'verify',
        'Finishing the update',
        f'version {version_after or "unknown"}',
    )
    # Content-addressed source identity stays in the update-state receipt
    # and runtime directory; normal CLI copy shows the package version.
    display_version = display_target_version if source_hash else version_after
    _update_receipt(
        plan.current_version, display_version, total,
        host_rc=host_rc,
        restarted=outcome.daemon_restarted, ok=(final_rc == exit_codes.OK),
        release_notes_url=update.CHANGELOG_URL if source_hash is None else None,
        connected=flow is not None,
        remains_disabled=remains_disabled,
    )
    if flow is not None:
        complete_detail = (
            f'used existing daecore-{display_target_version}; Daecore is updated'
            if outcome.reused_existing
            else 'Daecore is updated'
        )
        failure_detail = _unfinished_update_detail(
            host_rc=host_rc,
            launcher_error=launcher_error,
            migration_error=migration_error,
            intent_error=intent_error,
            state_error=state_error,
        )
        flow.finish(
            'complete' if final_rc == exit_codes.OK else 'failed',
            detail=complete_detail if final_rc == exit_codes.OK else failure_detail,
        )
    if final_rc == exit_codes.OK:
        term.brand_banner(version=display_version, stream=sys.stdout)
    return final_rc


__all__ = [
    'UpdatePlan', 'build_plan', 'cmd_update', 'resolve_source', 'source_tree_hash',
]
