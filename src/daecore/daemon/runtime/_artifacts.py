"""Custody of the two artifacts that must follow the selected runtime.

The runtime pointer selects one managed runtime. Two files outside that
runtime have to agree with the selection or hosts silently run old code: the
stable relay copy at ``daecore.paths.relay_script_path`` (``<home>/relay/
mcp_relay.py``), which every host MCP configuration launches with a non-venv
interpreter, and the tool seed's ``_daecore_entry.py``, the stdlib handoff the
console wrapper runs before redirecting into the selected runtime.

A managed runtime's artifacts are located from its root by path arithmetic,
never by import: the publishing process may still have an older runtime's
modules loaded, so importing the relay could resolve to the wrong copy, and
the generated relay must stay import-free of ``daecore`` regardless of who
copies it. The relay hosts must launch is the one of the runtime the pointer
selects, because that is the daemon they will reach
(:func:`selected_relay_source`); only an installation with no selection yet
publishes the relay this process runs. One resolution rule per runtime root
(:func:`relay_source`), one failure rule (custody raises
:class:`RuntimeCustodyError`; a caller that must not raise turns it into its
own refusal), one publisher that writes only the bytes it verified, and one
read-only currency report (:func:`artifact_currency`) serve update,
activation, setup, and Doctor alike.
"""
from __future__ import annotations

import ast
import hashlib
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from daecore import file_probe
from daecore._atomic_file import atomic_copy_file, publish_bytes
from daecore.daemon._version_util import parse_version_tuple
from daecore.operation_files import PreimageChanged
from daecore.paths import relay_script_path
from daecore.relay_support.environment import handoff_value


class RuntimeCustodyError(RuntimeError):
    """A runtime artifact could not be resolved, published, or verified."""


SEED_ENV_VAR = 'DAECORE_SEED_VENV'
"""Set by the pipx entry stub when it re-execs into the active runtime: the
absolute path of the seed venv the invocation came through.

The redirect otherwise hides external package-manager updates forever: after
a `pipx upgrade`/`pipx install --force` the seed carries new code but
`runtime/current` still names the old runtime, every invocation lands in the
old code, and fingerprint detection runs THERE — where the stored
fingerprints match its own package, so nothing reads as drifted. Carrying
the seed identity across the redirect lets the running runtime compare
versions and report the drift; convergence stays on the managed path
(`daecore update` installs side-by-side and flips as usual)."""


# === Resolution ===============================================================


def _site_package_dirs(root: Path) -> list[Path]:
    """Installed-package directories a venv root may carry.

    Windows venvs use ``Lib/site-packages``; POSIX venvs ``lib/pythonX.Y/
    site-packages`` and, on some distributions, ``lib64``.
    """
    candidates = [root / 'Lib' / 'site-packages']
    try:
        for base in ('lib', 'lib64'):
            candidates.extend(
                path / 'site-packages'
                for path in sorted(file_probe.path_glob(root / base, 'python*'))
                if file_probe.path_is_dir(path)
            )
    except OSError:
        pass
    return candidates


def _artifact_inputs(root: Path, relative: str) -> tuple[Path, ...]:
    """Files and discovery directories whose changes can select new bytes.

    Watching just the selected file misses a newly completed Python layout
    or an earlier candidate appearing. Directory signatures cover new layout
    names; candidate paths cover files created inside existing directories.
    """
    inputs = [root, root / 'lib', root / 'lib64']
    for site in _site_package_dirs(root):
        inputs.extend((site.parent, site, site / relative))
    return tuple(dict.fromkeys(inputs))


def relay_source(root: Path) -> Path:
    """Locate ``daecore/relay.py`` inside a managed runtime root by path.

    A managed runtime is a virtual environment; its relay sits under
    site-packages. Raises :class:`RuntimeCustodyError` when the root holds no
    relay, so a publication can never fall back to whatever relay this process
    happens to have imported.
    """
    for site in _site_package_dirs(root):
        candidate = site / 'daecore' / 'relay.py'
        if file_probe.path_is_file(candidate):
            return candidate
    raise RuntimeCustodyError(
        f'the runtime at {root} does not contain daecore/relay.py'
    )


def running_relay_source() -> Path:
    """The relay module of the ``daecore`` package this process imported.

    Located beside the imported package by the rule the Windows broker launches
    (``relay_support.spawn_broker.relay_artifact_path``), so every installation
    layout the interpreter can import from is covered without a layout rule.
    Raises when the package carries no relay module.
    """
    from daecore.relay_support import spawn_broker

    source = spawn_broker.relay_artifact_path()
    if not file_probe.path_is_file(source):
        raise RuntimeCustodyError(
            f'the running daecore package at {source.parent} has no relay module'
        )
    return source


def selected_relay_source() -> Path:
    """The relay hosts must launch: the selected runtime's, else this process's.

    The shared selection may recover from a broken current pointer. The stable
    relay must carry that selected runtime's wire contract, whichever package
    happens to run setup. Only an installation without managed evidence uses
    the running package. A refused selection never publishes another relay.
    """
    from daecore.paths import home
    from daecore.relay_support.runtime_selection import DaemonRuntimeError, select_runtime

    try:
        target = select_runtime(home()).require_target()
    except DaemonRuntimeError as exc:
        raise RuntimeCustodyError(str(exc)) from exc
    if target is not None:
        return relay_source(target)
    return running_relay_source()


# === Stable relay copy ========================================================


def _require_publication_authority() -> None:
    """Custody publishes host-facing artifacts only under host-integration authority."""
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect

    require_operation_authority(Authority.HOST_INTEGRATION, Effect.MUTATE)


_ANY_DESTINATION = object()
"""Sentinel: the publication does not care what the stable path holds."""


def _publish_relay(
    source: Path,
    *,
    approved_sha256: str | None = None,
    expected_destination_sha256: object = _ANY_DESTINATION,
) -> Path:
    """Read ``source`` once, verify it, and atomically publish those bytes.

    ``approved_sha256`` pins the publication to bytes a plan already approved:
    a source that changed in between is refused, never published.
    ``expected_destination_sha256`` pins it to the stable copy the plan saw
    (``None`` for no copy), refusing to overwrite a copy another writer
    published meanwhile; the comparison happens at the replace itself, after
    the new bytes are staged. Callers hold publication authority before
    resolving ``source``.
    """
    try:
        payload = source.read_bytes()
    except OSError as exc:
        raise RuntimeCustodyError(f'the runtime relay is unreadable: {exc}') from exc
    if approved_sha256 is not None and hashlib.sha256(payload).hexdigest() != approved_sha256:
        raise RuntimeCustodyError(
            f'the relay at {source} changed after the approved plan froze it'
        )
    dest = relay_script_path()
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise RuntimeCustodyError(
            f'cannot prepare the stable relay destination: {exc}'
        ) from exc
    try:
        if expected_destination_sha256 is _ANY_DESTINATION:
            published = publish_bytes(dest, payload)
        elif expected_destination_sha256 is None:
            published = publish_bytes(dest, payload, overwrite=False)
        else:
            published = publish_bytes(dest, payload, replaces=expected_destination_sha256)
    except PreimageChanged:
        published = False
    except OSError as exc:
        raise RuntimeCustodyError(
            f'could not atomically publish the stable relay to {dest}: {exc}'
        ) from exc
    if not published:
        raise RuntimeCustodyError(
            f'the stable relay copy at {dest} changed after the plan was approved'
        )
    return dest


def publish_relay(root: Path) -> Path:
    """Publish the runtime root's relay to the stable path hosts launch.

    Requires ``Authority.HOST_INTEGRATION`` / ``Effect.MUTATE`` before anything
    is read. The update transaction publishes it immediately before every
    runtime flip, so a relay-code change ships with the daemon the pointer is
    about to select; a rolled-back update republishes the predecessor's relay
    the same way; ``daecore update`` republishes the selected runtime's relay
    when the copy fell behind.

    The write is atomic (:func:`daecore._atomic_file.publish_bytes`): a
    host reading the stable path mid-publication sees the previous file or the
    new one, never a partial one, and a failed publication leaves the previous
    copy serving. Raises :class:`RuntimeCustodyError` when the root has no
    relay or the write fails; the runtime pointer is never touched here.
    """
    _require_publication_authority()
    return _publish_relay(relay_source(root))


def publish_selected_relay(
    *,
    approved_sha256: str,
    expected_destination_sha256: str | None,
) -> Path:
    """Publish :func:`selected_relay_source` only if the plan still holds.

    Setup freezes the relay bytes in the plan the operator approves, then
    publishes through this call: the source is read once, its digest compared
    with ``approved_sha256``, and exactly that buffer written, so a relay that
    changed between approval and publication is refused instead of reaching
    every host. ``expected_destination_sha256`` is the digest of the stable
    copy the plan saw (``None`` when it saw none): a copy that another writer
    published meanwhile is refused too, never silently overwritten. Authority
    and atomicity are those of :func:`publish_relay`.
    """
    _require_publication_authority()
    return _publish_relay(
        selected_relay_source(),
        approved_sha256=approved_sha256,
        expected_destination_sha256=expected_destination_sha256,
    )


# === Seed launcher ============================================================


@dataclass(frozen=True)
class SeedDrift:
    """The tool seed carries a NEWER base version than the active runtime.

    Only the newer direction is drift: an external install put code in the
    seed that the pointer redirect hides. The seed being OLDER is the
    designed steady state of side-by-side updates — the managed updater
    flips ``runtime/current`` and never touches the seed venv, so after the
    first update the seed trails the runtime for the install's lifetime.
    Reporting that would WARN forever with a "fix" that cannot converge it.
    """

    seed_version: str
    active_version: str


@dataclass(frozen=True)
class SeedLauncherStatus:
    """Read-only status of the stable console handoff owned by pipx."""

    launcher_executable: Path | None
    seed_venv: Path | None
    entry_path: Path | None
    protocol_version: int | None
    expected_protocol: int
    wrapper_current: bool
    current: bool
    detail: str


def _entry_protocol(path: Path) -> int | None:
    """Read the launcher's integer protocol without executing seed code."""
    try:
        tree = ast.parse(path.read_text(encoding='utf-8'))
    except (OSError, SyntaxError, UnicodeError):
        return None
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if (
            isinstance(target, ast.Name)
            and target.id == 'LAUNCHER_PROTOCOL_VERSION'
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, int)
            and not isinstance(node.value.value, bool)
            and node.value.value > 0
        ):
            return node.value.value
    return None


def _entry_module_path(venv: Path, *, require_existing: bool) -> Path | None:
    candidates = _site_package_dirs(venv)
    for site in candidates:
        candidate = site / '_daecore_entry.py'
        if file_probe.path_is_file(candidate):
            return candidate
    if not require_existing:
        for site in candidates:
            if file_probe.path_is_dir(site):
                return site / '_daecore_entry.py'
    return None


def _launcher_seed_venv(launcher: Path) -> tuple[Path | None, bool, str]:
    """Resolve a console wrapper's interpreter and owner from its bytes.

    Distlib's Windows launcher stores the shebang immediately before its zip
    payload; POSIX console scripts put the same shebang on line one. Anchor the
    Windows marker to the zip header instead of searching from the end: arbitrary
    zip metadata may contain the two bytes ``#!``.
    """
    try:
        payload = launcher.read_bytes()
    except OSError as exc:
        return None, False, f'launcher is unreadable: {exc}'
    wrapper_current = b'_daecore_entry' in payload
    if os.name == 'nt' and payload.startswith(b'MZ'):
        # uv stores its interpreter in a PE resource, not a distlib shebang.
        # LOAD_LIBRARY_AS_DATAFILE reads resources without executing the binary.
        import pywintypes
        import win32api
        import win32con

        module = None
        try:
            module = win32api.LoadLibraryEx(str(launcher), 0, win32con.LOAD_LIBRARY_AS_DATAFILE)
            kind = win32api.LoadResource(module, 10, 'UV_TRAMPOLINE_KIND')
            raw = win32api.LoadResource(module, 10, 'UV_PYTHON_PATH')
            if kind != b'\x01':
                return None, False, 'uv launcher is not a console script'
            python = Path(raw.decode('utf-8'))
            if not python.is_absolute():
                python = launcher.parent / python
            return python.resolve().parent.parent, wrapper_current, 'uv launcher interpreter resolved'
        except pywintypes.error:
            pass  # distlib launchers have no uv resources; inspect their shebang below.
        except (UnicodeError, ValueError, OSError):
            return None, False, 'uv launcher interpreter is malformed'
        finally:
            if module is not None:
                win32api.FreeLibrary(module)
    if payload.startswith(b'#!/bin/sh\n'):
        # Distlib uses this exact trampoline for spaces and long shebangs.
        lines = payload.splitlines()
        prefix, suffix = b"'''exec' ", b' "$0" "$@"'
        if (len(lines) < 3 or lines[2] != b"' '''"
                or not lines[1].startswith(prefix) or not lines[1].endswith(suffix)):
            return None, wrapper_current, 'launcher interpreter trampoline is malformed'
        try:
            command = shlex.split(lines[1][len(prefix):-len(suffix)].decode('utf-8'))
        except (UnicodeDecodeError, ValueError):
            return None, wrapper_current, 'launcher interpreter trampoline is malformed'
        if not command:
            return None, wrapper_current, 'launcher interpreter path is empty'
        return Path(command[0]).parent.parent, wrapper_current, 'launcher interpreter resolved'
    if payload.startswith(b'#!'):
        marker = 0
        end = payload.find(b'\n', marker)
    else:
        zip_header = payload.find(b'PK\x03\x04')
        marker = payload.rfind(b'#!', 0, zip_header) if zip_header >= 0 else -1
        end = payload.find(b'\n', marker) if marker >= 0 else -1
        # Windows distlib can append CRLF to a shebang already ending in LF.
        # Accept its extra line ending, but no intervening script or metadata.
        if end < 0 or end >= zip_header or payload[end + 1:zip_header] not in (b'', b'\r\n'):
            marker = -1
    if marker < 0:
        return None, wrapper_current, 'launcher interpreter marker is missing'
    if end < 0:
        return None, wrapper_current, 'launcher interpreter marker is incomplete'
    try:
        raw_python = payload[marker + 2:end].decode('utf-8').strip().strip('"')
    except UnicodeDecodeError:
        return None, wrapper_current, 'launcher interpreter marker is not UTF-8'
    if not raw_python:
        return None, wrapper_current, 'launcher interpreter path is empty'
    python = Path(raw_python)
    return python.parent.parent, wrapper_current, 'launcher interpreter resolved'


def _expected_launcher_protocol() -> int:
    import _daecore_entry

    value = getattr(_daecore_entry, 'LAUNCHER_PROTOCOL_VERSION', None)
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise RuntimeCustodyError(
            'the active runtime does not publish a launcher protocol'
        )
    return value


def recorded_seed_venv(environ=None) -> Path | None:
    """Resolve a seed hint against its installer, wrapper and this runtime.

    A directory alone is not provenance. Direct seed runs use their own venv;
    redirected runs must execute an intact runtime belonging to this home.
    """
    from _daecore_entry import seed_manager
    from daecore.paths import home
    from daecore.relay_support.runtime_selection import runtime_target_problem

    running = Path(sys.executable).absolute().parent.parent
    raw = (handoff_value(SEED_ENV_VAR) if environ is None else environ.get(SEED_ENV_VAR)) or ''
    raw = raw.strip()
    candidates = [Path(raw), running] if raw else [running]
    for candidate in candidates:
        try:
            if not candidate.is_absolute():
                continue
            candidate = candidate.resolve()
            if seed_manager(candidate) is None:
                continue
            if running.resolve() != candidate:
                launcher = candidate / ('Scripts/daecore.exe' if os.name == 'nt' else 'bin/daecore')
                owner, _current, _detail = _launcher_seed_venv(launcher)
                if owner is None or owner.resolve() != candidate:
                    continue
                if runtime_target_problem(running, home() / 'runtime') is not None:
                    continue
            return candidate
        except (OSError, ValueError, TypeError, KeyError, RecursionError, RuntimeError):
            continue
    return None


def seed_launcher_from_path(launcher: Path) -> Path | None:
    """Resolve a PATH command to its installer's stable in-environment script."""
    from _daecore_entry import seed_manager

    owner, current, _detail = _launcher_seed_venv(launcher)
    if owner is None or not current or seed_manager(owner) is None:
        return None
    script = owner / ('Scripts/daecore.exe' if os.name == 'nt' else 'bin/daecore')
    return script if file_probe.path_is_file(script) else None


def launcher_conflict_hint() -> str | None:
    """Explain a PATH conflict during an explicit installer handover."""
    from daecore.relay_support.spawn_broker import find_executable

    seed = recorded_seed_venv()
    command = find_executable('daecore')
    if seed is None or command is None:
        return None
    selected = seed / ('Scripts/daecore.exe' if os.name == 'nt' else 'bin/daecore')
    resolved = seed_launcher_from_path(Path(command)) or Path(command)
    if resolved.resolve() == selected.resolve():
        return None
    return (f'This command uses {selected}, but PATH selects {command}. '
            'Use the chosen launcher explicitly and follow the installer-switching guide '
            'to resolve competing commands before relying on PATH. '
            'Keep the Daecore home; do not run `daecore uninstall` when switching installers.')


def uninstall_hint() -> str:
    """Name the owning installer before uninstall removes runtime evidence."""
    from _daecore_entry import seed_manager

    seed = recorded_seed_venv()
    manager = seed_manager(seed) if seed is not None else None
    if manager == 'uv':
        return 'Run `uv tool uninstall daecore` to remove the launcher environment.'
    if manager == 'pipx':
        return 'Run `pipx uninstall daecore` to remove the launcher environment.'
    return ('Remove the launcher with its original installer: '
            '`uv tool uninstall daecore` or `pipx uninstall daecore`.')


def _seed_launcher_executable(launcher_executable: str | Path | None) -> Path | None:
    """The console wrapper to inspect: an explicit one, else the recorded seed's."""
    if launcher_executable is not None:
        return Path(launcher_executable)
    if (seed := recorded_seed_venv()) is not None:
        return seed / ('Scripts/daecore.exe' if os.name == 'nt' else 'bin/daecore')
    return None


def inspect_seed_launcher(
    *,
    launcher_executable: str | Path | None = None,
    expected_protocol: int | None = None,
) -> SeedLauncherStatus:
    """Inspect the stable tool handoff without importing its Daecore package."""
    expected = expected_protocol or _expected_launcher_protocol()
    resolved = _seed_launcher_executable(launcher_executable)
    if resolved is None:
        return SeedLauncherStatus(
            None, None, None, None, expected, False, False,
            'this invocation did not come through a managed tool seed',
        )
    seed, wrapper_current, detail = _launcher_seed_venv(resolved)
    if launcher_executable is None and seed is not None:
        try:
            matches = seed.resolve() == resolved.parent.parent.resolve()
        except (OSError, ValueError, RuntimeError) as exc:
            return SeedLauncherStatus(
                resolved, None, None, None, expected, wrapper_current, False,
                f'launcher interpreter owner is unreadable: {exc}',
            )
        if not matches:
            return SeedLauncherStatus(
                resolved, None, None, None, expected, wrapper_current, False,
                'launcher interpreter does not belong to the recorded tool seed',
            )
    if seed is None:
        return SeedLauncherStatus(
            resolved, None, None, None, expected, wrapper_current, False, detail,
        )
    entry = _entry_module_path(seed, require_existing=True)
    protocol = _entry_protocol(entry) if entry is not None else None
    # A newer launcher stays current across a rollback, and an older one keeps
    # working until the next update refreshes it. Neither is ever refused.
    current = wrapper_current and protocol is not None and protocol >= expected
    if not wrapper_current:
        detail = 'console wrapper does not target _daecore_entry'
    elif entry is None:
        detail = f'launcher entry module is missing from {seed}'
    elif protocol is None:
        detail = f'launcher protocol is unreadable at {entry}'
    elif protocol < expected:
        detail = f'launcher protocol {protocol} is older than {expected}; the next update refreshes it'
    else:
        detail = f'launcher protocol {protocol} is current'
    return SeedLauncherStatus(
        resolved, seed, entry, protocol, expected, wrapper_current, current, detail,
    )


_RUN_LAUNCHER = (
    "import importlib.util, sys; "
    "spec = importlib.util.spec_from_file_location('_daecore_entry', sys.argv[1]); "
    "entry = importlib.util.module_from_spec(spec); "
    "sys.modules['_daecore_entry'] = entry; "
    "spec.loader.exec_module(entry); "
    "sys.argv = ['daecore', '--version']; "
    "entry.main()"
)


def check_launcher(source: Path, python: Path) -> None:
    """Compile and run a launcher on the Python it will live on, or refuse it.

    A launcher stays on whichever Python it was installed with, which can be older
    than any the release was tested on, so nothing else can vouch for it there.
    """
    from daecore.relay_support.environment import child_environment
    from daecore.subprocesses import no_window_kwargs

    try:
        done = subprocess.run(
            [str(python), '-I', '-B', '-c', _RUN_LAUNCHER, str(source)], capture_output=True, text=True,
            errors='replace', timeout=60, env=child_environment(), **no_window_kwargs(),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeCustodyError(f'the new launcher could not be tried on {python}: {exc}') from exc
    if done.returncode != 0:
        raise RuntimeCustodyError(
            f'the new launcher failed on {python}, so the old one stays: {done.stderr.strip()[-500:]}'
        )


def refresh_seed_launcher(
    target_runtime: Path,
    *,
    launcher_executable: str | Path | None = None,
) -> SeedLauncherStatus:
    """Atomically refresh only the tool handoff module from ``target_runtime``.

    The pipx environment deliberately remains a seed. Its package version and
    optional dependencies are not a second runtime contract; only the tiny
    stdlib entry module and generated console wrapper must stay compatible.
    Inspection is read-only; ``Authority.HOST_INTEGRATION`` / ``Effect.MUTATE``
    is required immediately before the copy, which only follows a run of the new
    module on the seed's own Python. A newer launcher stays where it is.
    """
    source = _entry_module_path(target_runtime, require_existing=True)
    if source is None:
        raise RuntimeCustodyError(
            f'the managed runtime at {target_runtime} has no _daecore_entry module'
        )
    expected = _entry_protocol(source)
    if expected is None:
        raise RuntimeCustodyError(f'the managed launcher module at {source} is invalid')
    before = inspect_seed_launcher(
        launcher_executable=launcher_executable,
        expected_protocol=expected,
    )
    if before.seed_venv is None:
        raise RuntimeCustodyError(before.detail)
    if not before.wrapper_current:
        raise RuntimeCustodyError(
            f'{before.detail}; the stable console wrapper does not target '
            '_daecore_entry — reinstall the tool launcher once'
        )
    if before.protocol_version is not None and before.protocol_version > expected:
        return before
    destination = _entry_module_path(before.seed_venv, require_existing=False)
    if destination is None:
        raise RuntimeCustodyError(
            f'could not locate site-packages in launcher seed {before.seed_venv}'
        )
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect
    from daecore.package_install import runtime_executable

    check_launcher(source, runtime_executable(before.seed_venv, 'python'))
    require_operation_authority(Authority.HOST_INTEGRATION, Effect.MUTATE)
    if not atomic_copy_file(source, destination):
        raise RuntimeCustodyError(
            f'could not atomically refresh launcher module {destination}'
        )
    after = inspect_seed_launcher(
        launcher_executable=before.launcher_executable,
        expected_protocol=expected,
    )
    if not after.current:
        raise RuntimeCustodyError(f'launcher verification failed: {after.detail}')
    return after


def publish_seed_launcher(target_runtime: Path) -> SeedLauncherStatus | None:
    """Refresh the tool handoff for ``target_runtime`` when this invocation has one.

    ``None`` when the process did not come through a managed tool seed: direct
    venv and source invocations have no handoff to maintain. Raises
    :class:`RuntimeCustodyError` when a seed exists but cannot be inspected or
    refreshed, so an update receipt can render the failed step.
    """
    if _seed_launcher_executable(None) is None:
        return None
    return refresh_seed_launcher(target_runtime)


def _base_version(version: str) -> str:
    """PEP 440 public part. A `+local` label (e.g. the `+src<hash>` a
    source-tree install stamps) names a variant of the SAME release, so it
    never counts as seed drift."""
    return version.split('+', 1)[0]


def _seed_dist_version(venv: Path) -> str | None:
    """Version of the daecore distribution installed in ``venv``, read from
    the ``daecore-<version>.dist-info`` directory name under site-packages.

    A pure filesystem probe: nothing is executed or imported from the
    foreign venv, so a newer (or broken) seed can never crash the running
    process. None when the venv or its dist-info cannot be found.
    """
    for site in _site_package_dirs(venv):
        try:
            infos = sorted(file_probe.path_glob(site, 'daecore-*.dist-info'))
        except OSError:
            continue
        for info in infos:
            version = info.name[len('daecore-'):-len('.dist-info')]
            if version:
                return version
    return None


def _active_version() -> str:
    """The running package's version."""
    from daecore import __version__
    return __version__


def detect_seed_drift(
    environ: dict | None = None,
    *,
    active_version: str | None = None,
) -> SeedDrift | None:
    """Detect a tool seed whose base version is NEWER than the running runtime.

    Returns None when the process was not redirected through the entry stub
    (``DAECORE_SEED_VENV`` unset — direct venv runs, the private
    ``python -m daecore.cli`` boundary, tests), when the seed version cannot
    be read or ordered, or when the seed is the same release or older.
    Public ``python -m daecore`` now uses the entry stub and carries the same
    seed evidence as the console script. Older-or-equal is not drift: the
    managed updater advances the runtime and never the seed, so the seed
    trailing the runtime is the permanent steady state after the first
    update — only a NEWER seed means an external install landed code the
    pointer redirect would otherwise hide forever. ``active_version``
    defaults to the running package's version.
    """
    raw = handoff_value(SEED_ENV_VAR) if environ is None else environ.get(SEED_ENV_VAR)
    if not raw or (seed := recorded_seed_venv(environ)) is None:
        return None
    seed_version = _seed_dist_version(seed)
    if not seed_version:
        return None
    active = active_version if active_version is not None else _active_version()
    if _base_version(seed_version) == _base_version(active):
        return None
    try:
        seed_newer = (
            parse_version_tuple(_base_version(seed_version))
            > parse_version_tuple(_base_version(active))
        )
    except Exception:  # noqa: BLE001 — unorderable versions cannot claim drift
        return None
    if not seed_newer:
        return None
    return SeedDrift(seed_version=seed_version, active_version=active)


# === Currency =================================================================


@dataclass(frozen=True)
class ArtifactState:
    """Whether one artifact outside the runtime agrees with the selected one.

    ``applicable`` is False when the artifact has no owner in this invocation
    (no tool seed for the launcher): nothing to publish, nothing to report.
    ``assessed`` is False when the artifact has an owner but the root carries
    nothing to compare it against (no relay module, no readable entry module):
    a publication from that root would fail, and the report says so instead
    of calling the artifact stale. ``current`` is True only when the artifact
    was assessed and matches; ``detail`` says why in every case.
    """

    applicable: bool
    current: bool
    detail: str
    assessed: bool = True


@dataclass(frozen=True)
class RuntimeArtifacts:
    """Read-only currency of the relay copy and the seed launcher for one root.

    ``inputs`` are the files the verdict depends on, present or not: the ones
    that were read and the ones whose absence decided the verdict, so a
    periodic observer can repeat the (cheap) stat of each and reuse the
    verdict until one of them changes or appears.
    """

    runtime_root: Path
    relay: ArtifactState
    launcher: ArtifactState
    inputs: tuple[Path, ...] = ()

    @property
    def stale(self) -> tuple[str, ...]:
        """Names of the assessed artifacts that do not match the runtime."""
        return tuple(
            name
            for name, state in (('relay', self.relay), ('launcher', self.launcher))
            if state.applicable and state.assessed and not state.current
        )

    @property
    def unassessable(self) -> tuple[str, ...]:
        """Names of the owned artifacts the runtime root cannot vouch for."""
        return tuple(
            name
            for name, state in (('relay', self.relay), ('launcher', self.launcher))
            if state.applicable and not state.assessed
        )


def artifact_currency(root: Path, *, home: Path | None = None) -> RuntimeArtifacts:
    """Report whether the stable relay copy and the seed launcher match ``root``.

    Read-only and authority-free, so Doctor can run it against the runtime the
    pointer selects. ``home`` locates the stable relay copy for an explicit
    Daecore home; the default is the process home. The seed launcher belongs
    to the invocation, not to a home: it is the tool seed this process came
    through (``DAECORE_SEED_VENV``, or the interpreter's own pipx metadata),
    assessed only when there is one, and its required protocol is read by
    path from ``root``'s own entry module, never from whatever entry module
    this process imported.
    """
    relay, relay_inputs = _relay_state(root, home)
    launcher, launcher_inputs = _launcher_state(root)
    return RuntimeArtifacts(
        runtime_root=root,
        relay=relay,
        launcher=launcher,
        inputs=(*relay_inputs, *launcher_inputs),
    )


def _relay_state(root: Path, home: Path | None) -> tuple[ArtifactState, tuple[Path, ...]]:
    dest = relay_script_path(home)
    inputs = (dest, *_artifact_inputs(root, 'daecore/relay.py'))
    try:
        source = relay_source(root)
    except RuntimeCustodyError as exc:
        # The verdict was decided by absence: every place the relay could
        # appear, and the root itself, are inputs so its arrival is noticed.
        return ArtifactState(True, False, str(exc), assessed=False), inputs
    try:
        published = dest.read_bytes()
    except FileNotFoundError:
        return ArtifactState(True, False, f'the stable relay copy is missing at {dest}'), inputs
    except OSError as exc:
        return ArtifactState(True, False, f'the stable relay copy is unreadable: {exc}'), inputs
    try:
        expected = source.read_bytes()
    except OSError as exc:
        return ArtifactState(True, False, f'the runtime relay is unreadable: {exc}'), inputs
    if published != expected:
        return ArtifactState(
            True, False, f'the stable relay copy at {dest} differs from {source}',
        ), inputs
    return ArtifactState(True, True, f'the stable relay copy matches {source}'), inputs


def _launcher_state(root: Path) -> tuple[ArtifactState, tuple[Path, ...]]:
    launcher = _seed_launcher_executable(None)
    seed = launcher.parent.parent if launcher is not None else Path(sys.executable).absolute().parent.parent
    seed_metadata = (seed / 'pipx_metadata.json', seed / 'uv-receipt.toml')
    if launcher is None:
        return ArtifactState(
            False, False, 'this invocation did not come through a managed tool seed',
        ), seed_metadata
    inputs = (*seed_metadata, launcher, *_artifact_inputs(root, '_daecore_entry.py'))
    entry = _entry_module_path(root, require_existing=True)
    expected = _entry_protocol(entry) if entry is not None else None
    if expected is None:
        # Decided by absence: the places the runtime's entry module could
        # appear are inputs, so an install completing there is noticed.
        return ArtifactState(
            True, False, f'the runtime at {root} has no readable _daecore_entry module',
            assessed=False,
        ), inputs
    status = inspect_seed_launcher(
        expected_protocol=expected,
    )
    if status.seed_venv is not None:
        inputs += _artifact_inputs(status.seed_venv, '_daecore_entry.py')
    return ArtifactState(True, status.current, status.detail), inputs


__all__ = [
    'ArtifactState',
    'RuntimeArtifacts',
    'RuntimeCustodyError',
    'SEED_ENV_VAR',
    'SeedDrift',
    'SeedLauncherStatus',
    'artifact_currency',
    'detect_seed_drift',
    'inspect_seed_launcher',
    'launcher_conflict_hint',
    'publish_relay',
    'publish_seed_launcher',
    'publish_selected_relay',
    'refresh_seed_launcher',
    'recorded_seed_venv',
    'seed_launcher_from_path',
    'uninstall_hint',
    'relay_source',
    'running_relay_source',
    'selected_relay_source',
]
