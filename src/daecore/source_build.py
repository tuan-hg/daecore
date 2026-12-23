"""Build the wheels for a local source update."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

from daecore import file_probe, package_build, relay_payload
from daecore._atomic_file import atomic_copy_file, atomic_write_bytes
from daecore.package_install import private_uv_project
from daecore.relay_support.runtime_selection import installed_distribution_evidence
from daecore.relay_support.spawn_broker import find_executable
from daecore.subprocesses import failure_output, no_window_kwargs


@dataclass(frozen=True)
class _SourceProjects:
    projects: list[tuple[str, Path, str]]
    native: Path
    core_identity: str | None


def _source_projects(source: Path) -> _SourceProjects:
    projects = [('daecore', source, 'Building Daecore')]
    native = source / 'core'
    core_identity = None
    if file_probe.path_exists(native):
        if not file_probe.path_is_file(native / 'pyproject.toml'):
            raise RuntimeError(f'compiled source is incomplete: {native / "pyproject.toml"} is missing')
        projects.insert(0, ('daecore-core', native, 'Building the compiled core'))
        core_identity = package_build.native_core_identity(native)
    return _SourceProjects(projects, native, core_identity)


def _reuse_core(source: _SourceProjects, wheel_dir: Path, say, events: list[dict]):
    """Reuse verified bytes or rebuild; a cache copy failure is an ordinary miss."""
    cached = package_build.cached_core_wheel(source.core_identity) if source.core_identity else None
    if cached is not None:
        say('Reusing the compiled core')
        if atomic_copy_file(cached, wheel_dir / cached.name):
            # Retention follows use: revisiting a revision keeps it published.
            with suppress(OSError):
                os.utime(cached.parent)
        else:
            say('The kept compiled core could not be copied; rebuilding')
            cached = None
    if source.core_identity is not None:
        events.append({'kind': 'update.core_reuse',
                       'disposition': 'cached' if cached is not None else 'build_required'})
    return cached


def _valid_duration(duration):
    import math

    return type(duration) in (int, float) and math.isfinite(duration) and duration >= 0


def _timings(path: Path, events: list[dict]) -> None:
    """Retain content-free component durations after disposable build logs close."""
    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
        if payload.get('schema') != 1:
            return
        for component, duration in payload['durations_ms'].items():
            if (component in {'toolchain', 'source_downloads', 'compiler_environment', 'openssl',
                              'sqlcipher_generation', 'storage_driver', 'rust_and_packaging'}
                    and _valid_duration(duration)):
                events.append({'kind': 'update.build_component', 'component': component, 'duration_ms': duration})
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
        pass  # Optional diagnostics never replace the build's own outcome.


def _binding(key: str, payload: relay_payload.RelayPayload) -> bytes:
    """Bind the source inputs to both programs, the notices and the startup helper."""
    digests = (key, payload.program[0], payload.notices[0], payload.helper[0], payload.require_checker()[0])
    return hashlib.sha256(''.join(digests).encode('ascii')).hexdigest().encode('ascii')


@dataclass(frozen=True)
class RelayReuse:
    """Only bytes already checked against a previous source installation."""

    payload: relay_payload.RelayPayload
    program: bytes
    notices: bytes
    checker: bytes

    def stage(self, folder):
        folder.mkdir()
        (folder / relay_payload.PROGRAM).write_bytes(self.program)
        (folder / relay_payload.NOTICES).write_bytes(self.notices)
        (folder / relay_payload.CHECKER).write_bytes(self.checker)


def _refresh_notices(tree: Path, notices: bytes) -> bytes | None:
    """Match the builder's text layout. Never infer a boundary in unmarked licenses."""
    separator = b'\n\n--- Daecore Relay dependency notices ---\n\n'
    if notices.count(separator) != 1:
        return None
    _, _, dependencies = notices.partition(separator)
    folder = tree if file_probe.path_is_file(tree / 'scripts/relay_source.py') else tree / 'relay'
    head = '\n\n'.join((folder / name).read_text(encoding='utf-8') for name in ('LICENSE', 'NOTICE')).encode()
    if separator in head or not dependencies.strip():
        return None
    return head + separator + dependencies


def _receipt(runtime: Path) -> bytes | None:
    stamp = runtime / 'relay-identity.sha256'
    if file_probe.path_is_file(stamp, follow_symlinks=False) and stamp.stat().st_size == 64:
        data = stamp.read_bytes()
        if re.fullmatch(b'[0-9a-f]{64}', data):
            return data
    return None


def inherit_relay_receipt(original: Path, target: Path) -> None:
    """Transfer only a verified receipt to an accelerator installation."""
    receipt = _receipt(original)
    if receipt is None:
        return
    source = installed_distribution_evidence(original)
    installed = installed_distribution_evidence(target)
    if source is None or installed is None:
        raise RuntimeError('cannot verify the source relay in the alternate runtime')
    expected = relay_payload.installed(*source)
    if expected is None:
        raise RuntimeError('the source runtime has no relay')
    expected.require_checker()
    relay_payload.installed(*installed, expected=expected)
    atomic_write_bytes(target / 'relay-identity.sha256', receipt)


def reusable_relay(current: Path | None, key: str, *, tree: Path | None = None) -> RelayReuse | None:
    """A missing receipt or disagreement is a cache miss. Never run the old program."""
    if current is None:
        return None
    try:
        receipt = _receipt(current)
        if receipt is None:
            return None
        evidence = installed_distribution_evidence(current)
        if evidence is None:
            return None
        payload = relay_payload.from_record(evidence[2], required=True)
        if payload is None or receipt != _binding(key, payload):
            return None
        program, notices, _ = payload.read(evidence[0])
        if tree is not None:
            refreshed = _refresh_notices(tree, notices)
            if refreshed is None:
                return None
            notices = refreshed
            payload = replace(payload, notices=(hashlib.sha256(notices).hexdigest(), len(notices)))
        return RelayReuse(payload, program, notices, payload.checker_bytes(evidence[0]))
    except (OSError, RuntimeError, ValueError):
        return None


def _compiler_paths(env, pin, target):
    home = Path.home()
    roots = [Path(env.get('RUSTUP_HOME', home / '.rustup'))]
    if 'RUSTUP_HOME' not in env:
        # Core can prepare Rust without putting rustup on PATH.
        if sys.platform == 'win32':
            cache = Path(env.get('LOCALAPPDATA', home / 'AppData/Local')) / 'puccinialin/puccinialin/Cache'
        elif sys.platform == 'darwin':
            cache = home / 'Library/Caches/puccinialin'
        else:
            cache = Path(env.get('XDG_CACHE_HOME', home / '.cache')) / 'puccinialin'
        roots.append(cache / 'rustup')

    path = env.get('PATH', '')
    bins = [root / 'toolchains' / f'{pin}-{target}' / 'bin' for root in roots]
    bins.extend(Path(entry) for entry in path.split(os.pathsep))
    bins.append(Path(env.get('CARGO_HOME', home / '.cargo')) / 'bin')
    return bins


def _compiler_pair(folder):
    if not folder.is_absolute() or os.pathsep in str(folder):
        return False
    return all(find_executable(name, path=str(folder)) for name in ('rustc', 'cargo'))


def _rust_environment(crate: Path, env: dict[str, str], *, required: bool) -> None:
    """Expose an installed compiler to this wheel build only. Never trigger a download here."""
    manifest = crate / 'rust-toolchain.toml'
    if not file_probe.path_is_file(manifest):
        return  # No native build declared. The backend validates incomplete crates.
    pin = tomllib.loads(manifest.read_text(encoding='utf-8'))['toolchain']['channel']
    if not isinstance(pin, str) or not re.fullmatch(r'[0-9]+\.[0-9]+\.[0-9]+', pin):
        raise RuntimeError('expected a pinned Rust release')
    target = {'win32': 'x86_64-pc-windows-msvc', 'linux': 'x86_64-unknown-linux-gnu',
              'darwin': 'aarch64-apple-darwin'}[sys.platform]
    folder = next((p for p in _compiler_paths(env, pin, target) if _compiler_pair(p)), None)
    if folder is not None:
        path = env.get('PATH', '')
        if Path(path.split(os.pathsep, 1)[0]) != folder:
            env['PATH'] = str(folder) + (os.pathsep + path if path else '')
        return
    if required:
        raise RuntimeError(f'Building the relay requires Rust {pin} for {target}. '
                           'Install the pinned toolchain with rustc and cargo, or use a prebuilt Daecore wheel.')


def _build_options(name: str, project: Path, staging: Path, env: dict[str, str], reuse: RelayReuse | None) -> list[str]:
    """What uv needs beside the project. Also puts the project's own Rust compiler into ``env``."""
    if reuse:
        folder = staging / 'verified'
        reuse.stage(folder)
        return ['--config-setting', f'daecore-relay-reuse={folder}']
    if name == 'daecore':
        _rust_environment(project / 'relay', env, required=True)
        return []
    # Core retains its own standard build-cache setup when no pair exists. A
    # later Relay build can discover the newly cached pair.
    _rust_environment(project, env, required=False)
    return ['--build-constraints', str(project / 'build-tools.lock'), '--require-hashes']


def _build_project(uv: str, python: str, project_spec, wheel_dir: Path, say, events: list[dict], *,
                   reuse: RelayReuse | None = None) -> None:
    """Build in private staging with the runtime's interpreter and keep only successful wheels."""
    name, project, label = project_spec
    if reuse:
        label = 'Reusing the installed Rust relay'
    say(label)
    with (TemporaryDirectory(prefix='daecore-build-', ignore_cleanup_errors=True) as staging,
          private_uv_project() as settings, TemporaryFile() as transcript):
        env = {**os.environ, 'DAECORE_BUILD_TIMINGS': str(Path(staging) / 'components.json')}
        options = _build_options(name, project, Path(staging), env, reuse)
        done = subprocess.run(
            [uv, 'build', '--wheel', '--python', python, *options, '--out-dir', staging, str(project)],
            cwd=settings, env=env, stdout=transcript, stderr=subprocess.STDOUT, check=False, **no_window_kwargs(),
        )
        if done.returncode:
            detail = failure_output(transcript)
            raise RuntimeError(f'failed to build {name} from {project}' + (f'\n{detail}' if detail else ''))
        if name == 'daecore-core':
            _timings(Path(staging) / 'components.json', events)
        for wheel in file_probe.path_glob(Path(staging), '*.whl'):
            shutil.move(wheel, wheel_dir / wheel.name)


def _project_of(wheel: Path) -> tuple[str, str]:
    """A wheel's normalized project name and version, read from its filename."""
    pieces = wheel.name.split('-')
    if len(pieces) != 5:
        raise RuntimeError(f'source build produced an invalid wheel filename: {wheel.name}')
    return re.sub(r'[-_.]+', '-', pieces[0]).lower(), pieces[1]


@dataclass(frozen=True)
class SourceWheels:
    """What a source build leaves for the candidate that finishes the update."""

    wheels: tuple[str, ...]
    version: str
    core_identity: str | None
    core_built: str | None
    events: tuple[dict, ...]
    relay: relay_payload.RelayPayload | None = None
    relay_key: str | None = None

    def record_relay(self, target: Path) -> None:
        """Only called once the installer has compared this runtime to the built wheel."""
        if self.relay is not None and self.relay_key is not None:
            atomic_write_bytes(target / 'relay-identity.sha256', _binding(self.relay_key, self.relay))


def _built_packages(wheels, source):
    identities = {path: _project_of(path) for path in wheels}
    if sorted(name for name, _ in identities.values()) != sorted(name for name, _, _ in source.projects):
        raise RuntimeError('source build did not produce exactly the requested local packages')
    app, = (path for path, item in identities.items() if item[0] == 'daecore')
    return identities, app


def _compiled_core(source, cached, identities):
    if source.core_identity is not None:
        if package_build.native_core_identity(source.native) != source.core_identity:
            raise RuntimeError('compiled source changed during its build; retry from stable inputs')
        if cached is None:
            return str(next(path for path, item in identities.items() if item[0] == 'daecore-core'))
    return None


def build_wheels(tree: Path, wheel_dir: Path, *, uv: str, python: str,
                 say: Callable[[str], None], current: Path | None = None) -> SourceWheels:
    """Build ``tree`` into ``wheel_dir``, refusing anything but exactly its packages."""
    tree = tree.resolve()
    source = _source_projects(tree)
    key = package_build.native_relay_identity(tree)
    reuse = reusable_relay(current, key, tree=tree) if key else None
    events: list[dict] = []
    cached = _reuse_core(source, wheel_dir, say, events)
    for project in source.projects:
        if project[0] == 'daecore-core' and cached is not None:
            continue
        _build_project(uv, python, project, wheel_dir, say, events, reuse=reuse if project[0] == 'daecore' else None)
    wheels = sorted(file_probe.path_glob(wheel_dir, '*.whl'))
    identities, app = _built_packages(wheels, source)
    version = identities[app][1]
    expected = relay_payload.from_wheel(app) if key else None
    if reuse and expected != reuse.payload:
        raise RuntimeError('the packaged Relay differs from the verified installation')
    built = _compiled_core(source, cached, identities)
    return SourceWheels(tuple(str(path) for path in wheels), version, source.core_identity, built,
                        tuple(events), expected, key)


__all__ = ['SourceWheels', 'build_wheels', 'inherit_relay_receipt']
