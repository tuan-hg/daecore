"""Build a source tree's wheels for a local update.

The tree's own handover runs this in its small environment, before a runtime for this
code exists. The candidate reports what happened.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

from daecore import file_probe, package_build
from daecore._atomic_file import atomic_copy_file
from daecore.package_install import private_uv_project
from daecore.subprocesses import failure_output, no_window_kwargs


@dataclass(frozen=True)
class _SourceProjects:
    projects: list[tuple[str, Path, str]]
    native: Path
    core_identity: str | None
    binary_identity: str | None


def _source_projects(source: Path) -> _SourceProjects:
    projects = [('daecore', source, 'Building the Python package')]
    native = source / 'core'
    core_identity = binary_identity = None
    if file_probe.path_exists(native):
        if not file_probe.path_is_file(native / 'pyproject.toml'):
            raise RuntimeError(f'compiled source is incomplete: {native / "pyproject.toml"} is missing')
        projects.insert(0, ('daecore-core', native, 'Building the compiled core'))
        core_identity = package_build.native_core_identity(native)
        binary_identity = package_build.native_binary_identity(native)
    return _SourceProjects(projects, native, core_identity, binary_identity)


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
    refreshed = (package_build.refresh_core_readme(source.native, source.binary_identity, wheel_dir)
                 if source.core_identity is not None and cached is None else None)
    if source.core_identity is not None:
        events.append({'kind': 'update.core_reuse', 'disposition': (
            'cached' if cached is not None else 'readme_only' if refreshed is not None else 'build_required')})
    return cached, refreshed


def _timings(path: Path, events: list[dict]) -> None:
    """Retain content-free component durations after disposable build logs close."""
    import math

    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
        if payload.get('schema') != 1:
            return
        for component, duration in payload['durations_ms'].items():
            if (component in {'toolchain', 'source_downloads', 'compiler_environment', 'openssl',
                              'sqlcipher_generation', 'storage_driver', 'rust_and_packaging'}
                    and type(duration) in (int, float) and math.isfinite(duration) and duration >= 0):
                events.append({'kind': 'update.build_component', 'component': component, 'duration_ms': duration})
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
        pass  # Optional diagnostics never replace the build's own outcome.


def _build_project(uv: str, python: str, project_spec, wheel_dir: Path, say, events: list[dict]) -> None:
    """Build in private staging with the runtime's interpreter and keep only successful wheels."""
    name, project, label = project_spec
    say(label)
    with (TemporaryDirectory(prefix='daecore-build-', ignore_cleanup_errors=True) as staging,
          private_uv_project() as settings, TemporaryFile() as transcript):
        env = {**os.environ, 'DAECORE_BUILD_TIMINGS': str(Path(staging) / 'components.json')}
        done = subprocess.run(
            [uv, 'build', '--wheel', '--python', python, '--out-dir', staging, str(project)],
            cwd=settings, env=env, stdout=transcript, stderr=subprocess.STDOUT, check=False, **no_window_kwargs(),
        )
        if name == 'daecore-core':
            _timings(Path(staging) / 'components.json', events)
        if done.returncode:
            detail = failure_output(transcript)
            raise RuntimeError(f'failed to build {name} from {project}' + (f'\n{detail}' if detail else ''))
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
    core_binary_identity: str | None
    events: tuple[dict, ...]


def build_wheels(tree: Path, wheel_dir: Path, *, uv: str, python: str,
                 say: Callable[[str], None]) -> SourceWheels:
    """Build ``tree`` into ``wheel_dir``, refusing anything but exactly its packages."""
    source = _source_projects(tree.resolve())
    events: list[dict] = []
    cached, refreshed = _reuse_core(source, wheel_dir, say, events)
    for project in source.projects:
        if project[0] == 'daecore-core' and (cached is not None or refreshed is not None):
            continue
        _build_project(uv, python, project, wheel_dir, say, events)
    wheels = sorted(file_probe.path_glob(wheel_dir, '*.whl'))
    identities = {path: _project_of(path) for path in wheels}
    if sorted(name for name, _ in identities.values()) != sorted(name for name, _, _ in source.projects):
        raise RuntimeError('source build did not produce exactly the requested local packages')
    version = next(item[1] for item in identities.values() if item[0] == 'daecore')
    built = None
    if source.core_identity is not None:
        if package_build.native_core_identity(source.native) != source.core_identity:
            raise RuntimeError('compiled source changed during its build; retry from stable inputs')
        if cached is None:
            built = str(next(path for path, item in identities.items() if item[0] == 'daecore-core'))
    return SourceWheels(tuple(str(path) for path in wheels), version, source.core_identity, built,
                        source.binary_identity, tuple(events))


__all__ = ['SourceWheels', 'build_wheels']
