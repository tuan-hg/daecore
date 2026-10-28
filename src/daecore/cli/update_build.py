"""Own local update wheels from source selection through installation cleanup."""
from __future__ import annotations

import json
import os
import sys
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path

from daecore import file_probe, package_build, term
from daecore._atomic_file import atomic_copy_file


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


def _reuse_core(source: _SourceProjects, wheel_dir: Path):
    """Reuse verified bytes or rebuild; a cache copy failure is an ordinary miss."""
    from daecore.daemon.maintenance.events import emit_maintenance_event

    cached = package_build.cached_core_wheel(source.core_identity) if source.core_identity else None
    if cached is not None:
        with term.task('Reusing the compiled core', stream=sys.stdout) as progress:
            if atomic_copy_file(cached, wheel_dir / cached.name):
                # Retention follows use: revisiting a revision keeps it published.
                with suppress(OSError):
                    os.utime(cached.parent)
            else:
                progress.set_note('the published wheel could not be copied; rebuilding')
                cached = None
    refreshed = (package_build.refresh_core_readme(source.native, source.binary_identity, wheel_dir)
                 if source.core_identity is not None and cached is None else None)
    if refreshed is not None:
        term.step('ok', 'Compiled core metadata refreshed', detail='verified binaries reused', stream=sys.stdout)
    if source.core_identity is not None:
        emit_maintenance_event('update.core_reuse', disposition=(
            'cached' if cached is not None else 'readme_only' if refreshed is not None else 'build_required'))
    return cached, refreshed


def _build_project(uv: str, project_spec, wheel_dir: Path, run) -> None:
    """Build in private staging with this interpreter and retain only successful wheels."""
    import shutil
    from tempfile import TemporaryDirectory

    from daecore.daemon.maintenance.events import measure_update_phases
    from daecore.package_install import private_uv_project

    name, project, label = project_spec
    # Only the process holding the work allocation writes the shared group.
    # Pin the interpreter and ignore uv settings from the operator's folder.
    with (term.task(label, stream=sys.stdout), measure_update_phases(
            'source_build_core' if name == 'daecore-core' else 'source_build_python'),
          TemporaryDirectory(prefix='daecore-build-', ignore_cleanup_errors=True) as staging,
          private_uv_project() as uv_project):
        rc = run(
            [uv, 'build', '--wheel', '--python', sys.executable, '--out-dir', staging, str(project)],
            check=False, quiet=True, env={'UV_PROJECT': str(uv_project),
                                         'DAECORE_BUILD_TIMINGS': str(Path(staging) / 'components.json')},
        )
        if name == 'daecore-core':
            _report_core_build_timings(Path(staging) / 'components.json')
        if rc == 0:
            for wheel in file_probe.path_glob(Path(staging), '*.whl'):
                shutil.move(wheel, wheel_dir / wheel.name)
    if rc != 0:
        raise RuntimeError(f'failed to build {name} from {project}; see the build error above')


def _verified_wheels(source: _SourceProjects, wheel_dir: Path, cached):
    """Require exactly the requested packages and unchanged native build inputs."""
    from packaging.utils import parse_wheel_filename

    wheels = sorted(file_probe.path_glob(wheel_dir, '*.whl'))
    try:
        identities = [parse_wheel_filename(path.name) for path in wheels]
    except ValueError as exc:
        raise RuntimeError('source build produced an invalid wheel filename') from exc
    if sorted(item[0] for item in identities) != sorted(name for name, _, _ in source.projects):
        raise RuntimeError('source build did not produce exactly the requested local packages')
    version = next(str(item[1]) for item in identities if item[0] == 'daecore')
    core = None
    if source.core_identity is not None:
        if package_build.native_core_identity(source.native) != source.core_identity:
            raise RuntimeError('compiled source changed during its build; retry from stable inputs')
        built = None if cached is not None else next(
            path for path, item in zip(wheels, identities, strict=True) if item[0] == 'daecore-core'
        )
        core = package_build.CompiledCore(source.core_identity, built, source.binary_identity)
    return tuple(str(path) for path in wheels), version, core


@contextmanager
def source_wheels(install_spec: str, *, run):
    """Keep verified local wheels alive until installation finishes, then clean up.

    Published requirements yield None. Local projects never substitute a registry
    package for a failed build. The caller owns when to publish a new core wheel:
    only after a runtime containing it has been validated and selected.
    """
    if not file_probe.path_is_dir(install_spec):
        yield None
        return
    from daecore.operation_files import WorkArea
    from daecore.package_install import require_uv
    from daecore.paths import home

    uv = require_uv(sys.executable)
    source = _source_projects(Path(install_spec).resolve())
    with WorkArea(home()).allocate('source-wheels', reason='local package installation finished') as work:
        wheel_dir = work.payload
        wheel_dir.mkdir(mode=0o700)
        cached, refreshed = _reuse_core(source, wheel_dir)
        for project in source.projects:
            if project[0] == 'daecore-core' and (cached is not None or refreshed is not None):
                continue
            _build_project(uv, project, wheel_dir, run)
        yield _verified_wheels(source, wheel_dir, cached)


def _report_core_build_timings(path: Path) -> None:
    """Retain content-free component durations after disposable build logs close."""
    import math

    from daecore.daemon.maintenance.events import emit_maintenance_event

    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
        if payload.get('schema') != 1:
            return
        for component, duration in payload['durations_ms'].items():
            if (component in {'toolchain', 'source_downloads', 'compiler_environment', 'openssl',
                              'sqlcipher_generation', 'storage_driver', 'rust_and_packaging'}
                    and type(duration) in (int, float) and math.isfinite(duration) and duration >= 0):
                emit_maintenance_event('update.build_component', component=component, duration_ms=duration)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
        pass  # Optional diagnostics never replace the build's own outcome.
