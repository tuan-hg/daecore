"""The interpreter running the tests holds what the source tree declares.

Development builds follow Cargo.lock. App CI installs a pinned Core that
can have the same package version but different crates. Check that install
against the actual pinned wheel. Both paths must meet the runtime and dev
requirements for their respective Core.
"""
from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import tomllib
from collections.abc import Callable, Iterable
from pathlib import Path

import lock_runtime
import pytest
import relay_matrix
import release_run
from packaging.markers import default_environment
from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[2]


def _installed(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def unsatisfied(requirements: Iterable[str], installed: Callable[[str], str | None] = _installed,
                environment: dict[str, str] | None = None) -> list[str]:
    """Each requirement that applies here and the installed versions do not meet."""
    environment = {**default_environment(), 'extra': '', **(environment or {})}
    problems = []
    for text in requirements:
        requirement = Requirement(text)
        if requirement.marker is not None and not requirement.marker.evaluate(environment):
            continue
        version = installed(requirement.name)
        if version is None:
            problems.append(f'{requirement.name} is not installed; needs {requirement.specifier or "any"}')
        elif not requirement.specifier.contains(version, prereleases=True):
            problems.append(f'{requirement.name} {version} is installed; needs {requirement.specifier}')
    return problems


def built_crates(bills: Iterable[dict]) -> set[tuple[str, str]]:
    """The Rust crates, by name and version, that bills of materials list."""
    return {(component['name'], component['version']) for bill in bills for component in bill.get('components', [])
            if component.get('purl', '').startswith('pkg:cargo/')}


def stale_crates(lock: dict, built: set[tuple[str, str]]) -> list[str]:
    """Built crates the lock no longer names."""
    locked = {(package['name'], package['version']) for package in lock.get('package', [])}
    return [f'{name} {version}' for name, version in sorted(built - locked)]


def _declared() -> list[str]:
    groups = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))['dependency-groups']
    runtime = groups['runtime'] if os.environ.get('CI_TEST_CORE') == 'locked' else lock_runtime.source_runtime_group()
    return [*runtime, *groups['dev']]


def _core_bills() -> list[dict]:
    # A Linux wheel can also carry a bill for the shared libraries its repair bundled.
    distribution = importlib.metadata.distribution('daecore-core')
    return [json.loads(file.read_text(encoding='utf-8')) for file in distribution.files or ()
            if file.name.endswith('.cyclonedx.json')]


@pytest.mark.smoke
def test_declared_dependencies_hold_in_this_interpreter() -> None:
    problems = unsatisfied(_declared())
    assert not problems, 'the environment is out of date with pyproject.toml: ' + '; '.join(problems)


def test_cpu_inference_from_the_development_setup(tmp_path) -> None:
    from daecore.package_install import runtime_executable

    python = Path(sys.executable)
    if sys.prefix == sys.base_prefix:
        # Some CI runners install the test dependencies in the base interpreter.
        import venv
        venv.EnvBuilder(system_site_packages=True).create(tmp_path / 'dev')
        python = runtime_executable(tmp_path / 'dev', 'python')
    result = subprocess.run([str(python), str(ROOT / 'scripts' / 'prepare_dev_accelerator.py'),
                             '--accelerator', 'cpu'], cwd=tmp_path, check=True, capture_output=True, text=True)
    assert result.stdout.strip() == f'{python}: CPUExecutionProvider verified'


@pytest.mark.smoke
def test_compiled_core_matches_the_selected_build() -> None:
    built = built_crates(_core_bills())
    assert built, 'the installed daecore-core lists no Rust crates in a bill of materials'
    origin = os.environ.get('CI_TEST_CORE')
    if origin is not None:
        folder = ROOT / {'locked': 'locked-core', 'built': 'core-wheels'}[origin]
        runner, = (name for name, (system, _) in release_run.PROFILE_RUNNERS.items() if system == platform.system())
        wheel = release_run.profile_wheel(folder, runner)
        identity = relay_matrix.core_identity(wheel, origin)
        assert relay_matrix.installed_core() == identity['runtime'], 'the installed Core differs from the selected wheel'
        if origin == 'locked':
            assert identity['sha256'] in release_run.CORE_HASH.findall(lock_runtime.CORE_LOCK.read_text(encoding='utf-8'))
            return
    lock = tomllib.loads((ROOT / 'core' / 'Cargo.lock').read_text(encoding='utf-8'))
    stale = stale_crates(lock, built)
    assert not stale, 'the installed core predates core/Cargo.lock; rebuild it: ' + ', '.join(stale)


def test_an_unmet_or_missing_requirement_is_reported() -> None:
    installed = {'mcp': '2.0.0', 'pywin32': None}.get
    assert unsatisfied(['mcp==2.2.0'], installed) == ['mcp 2.0.0 is installed; needs ==2.2.0']
    assert unsatisfied(['rich>=13.7'], installed) == ['rich is not installed; needs >=13.7']
    assert unsatisfied(['mcp>=2'], installed) == []


def test_a_requirement_for_another_platform_is_skipped() -> None:
    requirement = "pywin32>=311; sys_platform == 'win32'"
    assert unsatisfied([requirement], {}.get, {'sys_platform': 'linux'}) == []
    assert unsatisfied([requirement], {}.get, {'sys_platform': 'win32'}) == [
        'pywin32 is not installed; needs >=311']


def test_a_core_built_from_older_crates_is_stale() -> None:
    lock = {'package': [{'name': 'tantivy', 'version': '0.27.0'}, {'name': 'windows-sys', 'version': '0.52.0'},
                        {'name': 'windows-sys', 'version': '0.59.0'}]}

    def bill(*pairs, kind='cargo'):
        return {'components': [{'name': name, 'version': version, 'purl': f'pkg:{kind}/{name}@{version}'}
                               for name, version in pairs]}

    assert stale_crates(lock, built_crates([bill(('tantivy', '0.27.0'), ('windows-sys', '0.59.0'))])) == []
    assert stale_crates(lock, built_crates([bill(('tantivy', '0.26.0'))])) == ['tantivy 0.26.0']
    # Crates the lock names for other platforms are absent from this build, not stale.
    assert stale_crates(lock, built_crates([])) == []
    # A bill of bundled shared libraries names no crates.
    assert built_crates([bill(('tantivy', '0.27.0')), bill(('libssl', '3.0.0'), kind='generic')]) == {
        ('tantivy', '0.27.0')}
