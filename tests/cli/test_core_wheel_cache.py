"""A compiled core is rebuilt only when its inputs change."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import mkdtemp
from types import SimpleNamespace

import pytest

from daecore import package_build, source_build
from daecore.cli.commands.update import command as update
from tests._helpers.fingerprint_tree import NATIVE_CORE_IDENTITY, write_fingerprint_tree


@pytest.fixture
def cache():
    # The cache lives in the Daecore home, which the harness isolates per test.
    from daecore.paths import home

    return home() / 'core-wheels'


def _source_tree(root: Path) -> Path:
    source = root / 'source'
    (source / 'core' / 'src').mkdir(parents=True)
    (source / 'pyproject.toml').write_text('[project]')
    (source / 'core' / 'pyproject.toml').write_text(
        '[project]\n[tool.daecore-core]\nbuild-inputs = ["pyproject.toml", "src/"]\n')
    (source / 'core' / 'src' / 'lib.rs').write_text('fn a() {}')
    return source


def _fake_builder(built: list[str]):
    def build(command, **_kwargs):
        directory = Path(command[command.index('--out-dir') + 1])
        project = Path(command[-1])
        name = 'daecore_core' if project.name == 'core' else 'daecore'
        (directory / f'{name}-0.1.0-py3-none-any.whl').write_bytes(name.encode())
        built.append(name)
        return SimpleNamespace(returncode=0)
    return build


def _use_builder(monkeypatch, build) -> None:
    monkeypatch.setattr(source_build, 'subprocess', SimpleNamespace(run=build, STDOUT=subprocess.STDOUT))


def _wheels(source: Path) -> source_build.SourceWheels:
    return source_build.build_wheels(
        source, Path(mkdtemp(dir=source.parent)), uv='/tools/uv', python=sys.executable, say=lambda _text: None,
    )


def test_identity_tracks_native_inputs_and_ignores_compiler_output(tmp_path):
    native = _source_tree(tmp_path) / 'core'
    identity = package_build.native_core_identity(native)
    assert package_build.native_core_identity(native) == identity
    (native / 'target' / 'release').mkdir(parents=True)
    (native / 'target' / 'release' / 'core.dll').write_bytes(b'output')
    assert package_build.native_core_identity(native) == identity, 'compiler output is not an input'
    (native / 'src' / 'lib.rs').write_text('fn b() {}')
    assert package_build.native_core_identity(native) != identity


def test_files_outside_the_declared_build_inputs_never_change_the_identity(tmp_path):
    native = _source_tree(tmp_path) / 'core'
    identity = package_build.native_core_identity(native)
    # A release note or a release check never reaches a wheel, so it must not force a compile.
    (native / 'CHANGELOG.md').write_text('## 0.2.1\n', encoding='utf-8')
    (native / 'check_release.py').write_text('"""Release check."""\n', encoding='utf-8')
    assert package_build.native_core_identity(native) == identity
    (native / 'src' / 'added.rs').write_text('fn b() {}', encoding='utf-8')
    assert package_build.native_core_identity(native) != identity, 'every file beneath a declared folder counts'


@pytest.mark.parametrize('declaration', ['', '[tool.daecore-core]\nbuild-inputs = ["pyproject.toml", "Cargo.lock"]\n'])
def test_an_incomplete_declaration_refuses_before_any_build(tmp_path, monkeypatch, declaration):
    source = _source_tree(tmp_path)
    (source / 'core' / 'pyproject.toml').write_text('[project]\n' + declaration, encoding='utf-8')
    built: list[str] = []
    _use_builder(monkeypatch, _fake_builder(built))
    with pytest.raises(RuntimeError, match='compiled source is incomplete'):
        _wheels(source)
    assert built == []


def test_identity_of_fixed_inputs_is_pinned(tmp_path, monkeypatch):
    """Published entries are named by this digest; a walk or digest change must not rename them."""
    monkeypatch.setattr(sys.implementation, 'cache_tag', 'cpython-312')
    monkeypatch.setattr(package_build.platform, 'machine', lambda: 'AMD64')
    root = write_fingerprint_tree(tmp_path / 'tree')
    assert package_build.native_core_identity(root / 'core') == NATIVE_CORE_IDENTITY


def test_first_build_publishes_the_core_and_the_next_build_reuses_it(tmp_path, monkeypatch, cache):
    source = _source_tree(tmp_path)
    built: list[str] = []
    _use_builder(monkeypatch, _fake_builder(built))

    first = _wheels(source)
    assert first.core_identity == package_build.native_core_identity(source / 'core')
    assert Path(first.core_built).name == 'daecore_core-0.1.0-py3-none-any.whl'
    assert not cache.exists(), 'a core is published only once a runtime built from it is selected'
    assert package_build.store_core_wheel(first.core_identity, Path(first.core_built)) is None
    assert built == ['daecore_core', 'daecore']
    entry = cache / first.core_identity
    assert [path.name for path in entry.iterdir()] == ['daecore_core-0.1.0-py3-none-any.whl']

    built.clear()
    second = _wheels(source)
    assert second.version == '0.1.0' and len(second.wheels) == 2
    assert second.core_built is None, 'a reused core has nothing to publish'
    assert next(Path(wheel) for wheel in second.wheels if 'daecore_core' in wheel).read_bytes() == b'daecore_core'
    assert built == ['daecore'], 'the compiled core was reused, the Python package still built'


def test_a_failed_core_build_publishes_nothing(tmp_path, monkeypatch, cache):
    source = _source_tree(tmp_path)
    _use_builder(monkeypatch, lambda command, **_kwargs: SimpleNamespace(returncode=command[-1].endswith('core')))
    with pytest.raises(RuntimeError, match='failed to build daecore-core'):
        _wheels(source)
    assert not cache.exists()


def test_an_ambiguous_cache_entry_is_rebuilt_and_left_alone(tmp_path, monkeypatch, cache):
    source = _source_tree(tmp_path)
    identity = package_build.native_core_identity(source / 'core')
    entry = cache / identity
    entry.mkdir(parents=True)
    for name in ('daecore_core-0.1.0-py3-none-any.whl', 'daecore_core-0.2.0-py3-none-any.whl'):
        (entry / name).write_bytes(b'?')
    built: list[str] = []
    _use_builder(monkeypatch, _fake_builder(built))
    wheels = _wheels(source)
    assert wheels.core_built is not None
    assert package_build.store_core_wheel(wheels.core_identity, Path(wheels.core_built)) is None
    assert built == ['daecore_core', 'daecore']
    assert sorted(path.name for path in entry.iterdir()) == [
        'daecore_core-0.1.0-py3-none-any.whl', 'daecore_core-0.2.0-py3-none-any.whl',
    ], 'an entry that exists is never overwritten'


def test_a_foreign_wheel_in_an_entry_is_not_reused(tmp_path, monkeypatch, cache):
    source = _source_tree(tmp_path)
    entry = cache / package_build.native_core_identity(source / 'core')
    entry.mkdir(parents=True)
    (entry / 'something_else-0.1.0-py3-none-any.whl').write_bytes(b'?')
    built: list[str] = []
    _use_builder(monkeypatch, _fake_builder(built))
    wheels = _wheels(source)
    assert wheels.core_built is not None
    assert [Path(wheel).name for wheel in wheels.wheels] == [
        'daecore-0.1.0-py3-none-any.whl', 'daecore_core-0.1.0-py3-none-any.whl',
    ], 'only the requested packages reach the installer'
    assert built == ['daecore_core', 'daecore']
    assert [path.name for path in entry.iterdir()] == ['something_else-0.1.0-py3-none-any.whl']


def test_a_copy_that_fails_rebuilds_instead(tmp_path, monkeypatch, cache):
    source = _source_tree(tmp_path)
    built: list[str] = []
    _use_builder(monkeypatch, _fake_builder(built))
    first = _wheels(source)
    package_build.store_core_wheel(first.core_identity, Path(first.core_built))
    built.clear()
    monkeypatch.setattr(source_build, 'atomic_copy_file', lambda _source, _target: False)
    assert _wheels(source).core_built is not None
    assert built == ['daecore_core', 'daecore']


def test_publication_keeps_only_the_newest_entries(tmp_path, cache):
    wheel = tmp_path / 'daecore_core-0.1.0-py3-none-any.whl'
    wheel.write_bytes(b'core')
    for age, identity in enumerate(('a' * 64, 'b' * 64, 'c' * 64)):
        package_build.store_core_wheel(identity, wheel)
        stamp = 1_000_000 + age
        os.utime(cache / identity, (stamp, stamp))
    package_build.store_core_wheel('d' * 64, wheel)
    assert sorted(path.name for path in cache.iterdir()) == ['b' * 64, 'c' * 64, 'd' * 64]
    assert (cache / ('d' * 64) / wheel.name).read_bytes() == b'core'


def test_reuse_keeps_an_entry_from_being_pruned(tmp_path, monkeypatch, cache):
    source = _source_tree(tmp_path)
    _use_builder(monkeypatch, _fake_builder([]))
    first = _wheels(source)
    package_build.store_core_wheel(first.core_identity, Path(first.core_built))
    old = 1_000_000
    os.utime(cache / first.core_identity, (old, old))
    _wheels(source)
    assert (cache / first.core_identity).stat().st_mtime > old, 'reuse refreshes the entry'

    other = tmp_path / 'daecore_core-0.9.0-py3-none-any.whl'
    other.write_bytes(b'other')
    for age, identity in enumerate(('a' * 64, 'b' * 64, 'c' * 64)):
        package_build.store_core_wheel(identity, other)
        os.utime(cache / identity, (old + 1 + age, old + 1 + age))
    names = sorted(path.name for path in cache.iterdir())
    assert first.core_identity in names and 'a' * 64 not in names, 'the entry used most recently outlives older publications'


def test_publication_never_touches_another_writer_s_staging(tmp_path, cache):
    wheel = tmp_path / 'daecore_core-0.1.0-py3-none-any.whl'
    wheel.write_bytes(b'core')
    identity = 'a' * 64
    other = cache / f'.{identity}.other'
    other.mkdir(parents=True)
    (other / 'in-progress.whl').write_bytes(b'partial')
    assert package_build.store_core_wheel(identity, wheel) is None
    assert (other / 'in-progress.whl').read_bytes() == b'partial'
    assert sorted(path.name for path in cache.iterdir()) == [f'.{identity}.other', identity]


def test_the_janitor_removes_stale_staging_and_superseded_entries(tmp_path, cache):
    wheel = tmp_path / 'daecore_core-0.1.0-py3-none-any.whl'
    wheel.write_bytes(b'core')
    for age, identity in enumerate(('a' * 64, 'b' * 64, 'c' * 64)):
        package_build.store_core_wheel(identity, wheel)
        os.utime(cache / identity, (1_000_000 + age, 1_000_000 + age))
    published_elsewhere = cache / ('d' * 64)
    published_elsewhere.mkdir()
    (published_elsewhere / wheel.name).write_bytes(b'core')
    (cache / '.fresh.staging').mkdir()
    stale = cache / '.stale.staging'
    stale.mkdir()
    (stale / wheel.name).write_bytes(b'core')
    os.utime(stale, (1_000_000, 1_000_000))

    results = package_build.collect_core_wheels(cache.parent)
    assert sorted(path.name for path in cache.iterdir()) == ['.fresh.staging', 'b' * 64, 'c' * 64, 'd' * 64]
    assert {(result.path.name, result.status) for result in results} == {
        ('a' * 64, 'removed'), ('.stale.staging', 'removed'),
    }
    assert sum(result.bytes_removed for result in results) == 8


def test_installed_identity_is_read_only_from_a_well_formed_record(tmp_path):
    runtime = tmp_path / 'runtime'
    runtime.mkdir()
    assert package_build.installed_core_identity(runtime) is None
    package_build.record_core_identity(runtime, 'f' * 64)
    assert package_build.installed_core_identity(runtime) == 'f' * 64
    (runtime / 'core-identity.json').write_text('{"schema": 2, "core_identity": "x"}', encoding='utf-8')
    assert package_build.installed_core_identity(runtime) is None


def test_a_store_that_cannot_publish_reports_why(tmp_path, cache):
    wheel = tmp_path / 'daecore_core-0.1.0-py3-none-any.whl'
    wheel.write_bytes(b'core')
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(b'not a directory')
    reason = package_build.store_core_wheel('e' * 64, wheel)
    assert reason is not None and str(cache) in reason


@pytest.mark.parametrize('identity', [None, 'f' * 64])
def test_runtime_install_records_the_core_identity_beside_the_runtime(tmp_path, monkeypatch, identity):
    from daecore import package_install

    installs = []
    monkeypatch.setattr(package_install, 'install_packages', lambda *args, **kwargs: installs.append(args))
    wheel = tmp_path / 'a.whl'
    wheel.write_bytes(b'wheel')
    venv = tmp_path / 'runtime'
    venv.mkdir()
    update._runtime_pip_install((str(wheel),), core_identity=identity)(venv, '0.1.0')
    assert len(installs) == 2, 'the locked list, then the wheels'
    marker = venv / 'core-identity.json'
    if identity is None:
        assert not marker.exists()
    else:
        assert json.loads(marker.read_text(encoding='utf-8')) == {'schema': 1, 'core_identity': identity}
