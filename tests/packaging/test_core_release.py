"""The companion release refuses incomplete or mismatched platform artifacts."""
from __future__ import annotations

import importlib.util
import io
import tarfile
from pathlib import Path
from zipfile import ZipFile

import pytest

ROOT = Path(__file__).resolve().parents[2] / 'core'


def test_runtime_requires_the_new_companion_api_version():
    import tomllib

    from packaging.requirements import Requirement

    core_version = tomllib.loads((ROOT / 'Cargo.toml').read_text())['package']['version']
    metadata = tomllib.loads((ROOT.parent / 'pyproject.toml').read_text())
    requirement = next(Requirement(value) for value in metadata['dependency-groups']['runtime']
                       if value.startswith('daecore-core'))
    assert requirement.specifier.contains(core_version)
    assert not requirement.specifier.contains('0.1.0'), 'the predecessor has an incompatible native API'


def test_every_supported_python_is_declared_in_every_place_that_names_one():
    import tomllib

    main = tomllib.loads((ROOT.parent / 'pyproject.toml').read_text(encoding='utf-8'))['project']
    native = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))
    launcher = ('3.12', '3.13', '3.14', '3.15')
    assert main['requires-python'] == '>=3.12'
    assert native['project']['requires-python'] == '>=3.14,<3.15'
    classifiers = [c.rsplit(' ', 1)[1] for c in main['classifiers'] if c.startswith('Programming Language :: Python :: 3.')]
    assert tuple(classifiers) == launcher
    assert native['tool']['cibuildwheel']['build'] == ['cp314-*']
    assert (ROOT.parent / 'src/daecore/_release/python-version').read_text(encoding='utf-8').startswith('3.14.')
    spec = importlib.util.spec_from_file_location('native_release', ROOT / 'check_release.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.PYTHONS == ('cp314',)
    assert module.python_version('0.3.0') == '0.3.0'
    assert module.python_version('0.3.0-rc.1') == '0.3.0rc1'


@pytest.fixture
def release(tmp_path):
    spec = importlib.util.spec_from_file_location('native_release', ROOT / 'check_release.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for python in ('cp314',):
        for platform in ('manylinux_2_28_x86_64', 'win_amd64', 'macosx_11_0_arm64'):
            wheel = tmp_path / f'daecore_core-0.1.0-{python}-{python}-{platform}.whl'
            suffix = 'pyd' if platform == 'win_amd64' else 'so'
            with ZipFile(wheel, 'w') as archive:
                archive.writestr('daecore_core-0.1.0.dist-info/METADATA', 'Name: daecore-core\nVersion: 0.1.0\n')
                archive.writestr('daecore_core-0.1.0.dist-info/WHEEL', f'Wheel-Version: 1.0\nTag: {python}-{python}-{platform}\n')
                archive.writestr('daecore_core-0.1.0.dist-info/licenses/NOTICE', 'notices')
                archive.writestr(f'daecore_core/_native.{suffix}', b'component')
                archive.writestr(f'daecore_core/sqlcipher/_sqlite3.{suffix}', b'component')
                archive.writestr('daecore_core/sqlcipher/dbapi2.py', b'wrapper')
                archive.writestr('daecore_core/licenses/attribution.json', '[]')
    paths = [ROOT / name for name in ('Cargo.toml', 'Cargo.lock', 'rust-toolchain.toml', 'pyproject.toml', 'LICENSE', 'NOTICE', 'PYPI.md')]
    paths.extend(ROOT.glob('*.py'))
    paths.extend((ROOT / 'src').rglob('*.rs'))
    paths.extend((ROOT / 'python').rglob('*.py'))
    with tarfile.open(tmp_path / 'daecore_core-0.1.0.tar.gz', 'w:gz') as archive:
        for path in paths:
            body = path.read_bytes()
            info = tarfile.TarInfo('daecore_core-0.1.0/' + path.relative_to(ROOT).as_posix())
            info.size = len(body)
            archive.addfile(info, io.BytesIO(body))
    return module, tmp_path


def test_release_requires_every_platform_and_both_native_components(release):
    module, directory = release
    module.check(directory, '0.1.0')
    wheel = next(directory.glob('*-win_amd64.whl'))
    wheel.unlink()
    with pytest.raises(ValueError, match='all 3 platform wheels'):
        module.check(directory, '0.1.0')


def test_release_refuses_a_platform_wheel_with_no_encryption_driver(release):
    module, directory = release
    path = next(directory.glob('*.whl'))
    with ZipFile(path) as archive:
        files = {name: archive.read(name) for name in archive.namelist() if '/_sqlite3.' not in name}
    with ZipFile(path, 'w') as archive:
        for name, body in files.items():
            archive.writestr(name, body)
    with pytest.raises(ValueError, match='two native components'):
        module.check(directory, '0.1.0')


def test_release_refuses_a_renamed_wheel_with_different_tags(release):
    module, directory = release
    path = next(directory.glob('*-win_amd64.whl'))
    path.rename(path.with_name(path.name.replace('win_amd64', 'win_arm64')))
    with pytest.raises(ValueError, match='tags differ'):
        module.check(directory, '0.1.0')


def test_release_refuses_an_unsupported_macos_architecture(release):
    module, directory = release
    path = next(directory.glob('*macosx_11_0_arm64.whl'))
    with ZipFile(path) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    wheel = next(name for name in files if name.endswith('/WHEEL'))
    files[wheel] = files[wheel].replace(b'arm64', b'universal2')
    changed = path.with_name(path.name.replace('arm64', 'universal2'))
    with ZipFile(changed, 'w') as archive:
        for name, body in files.items():
            archive.writestr(name, body)
    path.unlink()
    with pytest.raises(ValueError, match='unexpected or repeated'):
        module.check(directory, '0.1.0')


@pytest.mark.parametrize('damage', ['missing', 'symlink', 'changed'])
def test_release_checks_actual_source_members(release, damage):
    module, directory = release
    path = next(directory.glob('*.tar.gz'))
    target = 'daecore_core-0.1.0/src/scoring.rs'
    with tarfile.open(path) as archive:
        entries = [(member, archive.extractfile(member).read()) for member in archive.getmembers()]
    with tarfile.open(path, 'w:gz') as archive:
        for member, body in entries:
            if member.name == target:
                if damage == 'missing':
                    continue
                if damage == 'symlink':
                    member.type = tarfile.SYMTYPE
                    member.linkname = 'index.rs'
                    member.size = 0
                    body = b''
                else:
                    body += b'// changed after the release\n'
                    member.size = len(body)
            archive.addfile(member, io.BytesIO(body))
    with pytest.raises(ValueError, match='source archive'):
        module.check(directory, '0.1.0')


@pytest.mark.parametrize('extra', ['maturin.py', 'setuptools/__init__.py', 'python/extra.pth', '../escape.py'])
def test_release_refuses_unbound_source_archive_members(release, extra):
    module, directory = release
    path = next(directory.glob('*.tar.gz'))
    with tarfile.open(path) as archive:
        entries = [(member, archive.extractfile(member).read()) for member in archive.getmembers()]
    with tarfile.open(path, 'w:gz') as archive:
        for member, body in entries:
            archive.addfile(member, io.BytesIO(body))
        added = tarfile.TarInfo('daecore_core-0.1.0/' + extra)
        body = b'executable input outside the approved source inventory'
        added.size = len(body)
        archive.addfile(added, io.BytesIO(body))
    with pytest.raises(ValueError, match='unexpected source archive'):
        module.check(directory, '0.1.0')


def test_release_accepts_bound_optional_source_metadata_and_directories(release):
    module, directory = release
    path = next(directory.glob('*.tar.gz'))
    with tarfile.open(path) as archive:
        entries = [(member, archive.extractfile(member).read()) for member in archive.getmembers()]
    prefix = 'daecore_core-0.1.0/'
    with tarfile.open(path, 'w:gz') as archive:
        for name in (prefix, prefix + 'src/'):
            info = tarfile.TarInfo(name)
            info.type = tarfile.DIRTYPE
            archive.addfile(info)
        for member, body in entries:
            archive.addfile(member, io.BytesIO(body))
        for name, body in {'.gitignore': (ROOT / '.gitignore').read_bytes(),
                           'CHANGELOG.md': (ROOT / 'CHANGELOG.md').read_bytes(),
                           'PKG-INFO': b'Metadata-Version: 2.4\nName: daecore-core\nVersion: 0.1.0\n'}.items():
            info = tarfile.TarInfo(prefix + name)
            info.size = len(body)
            archive.addfile(info, io.BytesIO(body))
    module.check(directory, '0.1.0')


def test_the_source_archive_is_checked_alone_before_any_wheel_exists(release):
    module, directory = release
    for wheel in directory.glob('*.whl'):
        wheel.unlink()
    module.check_source_only(directory, '0.1.0')
    (directory / 'daecore_core-0.1.1.tar.gz').write_bytes(b'')
    with pytest.raises(ValueError, match='expected one source archive, found 2'):
        module.check_source_only(directory, '0.1.0')


def test_a_push_checks_the_complete_set_without_a_tag(release, monkeypatch, capsys):
    """Without a tag the check reads the version from the tree, so it runs before any release exists."""
    module, directory = release
    monkeypatch.setattr(module, 'python_version', lambda cargo_version: '0.1.0')
    module.main([str(directory)])
    assert 'All native release artifacts passed.' in capsys.readouterr().out
    next(directory.glob('*win_amd64.whl')).unlink()
    with pytest.raises(ValueError, match='release needs all 3 platform wheels'):
        module.main([str(directory)])
    with pytest.raises(SystemExit):
        module.main([str(directory), '--tag', 'core-v0.0.0-not-this-version'])


def test_core_ci_builds_the_same_wheels_consumed_by_source_ci():
    import yaml

    workflow = yaml.safe_load((ROOT.parent / '.github/workflows/core-build.yml').read_text())
    platforms = workflow[True]['workflow_call']['inputs']['platforms']['default']
    assert set(yaml.safe_load(platforms)) == {
        'ubuntu-latest', 'windows-latest', 'macos-latest',
    }
    for job in workflow['jobs'].values():
        assert 'environment' not in job and 'permissions' not in job
        assert not job.get('continue-on-error')
