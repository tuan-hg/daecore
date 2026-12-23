"""A managed runtime downloads only the files it keeps from large packages, and every one of them is checked.

The real installer runs against a package index on this computer.
"""
from __future__ import annotations

import hashlib
import os
import random
import shutil
import subprocess
import sys
import zipfile
from types import SimpleNamespace

import pytest

from daecore import package_install, partial_packages
from daecore.subprocesses import no_window_kwargs
from tests._helpers.package_index import package_index
from tests._helpers.wheels import minimal_wheel

NOISE = random.Random(1223).randbytes(200_000).hex()
KEPT = {'large/kept.txt': 'kept' * 9000, 'large/lib/also-kept.txt': NOISE[:70_000]}
LEFT_OUT = {'large/unused.txt': NOISE, 'large/unused/one.txt': NOISE[::-1]}
UNUSED = {'large': ('large/unused.txt', 'large/unused/')}
# The files to keep are about 35 KB of a package of 470.
LITTLE = 60_000


@pytest.fixture
def release(tmp_path, monkeypatch):
    """A release that uses one package in part and one whole, and the index that has both."""
    from daecore.daemon.runtime import enroll_runtime

    if package_install.uv_executable(sys.executable) is None:
        pytest.skip('prepared runtime has no uv')
    wheels, lists, home = tmp_path / 'wheels', tmp_path / 'lists', tmp_path / 'home'
    lists.mkdir()
    large = minimal_wheel(wheels, 'large', '1.0', files={**KEPT, **LEFT_OUT}, compression=zipfile.ZIP_DEFLATED)
    built = [large, minimal_wheel(wheels, 'whole', '2.0')]
    (lists / 'overlay-cuda.lock').write_text(''.join(
        f'{name}=={version} \\\n    --hash=sha256:{hashlib.sha256(wheel.read_bytes()).hexdigest()}\n'
        for wheel in built for name, version in [wheel.name.split('-')[:2]]), encoding='utf-8')
    (lists / 'runtime.lock').write_text('', encoding='utf-8')
    with zipfile.ZipFile(large) as archive:
        record = hashlib.sha256(archive.read('large-1.0.dist-info/RECORD')).hexdigest()
    pins = lists / 'overlay-cuda.records'
    pins.write_text(f'{record}  {large.name}\n', encoding='utf-8')
    monkeypatch.setattr(package_install, 'RELEASE_LISTS', lists)
    monkeypatch.setattr(package_install, 'unused_package_files', lambda: UNUSED)
    monkeypatch.setattr(partial_packages, '_PLATFORM_TAGS', {sys.platform: 'any'})
    monkeypatch.setattr(partial_packages.time, 'sleep', lambda _seconds: None)
    monkeypatch.setenv('DAECORE_HOME', str(home))
    for name in ('UV_CACHE_DIR', 'UV_OFFLINE', 'UV_NO_INDEX', 'UV_FIND_LINKS'):
        monkeypatch.delenv(name, raising=False)

    def install(name, environment=None):
        runtime = environment or home / 'runtime' / f'daecore-{name}'
        package_install.create_runtime(runtime, initialize=None if environment else enroll_runtime)
        python = str(package_install.runtime_executable(runtime, 'python'))
        package_install.install_overlay(python, 'cuda')
        [kept] = [path for path in runtime.rglob('kept.txt') if 'lib64' not in path.parts]
        return SimpleNamespace(runtime=runtime, python=python, site=kept.parent.parent)

    with package_index(wheels) as index:
        monkeypatch.setenv('UV_DEFAULT_INDEX', index.url)
        yield SimpleNamespace(index=index, install=install, home=home, pins=pins, large=large,
                              cache=home / 'runtime' / package_install.PACKAGE_CACHE_NAME)


def _files(installed):
    return {name: (installed.site / name).read_text(encoding='utf-8')
            for name in (*KEPT, *LEFT_OUT) if (installed.site / name).exists()}


def _stored(release):
    return release.cache / package_install._FETCHED_FILES / release.large.stem


def test_only_the_files_a_runtime_keeps_leave_the_index(release, capsys):
    new = release.install('new')
    assert _files(new) == KEPT
    assert (new.site / 'whole/__init__.py').is_file()
    assert release.index.sent[release.large.name] < LITTLE < release.large.stat().st_size // 7
    # uv sees a complete installation, so neither a check nor a later install brings the rest.
    subprocess.run([package_install.require_uv(new.python), 'pip', 'check', '--python', new.python], check=True,
                   capture_output=True, **no_window_kwargs())
    package_install.install_overlay(new.python, 'cuda')
    assert _files(new) == KEPT and not package_install.holds_unused_files(new.runtime)
    assert 'whole packages' not in capsys.readouterr().err


def test_the_next_runtime_takes_the_files_from_the_cache(release):
    first = release.install('first')
    release.index.sent.clear()
    second = release.install('second')
    assert _files(second) == KEPT and not release.index.sent[release.large.name]
    assert all((first.site / name).samefile(second.site / name) for name in KEPT)


def test_a_damaged_file_in_the_cache_is_fetched_again(release):
    first = release.install('first')
    release.index.sent.clear()
    damaged = _stored(release) / 'large/kept.txt'
    damaged.write_text('damaged', encoding='utf-8')  # the first runtime shares this file
    assert _files(first)['large/kept.txt'] == 'damaged'
    assert _files(release.install('second')) == KEPT
    assert 0 < release.index.sent[release.large.name] < len(KEPT['large/lib/also-kept.txt'])


def test_a_package_uv_already_has_is_not_fetched(release):
    pins = release.pins.read_bytes()
    release.pins.unlink()
    release.install('older')
    assert release.index.sent[release.large.name] >= release.large.stat().st_size
    release.index.sent.clear()
    release.pins.write_bytes(pins)
    assert _files(release.install('newer')) == KEPT
    assert not release.index.sent[release.large.name] and not _stored(release).exists()


def _fill_the_disk_after_one_file(monkeypatch):
    link = os.link

    def full(_source, _target, **_options):
        raise OSError('the disk is full')

    def last(source, target):
        link(source, target)
        monkeypatch.setattr(os, 'link', full)

    monkeypatch.setattr(os, 'link', last)
    monkeypatch.setattr(shutil, 'copyfile', full)


def _pin(release, wheel):
    release.pins.write_text(f'{"0" * 64}  {wheel}\n', encoding='utf-8')


# What goes wrong, and the reason the operator reads.
PROBLEMS = {
    'the index sends whole files only': (
        lambda release, _patch: setattr(release.index, 'sends_parts', False), 'does not send parts of a file'),
    'another list of files is pinned': (
        lambda release, _patch: _pin(release, release.large.name), 'RECORD does not match its digest'),
    'another version is pinned': (
        lambda release, _patch: _pin(release, 'large-0.9-py3-none-any.whl'), 'large-0.9-py3-none-any.whl'),
    'the time is up': (
        lambda _release, patch: patch.setattr(package_install, '_RESTORE_SECONDS', -1), 'took too long to download'),
    'the installation stops halfway': (
        lambda _release, patch: _fill_the_disk_after_one_file(patch), 'the disk is full'),
}


@pytest.mark.parametrize('problem', PROBLEMS)
def test_whole_packages_are_downloaded_when_single_files_cannot_be(release, monkeypatch, capsys, problem):
    arrange, reason = PROBLEMS[problem]
    arrange(release, monkeypatch)
    new = release.install('new')
    assert _files(new) == KEPT and not package_install.holds_unused_files(new.runtime)
    assert release.index.sent[release.large.name] >= release.large.stat().st_size
    note = capsys.readouterr().err
    assert 'whole packages are downloaded' in note and reason in note


def test_a_file_that_is_not_the_listed_one_never_reaches_a_runtime(release):
    with zipfile.ZipFile(release.large) as archive:
        contents = {name: archive.read(name) for name in archive.namelist()}
    contents['large/kept.txt'] = b'something else'
    with zipfile.ZipFile(release.large, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, data in contents.items():
            archive.writestr(name, data)
    with pytest.raises(RuntimeError, match='[Hh]ash'):
        release.install('new')
    assert not list(release.home.rglob('kept.txt'))


def test_a_broken_connection_is_tried_again(release, capsys):
    release.index.broken_answers = 2
    assert _files(release.install('new')) == KEPT
    assert release.index.sent[release.large.name] < 2 * LITTLE
    assert 'whole packages' not in capsys.readouterr().err


def test_a_device_that_needs_the_other_files_still_gets_them(release):
    new = release.install('new')
    assert package_install.restore_unused_files(new.runtime)
    assert _files(new) == {**KEPT, **LEFT_OUT}


def test_an_environment_someone_else_made_gets_whole_packages(release, tmp_path, monkeypatch):
    monkeypatch.setenv('UV_CACHE_DIR', str(tmp_path / 'operator-cache'))
    assert _files(release.install('own', environment=tmp_path / 'elsewhere/environment')) == {**KEPT, **LEFT_OUT}


def test_cleanup_removes_the_files_once_no_runtime_uses_them(release, monkeypatch):
    monkeypatch.setattr(package_install, '_UNUSED_CACHE_BUDGET', 60_000)
    new = release.install('new')
    package_install.collect_package_cache(release.home)
    assert _stored(release).is_dir()
    shutil.rmtree(new.runtime)
    package_install.collect_package_cache(release.home)
    assert not _stored(release).exists()
