"""Exercise a Windows update over an existing managed interpreter and its worker links."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

import _daecore_entry
from daecore import __version__, relay_payload, runtime_enrollment
from daecore.daemon import runtime
from daecore.daemon.update import convergence, transaction
from daecore.document_extraction import windows_access
from daecore.operations.errors import OperationAuthorityError
from daecore.relay_support import windows_images
from daecore.subprocesses import no_window_kwargs
from tests._helpers.relay_install import bundled_runtime
from tests._helpers.runtime_targets import site_packages
from tests.daemon.test_process_names import _copy_windows_python
from tests.daemon.test_update_transaction import installation as installation
from tests.relay.contract._native import checker_program
from tests.setup.test_decoder_provision import installs as installs
from tests.setup.test_decoder_provision import runtime as reader_runtime

pytestmark = pytest.mark.skipif(sys.platform != 'win32', reason='managed Windows interpreter images')

LIBRARIES = ('python314.dll', 'python3.dll', 'vcruntime140.dll', 'vcruntime140_1.dll')


def _old_folder(base, *, linked=False):
    folder = base / 'daecore-workspace'
    folder.mkdir()
    for name in LIBRARIES:
        os.link(base / name, folder / name)
    image = windows_images.labeled_interpreter(base / 'python.exe', 'Daecore File Check')
    if linked or image is None:
        os.link(base / 'python.exe', folder / 'Daecore.exe')
    else:
        (folder / 'Daecore.exe').write_bytes(image)
    return folder


@pytest.fixture
def upgraded_base(tmp_path, monkeypatch):
    pool = tmp_path / 'managed python'
    monkeypatch.setattr(_daecore_entry, 'managed_python_root', lambda: pool)
    base = pool / 'cpython-3.14.10-windows-x86_64-none'
    base.mkdir(parents=True)
    _copy_windows_python(base / 'python.exe')
    return base


def _use_base(target, base):
    (target / 'pyvenv.cfg').write_text(f'home = {base}\n', encoding='utf-8')
    runtime_enrollment.prepare_process_names(target)


def _stage(installation, base):
    target = installation.candidate
    site = site_packages(target)
    (site / 'daecore-1.0.0.dist-info').rename(site / f'daecore-{__version__}.dist-info')
    bundled_runtime(target, program=b'new', helper=b'new', notices=b'new', checker=checker_program().read_bytes())
    for runtime_root in (installation.old, target):
        _use_base(runtime_root, base)
    assert not (base / 'daecore-workspace').exists()
    return _old_folder(base)


def _check_interpreter(base):
    selected = base / 'Daecore.exe'
    result = subprocess.run([selected, '-I', '-S', '-c', "print('ready')"], capture_output=True,
                            text=True, timeout=15, **no_window_kwargs())
    assert result.returncode == 0 and result.stdout.strip() == 'ready', result.stderr
    assert list(windows_access.descendants(base, interpreter=True))


@pytest.mark.parametrize('installation', ['bundled'], indirect=True)
@pytest.mark.parametrize('rollback', [False, True])
def test_update_cleans_the_shared_interpreter_and_can_restore_the_previous_app(
    installation, upgraded_base, monkeypatch, rollback,
):
    base = upgraded_base
    folder = _stage(installation, base)
    expected = {name: (base / name).stat() for name in LIBRARIES}
    verify = convergence.verify_candidate
    switched = []

    def verify_switch(*args, **kwargs):
        verify(*args, **kwargs)
        program = relay_payload.file_checker(site_packages(installation.candidate) / 'daecore')
        assert program.read_bytes() == checker_program().read_bytes()
        switched.append(runtime.current_target())
        if rollback:
            raise RuntimeError('test failure after activation')

    monkeypatch.setattr(convergence, 'verify_candidate', verify_switch)
    transaction._execute(installation.payload, installation.directory)
    result = json.loads((installation.directory / 'result.json').read_bytes())
    assert result['status'] == ('failed-restored' if rollback else 'committed'), result
    assert switched[0] == installation.candidate
    selected = installation.old if rollback else installation.candidate
    assert runtime.current_target() == selected
    assert Path(runtime.native_relay_command()[0]).read_bytes() == (b'old' if rollback else b'new')
    assert not folder.exists()
    for name, before in expected.items():
        after = (base / name).stat()
        assert os.path.samestat(before, after) and after.st_nlink == before.st_nlink - 1
    _check_interpreter(base)


@contextmanager
def _running(image, base):
    command = [image, '-S', '-c', "print('ready', flush=True); input()"]
    with subprocess.Popen(command, env={**os.environ, 'PYTHONHOME': str(base)}, text=True, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, **no_window_kwargs()) as process:
        try:
            assert process.stdout.readline().strip() == 'ready', process.stderr.read()
            yield process
        finally:
            process.communicate('\n', timeout=15)
        assert process.returncode == 0


@pytest.mark.parametrize('linked', [False, True])
def test_reader_accepts_the_remaining_images_on_upgrade_and_rollback(installs, runtime_replacement_authority, linked):
    with installs() as (owner, _, _):
        first, base, _ = reader_runtime(owner.home, 'first')
        _copy_windows_python(base / 'python.exe')
        runtime_enrollment.prepare_process_names(first)
        owner.select(first, first=True)
        second, _, _ = reader_runtime(owner.home, 'second')
        folder = _old_folder(base, linked=linked)
        try:
            with pytest.raises(OSError, match='unexpected decoder access link'):
                list(windows_access.descendants(base, interpreter=True))
            # With a linked worker, pythonw loads the same DLLs without running the file being removed.
            image = base / 'python.exe'
            if image.samefile(folder / 'Daecore.exe'):
                image = base / 'pythonw.exe'
            with _running(image, base) as updater:
                convergence.remove_obsolete_workers(SimpleNamespace(candidate=second, old_runtime=first))
                assert not folder.exists()
                assert updater.poll() is None
        finally:
            # Allow test profile removal even if cleanup failed.
            for name in (*LIBRARIES, 'Daecore.exe'):
                (folder / name).unlink(missing_ok=True)
        owner.select(second, first=True)
        owner.select(first, first=True)
        _check_interpreter(base)


@pytest.fixture
def cleanup(tmp_path, upgraded_base, monkeypatch, runtime_replacement_authority):
    home = tmp_path / 'home'
    monkeypatch.setenv('DAECORE_HOME', str(home))
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path / 'local'))
    target = home / 'runtime' / 'daecore-candidate'
    target.mkdir(parents=True)
    runtime_enrollment.enroll_runtime(target)
    (target / 'pyvenv.cfg').write_text(f'home = {upgraded_base}\n', encoding='utf-8')
    journal = SimpleNamespace(candidate=target, old_runtime=None)
    return lambda: convergence.remove_obsolete_workers(journal)


@pytest.mark.parametrize('linked', [False, True])
def test_busy_worker_survives_and_cleanup_can_retry(upgraded_base, cleanup, linked):
    base = upgraded_base
    folder = _old_folder(base, linked=linked)
    running = base / 'python.exe' if linked else folder / 'Daecore.exe'
    with _running(running, base) as worker:
        with pytest.raises(OSError):
            cleanup()
        assert worker.poll() is None
        assert set(os.listdir(folder)) == {*LIBRARIES, 'Daecore.exe'}
    cleanup()
    assert not folder.exists()


@pytest.mark.parametrize('wrong', ['unrelated.txt', 'Daecore.exe', 'vcruntime140_1.dll'])
def test_unrecognized_member_preserves_the_whole_folder(upgraded_base, wrong, cleanup):
    folder = _old_folder(upgraded_base)
    path = folder / wrong
    path.unlink(missing_ok=True)
    path.write_bytes(b'unrelated')
    with pytest.raises(OSError, match='unexpected files|unrecognized worker'):
        cleanup()
    assert set(os.listdir(folder)) == {*LIBRARIES, 'Daecore.exe', wrong}
    assert path.read_bytes() == b'unrelated'


def test_interrupted_cleanup_can_finish_once(upgraded_base, cleanup):
    folder = _old_folder(upgraded_base)
    (folder / 'Daecore.exe').unlink()
    (folder / 'python3.dll').unlink()
    cleanup()
    cleanup()
    assert not folder.exists()
    assert all((upgraded_base / name).stat().st_nlink == 1 for name in LIBRARIES)


def test_worker_folder_cannot_redirect_cleanup(upgraded_base, cleanup):
    import _winapi

    folder = _old_folder(upgraded_base)
    other = folder.with_name('other')
    folder.rename(other)
    _winapi.CreateJunction(str(other), str(folder))
    with pytest.raises(OSError, match='unexpected worker file type'):
        cleanup()
    assert set(os.listdir(other)) == {*LIBRARIES, 'Daecore.exe'}


def test_cleanup_requires_an_update():
    with pytest.raises(OperationAuthorityError):
        convergence.remove_obsolete_workers(SimpleNamespace(candidate=None, old_runtime=None))


def test_cleanup_uses_only_the_enrolled_pair(tmp_path, monkeypatch, runtime_replacement_authority):
    home = tmp_path / 'home'
    monkeypatch.setenv('DAECORE_HOME', str(home))
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path / 'local'))

    def stage(name, pool, *, enroll=True):
        base = pool / f'cpython-3.14.{name}-windows-x86_64-none'
        base.mkdir(parents=True)
        _copy_windows_python(base / 'python.exe')
        target = home / 'runtime' / f'daecore-{name}'
        target.mkdir(parents=True)
        if enroll:
            runtime_enrollment.enroll_runtime(target)
        _use_base(target, base)
        return target, _old_folder(base)

    managed = _daecore_entry.managed_python_root()
    first, old = stage(1, managed)
    second, new = stage(2, managed)
    personal, outside = stage(3, tmp_path / 'other')
    untracked, extra = stage(4, managed, enroll=False)
    convergence.remove_obsolete_workers(SimpleNamespace(candidate=personal, old_runtime=untracked))
    assert all(folder.exists() for folder in (old, new, outside, extra))
    convergence.remove_obsolete_workers(SimpleNamespace(candidate=second, old_runtime=first))
    assert not old.exists() and not new.exists()
    assert outside.exists() and extra.exists()
