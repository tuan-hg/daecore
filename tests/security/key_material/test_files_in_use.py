"""A file that cannot be read right now says nothing about the key: Daecore must not call the right key wrong."""
from __future__ import annotations

import contextlib
import os
import sys
import threading
from types import SimpleNamespace

import pytest

from daecore.security import key_material as km

pytestmark = pytest.mark.usefixtures('key_material_provision_authority')


def _seal(path, key: bytes):
    from daecore.storage.database import open_encrypted_db

    path.parent.mkdir(parents=True, exist_ok=True)
    connection = open_encrypted_db(path, key)
    connection.execute('CREATE TABLE probe (id INTEGER PRIMARY KEY)')
    connection.commit()
    connection.close()
    return path


@contextlib.contextmanager
def _held(path):
    """Another program holds the file and shares nothing, as a backup tool or virus scanner can."""
    if sys.platform != 'win32':
        if os.geteuid() == 0:
            pytest.skip('the superuser reads every file')
        path.chmod(0)
        try:
            yield
        finally:
            path.chmod(0o600)
        return
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel32.CreateFileW.restype = wintypes.HANDLE
    kernel32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                                     wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel32.CreateFileW(str(path), 0x80000000, 0, None, 3, 0x80, None)
    assert handle != wintypes.HANDLE(-1).value, ctypes.get_last_error()
    try:
        yield
    finally:
        kernel32.CloseHandle(handle)


@pytest.fixture
def home(isolated_home, keychain_only):
    """A home with one memory store and two index files, all sealed under its key."""
    master = km.bootstrap_master().key
    return SimpleNamespace(
        path=isolated_home, master=master, writes=keychain_only.writes, config=SimpleNamespace(index_path=isolated_home / 'index.db'),
        store=_seal(isolated_home / 'projects/default/store.enc', km.derive_project_key(master, 'default')),
        old_index=_seal(isolated_home / 'index.db.gen-0001', km.derive_index_key(master)),
        index=_seal(isolated_home / 'index.db.gen-0002', km.derive_index_key(master)),
    )


def test_an_index_file_that_a_new_index_replaces_meanwhile_changes_nothing(home, monkeypatch):
    from daecore.security.key_material import _proof

    listed = _proof.witnesses

    def then_replaced(*args):
        found = listed(*args)
        home.old_index.unlink()
        return found

    monkeypatch.setattr(_proof, 'witnesses', then_replaced)
    assert km.resolve_master(config=home.config).key == home.master


@pytest.mark.parametrize('call', ['resolve', 'validate'])
def test_files_that_another_program_holds_are_named_and_the_key_is_not_blamed(home, call):
    check = {'resolve': lambda: km.resolve_master(config=home.config).key,
             'validate': lambda: km.validate_master(home.master, home.config)}[call]
    with _held(home.store), _held(home.old_index), _held(home.index):
        with pytest.raises(km.KeyMaterialBusyError) as caught:
            check()
    said = str(caught.value)
    assert 'cannot be read right now' in said and str(home.path) in said
    assert 'does not open' not in said and 'rejected' not in said
    assert check() in (home.master, None)


def test_a_held_file_never_lets_a_new_key_be_made(home, keychain_only):
    """The home lost its records and its key. Its files cannot be read, so nothing proves that it is new."""
    km.provider_record_path().unlink()
    keychain_only.entries.clear()
    before = len(home.writes)
    with _held(home.store), _held(home.old_index), _held(home.index):
        with pytest.raises(km.KeyMaterialUnavailableError):
            km.bootstrap_master(config=home.config)
    assert len(home.writes) == before and not km.provider_record_path().exists()


def test_a_wrong_key_is_still_called_wrong(home, keychain_only):
    for account in keychain_only.entries:
        keychain_only.entries[account] = (b'w' * 32).hex()
    with pytest.raises(km.KeyMaterialUnavailableError, match='does not open') as caught:
        km.resolve_master(config=home.config)
    assert not isinstance(caught.value, km.KeyMaterialBusyError)
    with pytest.raises(km.KeyMaterialUnavailableError, match='rejected') as caught:
        km.validate_master(b'w' * 32, home.config)
    assert not isinstance(caught.value, km.KeyMaterialBusyError)


def _startup(home):
    from daecore.daemon_process.start import DaemonStartup

    startup = DaemonStartup('127.0.0.1', 0, str(home.path / 'daemon.pid'), None)
    startup.config = home.config
    return startup


@pytest.fixture
def unlocked():
    from daecore.security import lock_state

    lock_state.clear_locked()
    yield lock_state
    lock_state.clear_locked()


def test_the_service_waits_for_a_file_that_comes_free(home, unlocked):
    startup = _startup(home)
    with contextlib.ExitStack() as held:
        held.enter_context(_held(home.store))
        released = threading.Timer(0.6, held.pop_all().close)
        released.start()
        startup._bootstrap_key()
        released.join()
    assert startup.master_key == home.master and not unlocked.snapshot().locked


def test_the_service_ends_instead_of_locking_while_a_file_stays_held(home, unlocked, monkeypatch, capsys):
    """Locked mode would refuse every request until someone restarts Daecore. An ended service starts on the next one."""
    from daecore.daemon_process import start

    monkeypatch.setattr(start, 'KEY_FILES_BUSY_SEC', 0.3)
    with _held(home.store), pytest.raises(SystemExit):
        _startup(home)._bootstrap_key()
    said = capsys.readouterr().err
    assert 'cannot read its encrypted files yet' in said and 'store.enc' in said
    assert not unlocked.snapshot().locked
