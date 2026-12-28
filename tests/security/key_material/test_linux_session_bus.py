"""An agent app that starts Daecore without the session bus's address does not lock its memory."""
import os
import socket
import sys

import pytest

from daecore.security.key_material import _os_keychain

pytestmark = pytest.mark.skipif(sys.platform != 'linux', reason='the Secret Service is Linux only')

ADDRESS = 'DBUS_SESSION_BUS_ADDRESS'


@pytest.fixture
def runtime_folder(tmp_path, monkeypatch, fake_keyring):
    monkeypatch.setenv(ADDRESS, 'left by the desktop')
    monkeypatch.setenv('XDG_RUNTIME_DIR', str(tmp_path))
    monkeypatch.chdir(tmp_path)  # A socket's path is short, so the test binds a relative one.
    return tmp_path


def test_a_missing_address_is_found_in_the_runtime_folder(runtime_folder, monkeypatch):
    monkeypatch.delenv(ADDRESS)
    with socket.socket(socket.AF_UNIX) as bus:
        bus.bind('bus')
        assert _os_keychain.available()
    assert os.environ[ADDRESS] == f'unix:path={runtime_folder / "bus"}'


def test_an_address_the_app_passed_on_is_kept(runtime_folder):
    with socket.socket(socket.AF_UNIX) as bus:
        bus.bind('bus')
        _os_keychain.available()
    assert os.environ[ADDRESS] == 'left by the desktop'


def test_nothing_is_named_without_a_bus(runtime_folder, monkeypatch):
    monkeypatch.delenv(ADDRESS)
    (runtime_folder / 'bus').write_text('not a socket')
    _os_keychain.available()
    assert ADDRESS not in os.environ


def test_a_folder_of_another_user_is_passed_over(runtime_folder, monkeypatch):
    def refuse(_path):
        raise PermissionError

    monkeypatch.delenv(ADDRESS)
    monkeypatch.setattr('pathlib.Path.is_socket', refuse)
    _os_keychain.available()
    assert ADDRESS not in os.environ
