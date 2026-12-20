"""Isolate strong-key providers on disposable hosted runners."""
from __future__ import annotations

import os
import secrets
import shlex
import subprocess
import sys
from pathlib import Path

from installation_verifier.linux_keyring import LinuxKeyring


def _hosted(system):
    return (sys.platform == system and os.environ.get('GITHUB_ACTIONS') == 'true'
            and os.environ.get('RUNNER_ENVIRONMENT') == 'github-hosted')


def require_linux_session() -> str:
    """The workflow starts a fresh bus with dbus-run-session for this verifier only."""
    address = os.environ.get('DBUS_SESSION_BUS_ADDRESS', '')
    if not _hosted('linux') or not address.startswith('unix:'):
        raise RuntimeError('--linux-keyring requires a private D-Bus session on a GitHub-hosted Linux runner')
    return address


def start_linux_keyring(root: Path, *, environment: dict[str, str]) -> LinuxKeyring:
    """Unlock a fresh GNOME keyring. Its private session ends when the verifier exits."""
    address = require_linux_session()
    root = root.resolve(strict=True)
    for variable in ('HOME', 'XDG_DATA_HOME'):
        if not Path(environment[variable]).resolve().is_relative_to(root):
            raise RuntimeError('keyring data must stay inside the sandbox')
    runtime = root / 'keyring'
    runtime.mkdir(mode=0o700)
    session = {
        'DBUS_SESSION_BUS_ADDRESS': address,
        'XDG_RUNTIME_DIR': str(runtime),
        'PYTHON_KEYRING_BACKEND': 'keyring.backends.SecretService.Keyring',
    }
    return LinuxKeyring(environment, session)


def require_disposable_mac() -> None:
    if not _hosted('darwin'):
        raise RuntimeError('--macos-keychain requires a disposable GitHub-hosted macOS runner')


def _security(*arguments: str, environment: dict[str, str]) -> str:
    try:
        result = subprocess.run(
            ['/usr/bin/security', *arguments], capture_output=True, text=True,
            timeout=20, check=False, env=environment, stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        # Never format a command containing the ephemeral keychain password.
        raise RuntimeError(f'security {arguments[0]} did not complete ({type(exc).__name__})') from None
    if result.returncode:
        # A fresh isolated HOME has no default. Other read failures, and
        # every failed mutation, remain fatal rather than looking absent.
        if (arguments == ('default-keychain', '-d', 'user') and result.returncode == 1
                and 'SecKeychainCopyDomainDefault user: A default keychain could not be found.' in result.stderr):
            return ''
        raise RuntimeError(f'security {arguments[0]} failed (exit {result.returncode})')
    return result.stdout


class DisposableKeychain:
    """One owned keychain; cleanup is idempotent and verifies restoration."""

    def __init__(self, root: Path, *, environment: dict[str, str]):
        require_disposable_mac()
        root = root.resolve(strict=True)
        self._environment = dict(environment)
        home = Path(self._environment['HOME']).resolve(strict=True)
        if not home.is_relative_to(root):
            raise RuntimeError('keychain preferences must stay inside the sandbox home')
        (home / 'Library/Keychains').mkdir(parents=True, exist_ok=True)
        (home / 'Library/Preferences').mkdir(parents=True, exist_ok=True)
        self.path = root / 'qualification.keychain-db'
        if self.path.exists():
            raise RuntimeError('the qualification keychain already exists')
        self.original_default = self._preference('default-keychain')
        self.original_search = self._preference('list-keychains')
        self.closed = False
        self.created = False
        password = secrets.token_hex(32)
        try:
            self._run('create-keychain', '-p', password, str(self.path))
            self.created = True
            self._run('set-keychain-settings', '-lut', '21600', str(self.path))
            self._run('unlock-keychain', '-p', password, str(self.path))
            self._run('list-keychains', '-d', 'user', '-s', str(self.path))
            self._run('default-keychain', '-d', 'user', '-s', str(self.path))
            if any(self._preference(key) != [str(self.path)] for key in ('default-keychain', 'list-keychains')):
                raise RuntimeError('the disposable keychain did not become the exclusive user keychain')
        except BaseException:
            self.close()
            raise

    def _run(self, *arguments: str) -> str:
        return _security(*arguments, environment=self._environment)

    def _preference(self, command):
        return shlex.split(self._run(command, '-d', 'user'))

    def child_backend(self) -> str:
        if self.closed:
            raise RuntimeError('the disposable keychain is no longer active')
        return 'keyring.backends.macOS.Keyring'

    def close(self) -> None:
        if self.closed:
            return
        failures = []
        preferences = (
            ('default-keychain', self.original_default), ('list-keychains', self.original_search),
        )
        for command, original in preferences:
            try:
                self._run(command, '-d', 'user', '-s', *original)
            except RuntimeError as exc:
                failures.append(str(exc))
        if failures:
            raise RuntimeError('; '.join(failures))
        self._remove_owned()
        self._verify_restored(preferences)
        self.closed = True

    def _remove_owned(self):
        if self.created:
            self._run('delete-keychain', str(self.path))
            if self.path.exists():
                raise RuntimeError('the disposable keychain was not removed')
            self.created = False

    def _verify_restored(self, preferences):
        # An unset preference may still select our keychain until it is gone.
        failures = []
        for command, original in preferences:
            observed = self._preference(command)
            if observed != original:
                failures.append(f'{command} restoration did not read back '
                                f'(expected {len(original)}, observed {len(observed)}, '
                                f'owned_keychain={str(self.path) in observed})')
        if failures:
            raise RuntimeError('; '.join(failures))
