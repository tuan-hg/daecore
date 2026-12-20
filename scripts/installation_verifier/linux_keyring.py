"""Own the private Secret Service for a disposable Linux verifier process."""
from __future__ import annotations

import atexit
import secrets
import subprocess
import time
from collections.abc import Iterator, Mapping


class LinuxKeyring(Mapping[str, str]):
    """Every verifier child inherits the session only while its original owner is alive."""

    def __init__(self, environment, session):
        env = {**environment, **session}
        self._session = session
        self._daemon = subprocess.Popen(
            ['/usr/bin/gnome-keyring-daemon', '--foreground', '--unlock', '--components=secrets'],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env,
            start_new_session=True,
        )
        try:
            with self._daemon.stdin as stream:
                stream.write(secrets.token_hex(32).encode())
            self._wait_for_owner(env)
        except BaseException:
            self.close()
            raise
        atexit.register(self.close)

    def _require_running(self):
        code = self._daemon.poll()
        if code is not None:
            raise RuntimeError(f'private Linux keyring exited (status {code}). '
                               'The verifier cannot safely continue with a replacement keyring.')

    def _wait_for_owner(self, env):
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            self._require_running()
            # Asking the bus for the owner cannot activate another Secret Service.
            owner = subprocess.run(
                ['/usr/bin/dbus-send', '--session', '--print-reply=literal', '--dest=org.freedesktop.DBus',
                 '/org/freedesktop/DBus', 'org.freedesktop.DBus.GetConnectionUnixProcessID',
                 'string:org.freedesktop.secrets'],
                capture_output=True, text=True, env=env, timeout=3, check=False,
            )
            if owner.returncode == 0:
                if owner.stdout.split()[-1:] != [str(self._daemon.pid)]:
                    raise RuntimeError('another process owns the private Linux keyring service')
                return
            try:
                self._daemon.wait(timeout=0.1)
            except subprocess.TimeoutExpired:
                continue
        raise RuntimeError('the private Linux keyring did not acquire Secret Service on its session bus')

    def __iter__(self) -> Iterator[str]:
        self._require_running()
        return iter(self._session)

    def __len__(self) -> int:
        return len(self._session)

    def __getitem__(self, key):
        self._require_running()
        return self._session[key]

    def close(self):
        atexit.unregister(self.close)
        if self._daemon.poll() is not None:
            return
        self._daemon.terminate()
        try:
            self._daemon.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._daemon.kill()
            self._daemon.wait(timeout=5)
