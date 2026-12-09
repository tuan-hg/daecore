"""Trial tool, removed with trials.yml: does setup's WMI start broker work in the verifier's environment?

Setup starts the service through ``Win32_Process.Create`` when it runs inside a Job Object, as every step of
a hosted runner does. With the runner's own environment that request works; inside the verifier, setup's
start request was never picked up. The verifier gives setup a minimal environment and a new, empty user
profile, and the product discards the request's PowerShell output and stops it after 10 seconds. This times
the product's own PowerShell request in both environments with its output shown, then runs the product's
start path in the verifier's environment with a harmless child in place of the service. It always exits 0
once it has run: it measures.
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import tempfile
import time
import traceback
import winreg
from contextlib import contextmanager
from ctypes import wintypes
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))

from installation_verifier.sandbox import child_env  # noqa: E402

CHILD = ("import os, sys; open(sys.argv[1], 'w').write("
         "f'pid {os.getpid()} user {os.environ.get(\"USERNAME\")} variables {len(os.environ)}')")
SYSTEM_ROOT = os.environ.get('SystemRoot', r'C:\Windows')
POWERSHELL = SYSTEM_ROOT + r'\System32\WindowsPowerShell\v1.0\powershell.exe'
# What WMI creates in the timed requests: nothing of Daecore's.
HARMLESS = subprocess.list2cmdline([SYSTEM_ROOT + r'\System32\cmd.exe', '/c', 'exit', '0'])


def in_job() -> bool:
    inside = wintypes.BOOL()
    ctypes.windll.kernel32.IsProcessInJob(wintypes.HANDLE(-1), None, ctypes.byref(inside))
    return bool(inside.value)


def sandbox_environment(root: Path) -> dict[str, str]:
    """The environment the verifier gives setup, for a new sandbox under ``root``."""
    profile = root / 'profile'
    for folder in (root / 'bin', root / 'home', root / 'models', root / 'pipx', root / 'tmp',
                   profile / 'Local', profile / 'Roaming', root / 'control'):
        folder.mkdir(parents=True, exist_ok=True)
    return child_env(SimpleNamespace(
        bin_dir=root / 'bin', home=root / 'home', models_home=root / 'models', port=1, pipx_home=root / 'pipx',
        root=root, temp=root / 'tmp', profile=profile, control=root / 'control'))


@contextmanager
def environment_of(env: dict[str, str]):
    saved = dict(os.environ)
    os.environ.clear()
    os.environ.update(env)
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(saved)


def module_roots(_folder: Path) -> None:
    key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'SYSTEM\CurrentControlSet\Control\Session Manager\Environment')
    machine = winreg.QueryValueEx(key, 'PSModulePath')[0]
    print('PSModulePath in this step:', 'set' if 'PSModulePath' in os.environ else 'not set')
    for root in [part for part in os.path.expandvars(machine).split(';') if part]:
        manifests = sum(1 for _ in Path(root).glob('*/*.psd1')) + sum(1 for _ in Path(root).glob('*/*/*.psd1'))
        print(f'machine module root {root}: {manifests} module manifests')


def timed_requests(folder: Path) -> None:
    from daecore.relay_support import environment
    from daecore.relay_support.spawn_broker import _spawn_broker_invocation

    cases = [('runner environment', environment.child_environment()),
             ('verifier environment, new profile', sandbox_environment(folder / 'timed-a')),
             ('verifier environment, same profile', sandbox_environment(folder / 'timed-a')),
             ('verifier environment, new profile', sandbox_environment(folder / 'timed-b'))]
    for label, env in cases:
        with environment_of(env):
            command, request_env = _spawn_broker_invocation(POWERSHELL, HARMLESS)
        started = time.monotonic()
        try:
            done = subprocess.run(command, env=request_env, capture_output=True, text=True, timeout=180,
                                  stdin=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)
            outcome = f'exit {done.returncode}'
            # PowerShell reports progress as CLIXML on stderr; the errors are the lines outside it.
            errors = [line for line in (done.stdout + done.stderr).splitlines()
                      if line.strip() and not line.startswith(('#< CLIXML', '<Objs'))]
        except subprocess.TimeoutExpired:
            outcome, errors = 'still running after 180 seconds', []
        print(f'{label}: {time.monotonic() - started:.1f} s, {outcome} (the product stops it after 10 s)')
        for line in errors[-12:]:
            print('   ', line[:300])


def product_path_in_sandbox(folder: Path) -> None:
    from daecore.relay_support import startup

    env = sandbox_environment(folder / 'product')
    marker = folder / 'product-child.txt'
    boot = folder / 'product-boot.log'
    started = time.monotonic()
    with environment_of(env):
        accepted, attempt = startup.spawn_daemon_process(
            [sys._base_executable, '-c', CHILD, str(marker)], env=dict(env), cwd=str(folder),
            boot_log=boot.open('ab'))
    print(f'product start path, verifier environment: accepted {accepted}, attempt {attempt!r}, '
          f'{time.monotonic() - started:.1f} s')
    deadline = time.monotonic() + 30
    while not marker.exists() and time.monotonic() < deadline:
        time.sleep(0.25)
    print('the child it started wrote:',
          marker.read_text(encoding='utf-8', errors='replace') if marker.exists() else None)
    print('boot log:', boot.read_text(encoding='utf-8', errors='replace').strip() or '(empty)')
    relay = Path(env['DAECORE_HOME']) / 'relay'
    print('broker files left:', sorted(path.name for path in relay.iterdir()) if relay.exists() else '(none)')


def main() -> None:
    if os.name != 'nt':
        raise SystemExit('the start broker probe runs on Windows only')
    print('this probe runs inside a Job Object:', in_job())
    folder = Path(tempfile.mkdtemp(prefix='broker-probe-'))
    for check in (module_roots, timed_requests, product_path_in_sandbox):
        try:
            check(folder)
        except Exception:  # noqa: BLE001 - a measurement prints every failure and goes on to the next check
            print(f'{check.__name__} raised:')
            traceback.print_exc(file=sys.stdout)


main()
