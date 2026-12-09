"""Trial tool, removed with trials.yml: can setup's WMI start broker create a process on this machine?

Setup starts the service through ``Win32_Process.Create`` when it runs inside a Job Object, as every step of
a hosted runner does, and on the hosted Windows runner the service never appeared. This makes the same WMI
request with its output shown, then runs the product's own start path with a harmless child in place of the
service, and prints what each did. It always exits 0 once it has run: it measures.
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import tempfile
import time
import traceback
from ctypes import wintypes
from pathlib import Path

# The request Daecore's broker sends, with its child's command line in PROBE_COMMAND.
WMI_REQUEST = (
    "$ErrorActionPreference='Stop';"
    "$s=New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly "
    "-Property @{CreateFlags=[uint32]134218240;ShowWindow=[uint16]0;ErrorMode=[uint16]26};"
    "$r=Invoke-CimMethod -ClassName Win32_Process -MethodName Create "
    "-Arguments @{CommandLine=$env:PROBE_COMMAND;ProcessStartupInformation=$s};"
    "'ReturnValue ' + $r.ReturnValue; 'ProcessId ' + $r.ProcessId"
)
CHILD = ("import os, sys; open(sys.argv[1], 'w').write("
         "f'pid {os.getpid()} user {os.environ.get(\"USERNAME\")} variables {len(os.environ)}')")


def in_job() -> bool:
    inside = wintypes.BOOL()
    ctypes.windll.kernel32.IsProcessInJob(wintypes.HANDLE(-1), None, ctypes.byref(inside))
    return bool(inside.value)


def child_command(marker: Path) -> list[str]:
    return [sys._base_executable, '-c', CHILD, str(marker)]


def written(marker: Path, seconds: float = 30) -> str | None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if marker.exists():
            return marker.read_text(encoding='utf-8', errors='replace')
        time.sleep(0.25)
    return None


def raw_request(folder: Path) -> None:
    marker = folder / 'raw-child.txt'
    env = {**os.environ, 'PROBE_COMMAND': subprocess.list2cmdline(child_command(marker))}
    done = subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', WMI_REQUEST],
                          env=env, capture_output=True, text=True, timeout=120)
    print(f'raw WMI request: exit {done.returncode}')
    print(done.stdout.strip() or '(no output)')
    print(done.stderr.strip() or '(no errors)')
    print('the child it created wrote:', written(marker))


def product_path(folder: Path) -> None:
    home = folder / 'home'
    home.mkdir()
    os.environ['DAECORE_HOME'] = str(home)
    from daecore.relay_support import startup

    marker = folder / 'product-child.txt'
    boot = folder / 'boot.log'
    accepted, attempt = startup.spawn_daemon_process(
        child_command(marker), env=dict(os.environ), cwd=str(folder), boot_log=boot.open('ab'))
    print(f'product start path: accepted {accepted}, attempt {attempt!r}')
    print('the child it started wrote:', written(marker))
    print('boot log:', boot.read_text(encoding='utf-8', errors='replace').strip() or '(empty)')
    relay = home / 'relay'
    print('broker files left:', sorted(path.name for path in relay.iterdir()) if relay.exists() else '(none)')


def main() -> None:
    if os.name != 'nt':
        raise SystemExit('the start broker probe runs on Windows only')
    print('this probe runs inside a Job Object:', in_job())
    folder = Path(tempfile.mkdtemp(prefix='broker-probe-'))
    for check in (raw_request, product_path):
        try:
            check(folder)
        except Exception:  # noqa: BLE001 - a measurement prints every failure and goes on to the next check
            print(f'{check.__name__} raised:')
            traceback.print_exc(file=sys.stdout)


main()
