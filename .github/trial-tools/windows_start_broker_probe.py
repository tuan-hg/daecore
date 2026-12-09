"""Trial tool, removed with trials.yml: why setup's WMI start request is slow in the verifier's environment.

Setup starts the service through ``Win32_Process.Create`` when it runs inside a Job Object, as every step of
a hosted runner does. It makes that request through PowerShell, discards PowerShell's output and stops it
after 10 seconds. On the hosted runner the request took 0.5 seconds in the runner's own environment and 17
to 25 seconds in the minimal environment the verifier gives setup, even with a warm user profile. This times
each step of the request inside PowerShell, in the runner's environment, in the verifier's, and in the
verifier's with groups of the runner's variables added back, and lists the variables the verifier leaves out
by name. The child WMI creates is a harmless ``cmd /c exit 0``. It always exits 0 once it has run: it measures.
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
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))

from installation_verifier.sandbox import child_env  # noqa: E402

SYSTEM_ROOT = os.environ.get('SystemRoot', r'C:\Windows')
POWERSHELL = SYSTEM_ROOT + r'\System32\WindowsPowerShell\v1.0\powershell.exe'
HARMLESS = subprocess.list2cmdline([SYSTEM_ROOT + r'\System32\cmd.exe', '/c', 'exit', '0'])
# The product's request, in its order, with a time stamp after each step.
TIMED_REQUEST = (
    "$w=[Diagnostics.Stopwatch]::StartNew();$ErrorActionPreference='Stop';"
    "'started ' + $w.Elapsed.TotalSeconds.ToString('0.0');"
    "Import-Module CimCmdlets;"
    "'module ' + $w.Elapsed.TotalSeconds.ToString('0.0');"
    "$s=New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly "
    "-Property @{CreateFlags=[uint32]134218240;ShowWindow=[uint16]0;ErrorMode=[uint16]26};"
    "'startup ' + $w.Elapsed.TotalSeconds.ToString('0.0');"
    "$r=Invoke-CimMethod -ClassName Win32_Process -MethodName Create "
    "-Arguments @{CommandLine=$env:PROBE_COMMAND;ProcessStartupInformation=$s};"
    "'created ' + $w.Elapsed.TotalSeconds.ToString('0.0') + ' returned ' + $r.ReturnValue"
)
# Variables the verifier sets for its own reasons; the runner's values never replace them here.
REDIRECTED = {'PATH', 'USERPROFILE', 'LOCALAPPDATA', 'APPDATA', 'HOMEDRIVE', 'HOMEPATH', 'TEMP', 'TMP',
              'TMPDIR', 'PYTHONPATH'}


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


def timed(label: str, env: dict[str, str]) -> None:
    env = {**env, 'PROBE_COMMAND': HARMLESS}
    command = [POWERSHELL, '-NoProfile', '-NonInteractive', '-Command', TIMED_REQUEST]
    started = time.monotonic()
    try:
        done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=180,
                              stdin=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)
        outcome = f'exit {done.returncode}'
        lines = [line for line in (done.stdout + done.stderr).splitlines()
                 if line.strip() and not line.startswith(('#< CLIXML', '<Objs'))]
    except subprocess.TimeoutExpired:
        outcome, lines = 'still running after 180 seconds', []
    print(f'{label}: {time.monotonic() - started:.1f} s in all, {outcome}')
    for line in lines[-10:]:
        print('   ', line[:300])


def compare(folder: Path) -> None:
    runner = dict(os.environ)
    verifier = sandbox_environment(folder / 'timed')
    missing = sorted(name for name in runner if name.upper() not in {key.upper() for key in verifier})
    print('variables the runner has and the verifier leaves out:', ', '.join(missing))
    system = {name: runner[name] for name in missing
              if name.upper() not in REDIRECTED and not name.upper().startswith(('GITHUB', 'RUNNER', 'ACTIONS',
                                                                                  'DAECORE', 'PYTHON', 'PIP'))}
    print('of those, the ones put back as "system variables":', ', '.join(sorted(system)))
    timed('runner environment', runner)
    timed('verifier environment', verifier)
    timed('verifier environment, same profile again', verifier)
    if 'PSModulePath' in runner:
        timed('verifier environment + PSModulePath', {**verifier, 'PSModulePath': runner['PSModulePath']})
    timed('verifier environment + system variables', {**verifier, **system})


def main() -> None:
    if os.name != 'nt':
        raise SystemExit('the start broker probe runs on Windows only')
    print('this probe runs inside a Job Object:', in_job())
    try:
        compare(Path(tempfile.mkdtemp(prefix='broker-probe-')))
    except Exception:  # noqa: BLE001 - a measurement prints its failure
        traceback.print_exc(file=sys.stdout)


main()
