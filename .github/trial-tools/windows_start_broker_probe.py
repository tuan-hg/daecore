"""Trial tool, removed with trials.yml: which part of the verifier's environment slows setup's start request.

Setup starts the service through ``Win32_Process.Create`` when it runs inside a Job Object, as every step of
a hosted runner does. It makes that request through PowerShell, discards PowerShell's output and stops it
after 10 seconds. On the hosted runner, in the minimal environment the verifier gives setup, PowerShell spent
44 seconds on ``Import-Module CimCmdlets`` with a new user profile and 20 with a warm one; with the runner's
variables added back, 0.1. This times each step of the request inside PowerShell, every case with a new
profile: the verifier's environment, the module loaded by its path instead of its name, and one group of the
runner's variables added back at a time. The child WMI creates is a harmless ``cmd /c exit 0``. It always
exits 0 once it has run: it measures.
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
BY_NAME = "Import-Module CimCmdlets;"
BY_PATH = "Import-Module (Join-Path $PSHOME 'Modules\\CimCmdlets\\CimCmdlets.psd1');"
# The same request through .NET's WMI types, which load no PowerShell module.
THROUGH_NET = (
    "$w=[Diagnostics.Stopwatch]::StartNew();$ErrorActionPreference='Stop';"
    "'started ' + $w.Elapsed.TotalSeconds.ToString('0.0');"
    "$s=([wmiclass]'Win32_ProcessStartup').CreateInstance();"
    "$s.CreateFlags=[uint32]134218240;$s.ShowWindow=[uint16]0;$s.ErrorMode=[uint16]26;"
    "'startup ' + $w.Elapsed.TotalSeconds.ToString('0.0');"
    "$r=([wmiclass]'Win32_Process').Create($env:PROBE_COMMAND,$null,$s);"
    "'created ' + $w.Elapsed.TotalSeconds.ToString('0.0') + ' returned ' + $r.ReturnValue"
)
# The product's request, in its order, with a time stamp after each step.
TIMED_REQUEST = (
    "$w=[Diagnostics.Stopwatch]::StartNew();$ErrorActionPreference='Stop';"
    "'started ' + $w.Elapsed.TotalSeconds.ToString('0.0') + '; module path entries: ' + "
    "@($env:PSModulePath -split ';' | Where-Object { $_ }).Count;"
    "IMPORT"
    "'module ' + $w.Elapsed.TotalSeconds.ToString('0.0');"
    "$s=New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly "
    "-Property @{CreateFlags=[uint32]134218240;ShowWindow=[uint16]0;ErrorMode=[uint16]26};"
    "'startup ' + $w.Elapsed.TotalSeconds.ToString('0.0');"
    "$r=Invoke-CimMethod -ClassName Win32_Process -MethodName Create "
    "-Arguments @{CommandLine=$env:PROBE_COMMAND;ProcessStartupInformation=$s};"
    "'created ' + $w.Elapsed.TotalSeconds.ToString('0.0') + ' returned ' + $r.ReturnValue"
)
# Groups of the runner's variables, each added back alone. Windows names variables in capitals here.
GROUPS = {
    'module path': ('PSMODULEPATH',),
    'module analysis cache path': ('PSMODULEANALYSISCACHEPATH',),
    'module path and analysis cache path': ('PSMODULEPATH', 'PSMODULEANALYSISCACHEPATH'),
    'Windows folders': ('ALLUSERSPROFILE', 'PROGRAMDATA', 'PUBLIC', 'COMMONPROGRAMFILES', 'COMMONPROGRAMFILES(X86)',
                        'COMMONPROGRAMW6432', 'PROGRAMFILES(X86)', 'PROGRAMW6432'),
    'user and computer names': ('COMPUTERNAME', 'USERNAME', 'USERDOMAIN', 'USERDOMAIN_ROAMINGPROFILE',
                                'LOGONSERVER'),
}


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


def timed(label: str, env: dict[str, str], *, load: str = BY_NAME, script: str | None = None) -> None:
    env = {**env, 'PROBE_COMMAND': HARMLESS}
    script = script or TIMED_REQUEST.replace('IMPORT', load)
    command = [POWERSHELL, '-NoProfile', '-NonInteractive', '-Command', script]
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
    runner = {name.upper(): value for name, value in os.environ.items()}
    for name in ('PSMODULEPATH', 'PSMODULEANALYSISCACHEPATH'):
        print(f'the runner sets {name}:', runner.get(name, '(not set)'))
    fresh = iter(range(100))

    def verifier() -> dict[str, str]:
        # A new profile for every case, so no case warms another's.
        return sandbox_environment(folder / f'case-{next(fresh)}')

    # Settled on 2026-12-09: only PSModuleAnalysisCachePath, which the hosted image sets, made the module
    # import fast; loading the module by its path did not. These cases test a request that loads no module.
    timed('runner environment', runner)
    timed('verifier environment', verifier())
    timed('runner environment, WMI through .NET', runner, script=THROUGH_NET)
    timed('verifier environment, WMI through .NET', verifier(), script=THROUGH_NET)
    timed('verifier environment, WMI through .NET, again', verifier(), script=THROUGH_NET)


def main() -> None:
    if os.name != 'nt':
        raise SystemExit('the start broker probe runs on Windows only')
    print('this probe runs inside a Job Object:', in_job())
    try:
        compare(Path(tempfile.mkdtemp(prefix='broker-probe-')))
    except Exception:  # noqa: BLE001 - a measurement prints its failure
        traceback.print_exc(file=sys.stdout)


main()
