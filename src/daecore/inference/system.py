"""Read-only device facts shared by setup and background status observations."""
from __future__ import annotations

import platform
import re
import subprocess
import sys
from pathlib import Path

from daecore.relay_support.environment import child_environment
from daecore.relay_support.spawn_broker import find_executable
from daecore.subprocesses import no_window_kwargs


def _processor() -> str:
    try:
        if sys.platform == 'win32':
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
                return str(winreg.QueryValueEx(key, 'ProcessorNameString')[0]).strip()
        if sys.platform == 'linux':
            for line in Path('/proc/cpuinfo').read_text().splitlines():
                if line.startswith('model name'):
                    return line.partition(':')[2].strip()
        if sys.platform == 'darwin':
            result = subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'],
                                    env=child_environment(), capture_output=True, text=True, timeout=2, check=False, **no_window_kwargs())
            if result.returncode == 0 and result.stdout.strip():
                return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or 'Unavailable'


def plain_name(processor: str) -> str:
    """A processor's name without its marks, its generation and what the core count beside it says."""
    name = re.sub(r'\((R|TM|C)\)', '', processor, flags=re.IGNORECASE)
    name = re.sub(r'^\d+th Gen |\s+CPU\b|\s+@ .*$|\s+\d+-Core Processor$|\s+Processor$', '', name)
    return ' '.join(name.split()) or processor


_SYSTEMS = {'Darwin': 'macOS'}
_MACHINES = {'amd64': 'x64', 'x86_64': 'x64', 'arm64': 'ARM64', 'aarch64': 'ARM64'}


def _gpu(detail: str | None) -> str:
    if not detail:
        return 'No supported GPU detected'
    match = re.fullmatch(r'GPU \d+: (.+) \(UUID: ([^)]+)\)', detail)
    executable = find_executable('nvidia-smi')
    if match and executable:
        name, identity = match.groups()
        try:
            result = subprocess.run(
                [executable, '--id', identity, '--query-gpu=memory.total', '--format=csv,noheader,nounits'],
                env=child_environment(), capture_output=True, text=True, timeout=3, check=False, **no_window_kwargs(),
            )
            total = float(result.stdout.strip())
            if result.returncode == 0 and total > 0:
                return f'{name} · {total / 1024:g} GiB'
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        return name
    return detail


def system_details(hardware) -> tuple[str, ...]:
    """Match GPU capacity by device UUID; never borrow a different adapter's RAM."""
    import psutil

    processor = plain_name(_processor())
    cores = psutil.cpu_count(logical=False)
    if cores:
        processor += f' · {cores} cores'
    try:
        memory = psutil.virtual_memory()
        ram = f'{memory.total / 1024**3:.1f} GiB · {memory.available / 1024**3:.1f} GiB free'
    except (OSError, RuntimeError):
        ram = 'Unavailable'
    system, machine = platform.system(), platform.machine()
    return (f'System: {_SYSTEMS.get(system, system)} · {_MACHINES.get(machine.lower(), machine)}',
            f'Processor: {processor}', f'Memory: {ram}',
            f'GPU: {_gpu(hardware.gpu_detail) if hardware is not None else "Detection unavailable"}')
