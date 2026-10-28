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
                return f'{name} · {total / 1024:g} GiB dedicated memory'
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        return name + ' · dedicated memory unavailable'
    return detail


def system_details(hardware) -> tuple[str, ...]:
    """Match GPU capacity by device UUID; never borrow a different adapter's RAM."""
    import psutil

    processor = _processor()
    cores = psutil.cpu_count(logical=False)
    if cores:
        processor += f' · {cores} cores'
    try:
        memory = psutil.virtual_memory()
        ram = f'{memory.total / 1024**3:.1f} GiB installed · {memory.available / 1024**3:.1f} GiB available'
    except (OSError, RuntimeError):
        ram = 'Unavailable'
    return (f'System: {platform.system()} · {platform.machine()}',
            f'Processor: {processor}', f'Memory: {ram}',
            f'GPU: {_gpu(hardware.gpu_detail) if hardware is not None else "Detection unavailable"}')
