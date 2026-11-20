"""Launch and interpret independent read-back of saved memories added from an export file."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from daecore import exception_text, runtime_use
from daecore.relay_support.environment import child_environment
from daecore.subprocesses import no_window_kwargs, python_module_command
from daecore.transfer.contracts import TransferError

VERIFY_MIN_TIMEOUT_SECONDS = 600.0
VERIFY_MAX_TIMEOUT_SECONDS = 24 * 60 * 60.0
VERIFY_BYTES_PER_SECOND_FLOOR = 4 * 1024 * 1024


def verify_in_fresh_process(
    home: Path,
    *,
    expected: dict[str, Any],
    payload_bytes: int = 0,
    projects=(), scopes=(),
) -> None:
    """Read the published state back through a separate interpreter."""
    payload = json.dumps({'home': str(home), 'expected': expected, 'projects': projects, 'scopes': scopes}, sort_keys=True)
    env = child_environment()
    env['DAECORE_HOME'] = str(home)
    try:
        timeout = min(
            VERIFY_MAX_TIMEOUT_SECONDS,
            max(
                VERIFY_MIN_TIMEOUT_SECONDS,
                VERIFY_MIN_TIMEOUT_SECONDS
                + max(0, int(payload_bytes)) / VERIFY_BYTES_PER_SECOND_FLOOR,
            ),
        )
        completed = runtime_use.runtime_run(
            python_module_command('daecore.transfer._verify'),
            input=payload.encode('utf-8'),
            capture_output=True,
            timeout=timeout,
            env=env,
            check=False,
            **no_window_kwargs(),
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise TransferError(f'fresh-process verification could not run: {exception_text.error_kind(exc)}') from exc
    stdout = completed.stdout.decode('utf-8', errors='replace').strip()
    try:
        result = json.loads(stdout.splitlines()[-1]) if stdout else None
    except ValueError:
        result = None
    if completed.returncode != 0 or not isinstance(result, dict) or result.get('ok') is not True:
        detail = (
            result.get('detail')
            if isinstance(result, dict) and isinstance(result.get('detail'), str)
            else f'verifier exited {completed.returncode}'
        )
        raise TransferError(f'fresh-process verification failed: {detail}')


__all__ = ["verify_in_fresh_process"]
