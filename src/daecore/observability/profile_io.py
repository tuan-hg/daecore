"""Best-effort profile lines with bounded, shared log rotation.

Warm-up and recall write here regardless of their stderr switches. The common
log writer serializes appends across processes and keeps one 10 MiB backup.
No handle survives an append, so a stopped installation can be relocated or
removed. A busy log never holds up inference; failed writes back off briefly
and a changed destination can be tried immediately.
"""
from __future__ import annotations

import time
from pathlib import Path

from daecore import envconf, read_posture
from daecore.observability.rotate import append_with_rotation
from daecore.paths import home
from daecore.time_utils import utc_now

_retry: tuple[Path, float] | None = None


def profile_write(line: str) -> None:
    """Append one UTC-stamped line without making profiling a request blocker."""
    global _retry
    if read_posture.active() or envconf.get('DAECORE_DISABLE_PROFILE_FILE'):
        return
    try:
        custom = envconf.get('DAECORE_PROFILE_LOG_PATH')
        desired = Path(custom) if custom else home() / 'profile.log'
    except (OSError, RuntimeError, ValueError):
        return
    retry = _retry
    if retry is not None and retry[0] == desired and time.monotonic() < retry[1]:
        return
    stamp = utc_now().strftime('%Y-%m-%dT%H:%M:%SZ')
    try:
        append_with_rotation(desired, f'{stamp} {line}\n', max_rolls=1,
                             lock_timeout_seconds=0)
    except (OSError, ValueError):
        _retry = (desired, time.monotonic() + 1.0)
    else:
        if _retry is retry:
            _retry = None
