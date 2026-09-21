"""CPU availability for bounded admission work in the current process."""
from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)


def available_cpu_count() -> int:
    """Respect process affinity when available; degrade to the host count."""
    host_count = os.cpu_count()
    try:
        import psutil

        affinity = getattr(psutil.Process(), 'cpu_affinity', None)
        if affinity is None:
            return max(1, host_count or 1)
        allowed = affinity()
        if allowed:
            usable = len(set(allowed))
            return max(1, min(host_count, usable) if host_count else usable)
    except NotImplementedError:
        pass  # Expected on platforms without an affinity implementation.
    except Exception:  # noqa: BLE001 - unavailable topology must not break admission
        logger.warning('CPU affinity could not be read; using the host CPU count', exc_info=True)
    return max(1, host_count or 1)
