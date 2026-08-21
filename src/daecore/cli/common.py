"""Shared helpers for Daecore CLI command modules."""
from __future__ import annotations

from dataclasses import dataclass

# `_load_daemon_config` lives in `daecore.config` (not
# here) so `daecore.server._get_config` can import them WITHOUT pulling in the
# heavy `daecore.cli` package (which would risk an import cycle at server load).
# Re-exported here for the CLI call-sites that already import from this module.
from daecore.config import (
    _load_daemon_boot_state,
    _load_daemon_config,
)

__all__ = [
    'HostMemoryFloorRefusal',
    'host_memory_floor_refusal',
    '_load_config',
    '_load_daemon_boot_state',
    '_load_daemon_config',
]


@dataclass(frozen=True)
class HostMemoryFloorRefusal:
    """What to tell an operator once no rerun can clear the refusal."""

    title: str
    detail: str
    fix: str


def host_memory_floor_refusal(exc, *, subject: str):
    """Render a residency refusal only when rerunning it would loop.

    Call this only from inside the offline fence. Every residency refusal
    raised before it is worth rerunning: entering the fence stops the daemon
    and re-probes, so the rerun measures a host the first attempt could not.
    Once that has happened there is nothing left for the same command to
    free, and repeating it returns the identical refusal -- so the operator
    is given the precondition instead. The rule decides this, not the
    shortfall: a host whose free memory could not be measured is floored just
    as firmly and simply cannot be told the number.
    """
    from daecore.inference.residency import (
        HOST_MEMORY_FLOOR_NEED_MB,
        host_memory_shortfall_mb,
    )

    decision = getattr(exc, 'decision', None)
    if decision is None or decision.rule not in HOST_MEMORY_FLOOR_NEED_MB:
        return None
    shortfall = host_memory_shortfall_mb(decision)
    detail = str(exc)
    if shortfall:
        detail = f'{detail} About {shortfall:,.0f} MB more must be free.'
    return HostMemoryFloorRefusal(
        title=f'{subject} cannot run on this host right now',
        detail=detail,
        fix='free host memory, then: daecore refresh',
    )


def _load_config(args):
    # The configuration authority is the single source; the retired
    # `--config`/`$DAECORE_CONFIG` selectors no longer influence resolution.
    # The args parameter stays so every command handler keeps one signature.
    del args
    from daecore.config import load_config
    return load_config()
