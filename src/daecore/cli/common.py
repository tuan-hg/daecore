"""Shared helpers for Daecore CLI command modules."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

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
    'artifact_cleanup_owners',
]


@dataclass(frozen=True)
class HostMemoryFloorRefusal:
    """What to tell an operator once no rerun can clear the refusal."""

    title: str
    detail: str
    fix: str


def artifact_cleanup_owners(home: Path):
    """Share domain-owned cleanup between the command and daemon service."""
    from daecore.backup.checkpoint.engine import collect_checkpoint_artifacts
    from daecore.daemon.activation import collect_runtime_artifacts
    from daecore.daemon.maintenance.recovery import collect_completed_operation_work
    from daecore.daemon.update_transaction import collect_update_artifacts
    from daecore.subprocesses import collect_failure_logs
    from daecore.transfer.cleanup import collect_transfer_artifacts

    return (
        (home / 'recovery', lambda: collect_checkpoint_artifacts(home)),
        (home / 'work', lambda: collect_completed_operation_work(home)),
        (home / 'runtime', lambda: collect_runtime_artifacts(home)),
        (home / 'recovery' / 'updates', lambda: collect_update_artifacts(home)),
        (home / 'transfer', lambda: collect_transfer_artifacts(home)),
        (home / 'update-errors', lambda: collect_failure_logs(home)),
    )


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


def render_reference_refusal(exc: Exception, *, command: str) -> int:
    """Render one evidence-reference failure and return its exit code.

    Every verb that accepts a reference reports the same three outcomes the
    identity authority distinguishes -- ambiguous, wrong kind, unknown -- so
    the wording does not drift between the command that printed a reference
    and the command asked to accept it.
    """
    import sys

    from daecore import term
    from daecore.cli import exit_codes
    from daecore.evidence_identity import AmbiguousEvidenceReference

    if isinstance(exc, AmbiguousEvidenceReference):
        term.step('fail', 'that reference names more than one item',
                  detail=str(exc), stream=sys.stderr)
        term.fix_hint(f'{command} <exact reference>', stream=sys.stderr)
    else:
        term.step('fail', 'that reference cannot be used here',
                  detail=str(exc), stream=sys.stderr)
    return exit_codes.FAILED
