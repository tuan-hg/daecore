"""Shared store access, JSON projection, and failure-rendering helpers."""
from __future__ import annotations

import sys
from pathlib import Path

from daecore import term
from daecore.cli import exit_codes


def _memory_store(args, config=None):
    import daecore.cli.memory_commands as _pkg
    from daecore.memory.store import MemoryStore

    return MemoryStore(config if config is not None else _pkg._load_config(args))


def _registered_workspace_for(root: Path):
    """The registered workspace containing ``root``, or None.

    Guards repo-anchored artifact writes: outside a registered workspace,
    the project root degrades to the launch cwd, so maintenance artifacts would
    land in whatever directory the command happened to run from — worst from
    the user's home, where ``<cwd>/.daecore`` is the real global Daecore home.
    Registry read failures propagate so mutating callers can name the broken
    authority instead of misreporting the workspace as unregistered.
    """
    from daecore.workspace.registry import load_registry_cached

    return load_registry_cached().workspace_for_path(root)


def _record_json(record) -> dict:
    return record.to_dict()


def _lifecycle_label(record, *, now=None) -> str:
    """Compact derived tier/attention label for one record.

    Both values are DERIVED at the current clock from the record's
    materialized lifecycle deadlines; neither is a stored verdict. A mirrored
    record has no Daecore lifecycle and says so.
    """
    if now is None:
        from daecore.time_utils import utc_now

        now = utc_now()
    tier = record.effective_tier(now)
    attention = record.attention_state(now)
    if tier is None or attention is None:
        return 'mirrored — the external source owns liveness'
    mode = record.tier_mode.value if record.tier_mode else 'auto'
    label = f'{tier.value}/{mode}, {attention.value}'
    if record.dormant_at is not None:
        label += f', dormant after {record.dormant_at.date().isoformat()}'
    return label


def _render_store_busy(exc: BaseException, retry_command: str) -> int:
    term.step('fail', 'memory store busy', detail=str(exc), stream=sys.stderr)
    term.fix_hint(retry_command, stream=sys.stderr)
    return exit_codes.FAILED


def _render_store_io_failure(exc: OSError, retry_command: str) -> int:
    term.step(
        'fail',
        'memory store I/O failed',
        detail=f'{exc}; write outcome may be partial',
        stream=sys.stderr,
    )
    term.fix_hint(retry_command, stream=sys.stderr)
    return exit_codes.FAILED


def _render_write_refused(exc: ValueError, retry_command: str) -> int:
    """Render a declared write-policy refusal (e.g. the content ceiling).

    A refusal is an expected outcome, so it must not reach the dispatch
    boundary's crash frame, which is reserved for defects.
    """
    term.step(
        'fail',
        'memory write refused',
        detail=f'{exc}; nothing was written',
        stream=sys.stderr,
    )
    term.fix_hint(retry_command, stream=sys.stderr)
    return exit_codes.FAILED


def _render_store_read_io_failure(exc: OSError, retry_command: str) -> int:
    """Render an I/O failure on a read-only memory surface.

    Distinct wording from the writing path on purpose: a read that failed
    changed nothing, and telling an operator their write outcome "may be
    partial" after a search would send them auditing a store that was never
    touched.
    """
    term.step(
        'fail',
        'memory store I/O failed',
        detail=f'{exc}; the operation is read-only — no state changed',
        stream=sys.stderr,
    )
    term.fix_hint(retry_command, stream=sys.stderr)
    return exit_codes.FAILED
