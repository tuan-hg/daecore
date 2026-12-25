"""A build that a person starts goes before Daecore's own.

The generation lease fails fast. That is right between two automatic builders,
whose work runs again on its own, but wrong for a manual `daecore refresh` that
meets one. This record is the operator's signal to other processes: automatic
builds see it at their cancellation points and give up the lease, keeping their
candidate, and the daemon starts no new index work while it is there. Its
removal is the signal to resume. A dead owner's record is inactive, so a crash
can never switch automatic synchronization off.
"""
from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

from daecore.storage.index.generations.lease import GenerationLeaseHeldError

_BUILD_PRIORITY_SCHEMA = 1
BUILD_PRIORITY_FILENAME = 'build-priority.json'


class BuildPriorityFenceError(RuntimeError):
    """The operator-priority fence cannot be interpreted safely."""


def build_priority_path() -> Path:
    from daecore.paths import home

    return home() / BUILD_PRIORITY_FILENAME


def _read_build_priority_owner() -> int | None:
    """The fence owner's pid, or ``None`` when no fence exists.

    A present fence that this runtime cannot interpret is a hard refusal. It
    may belong to a live side-by-side runtime, so treating it as absent would
    allow two builders to mutate the index concurrently.
    """
    path = build_priority_path()
    try:
        text = path.read_text(encoding='utf-8')
    except FileNotFoundError:
        return None
    except (OSError, UnicodeDecodeError) as exc:
        raise BuildPriorityFenceError(
            f'cannot read manual build-priority fence at {path}'
        ) from exc
    try:
        payload = json.loads(text)
    except (TypeError, ValueError) as exc:
        raise BuildPriorityFenceError(
            f'manual build-priority fence at {path} is malformed'
        ) from exc
    if (
        not isinstance(payload, dict)
        or type(payload.get('schema')) is not int
        or payload['schema'] != _BUILD_PRIORITY_SCHEMA
    ):
        raise BuildPriorityFenceError(
            f'manual build-priority fence at {path} uses an unsupported schema'
        )
    if type(payload.get('pid')) is not int or payload['pid'] <= 0:
        raise BuildPriorityFenceError(
            f'manual build-priority fence at {path} has no valid owner pid'
        )
    return payload['pid']


def manual_build_priority_requested_by_other() -> bool:
    """True while a LIVE process other than this one holds the fence.

    The probe every automatic builder consults — at cooperative cancellation
    boundaries and at daemon admission. A dead owner's fence is inactive (the
    stale file is reclaimed by the next fence writer), and a process never
    observes its own fence, so the prioritized build runs the same pipeline
    without self-cancelling.
    """
    owner = _read_build_priority_owner()
    if owner is None or owner == os.getpid():
        return False
    from daecore.relay_support.processes import pid_is_alive

    return pid_is_alive(owner)


@contextmanager
def manual_build_priority(reason: str = 'manual refresh'):
    """Hold the operator-priority fence for the duration of a manual build.

    Refuses when another LIVE process already holds it (two simultaneous
    manual refreshes still serialize on the generation lease; the second one
    keeping its own fence up would deadlock both against the daemon).
    A stale fence (dead owner) is silently reclaimed.
    """
    if manual_build_priority_requested_by_other():
        raise GenerationLeaseHeldError(
            'another process already holds manual build priority '
            f'({build_priority_path()})'
        )
    path = build_priority_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    from daecore._atomic_file import atomic_write_bytes

    payload = json.dumps({
            'schema': _BUILD_PRIORITY_SCHEMA,
            'pid': os.getpid(),
            'reason': str(reason),
            'created_at': time.time(),
    }, sort_keys=True).encode('utf-8') + b'\n'
    if not atomic_write_bytes(path, payload):
        raise BuildPriorityFenceError(
            f'could not publish manual build-priority fence at {path}'
        )
    try:
        yield
    finally:
        try:
            path.unlink()
        except OSError:
            pass
