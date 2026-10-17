"""Explicit, process-owned admission for isolated test commands."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

from daecore.held_lock import hold_file_lock, lock_is_held
from daecore.lifecycle_gate import process_start_identity
from daecore.relay_support.environment import child_environment
from daecore.relay_support.identity import read_lock_state

TEST_LAUNCH_ENV = 'DAECORE_TEST_LAUNCH'


def admitted() -> bool:
    """Whether this process received proof of a still-held explicit test lease."""
    raw = os.environ.get(TEST_LAUNCH_ENV)
    if not raw:
        return False
    try:
        proof = json.loads(raw)
        if not isinstance(proof, dict) or set(proof) != {'path', 'pid', 'start'}:
            return False
        if (type(proof['pid']) is not int or proof['pid'] <= 0
                or not isinstance(proof['start'], str) or not proof['start']
                or not isinstance(proof['path'], str)):
            return False
        path = Path(proof['path'])
        if not path.is_absolute() or not (path.name.startswith('daecore-test-launch-') and path.suffix == '.lock'):
            return False
        state = read_lock_state(path) or {}
        return (
            state.get('state') == 'active'
            and state.get('purpose') == 'test-launch'
            and state.get('pid') == proof['pid']
            and process_start_identity(proof['pid']) == proof['start']
            and lock_is_held(path)
        )
    except (OSError, ValueError, TypeError, RecursionError):
        return False


@contextmanager
def activate(directory: Path | None = None):
    """Yield child admission without changing the caller's environment.

    The caller keeps this context open until its test children are stopped.
    A copied descriptor cannot admit a new process after the lease closes.
    """
    start = process_start_identity(os.getpid())
    if not start:
        raise RuntimeError('cannot establish the test launcher process identity; '
                           'use an interpreter with the psutil dependency and permission to inspect this process')
    # The lease contains no secret or installation state. Its live owner and
    # OS lock establish admission; it needs no persistent control-directory ACL.
    with tempfile.NamedTemporaryFile(prefix='daecore-test-launch-', suffix='.lock',
                                     dir=directory, delete=False) as handle:
        path = Path(handle.name).resolve()
        try:
            with hold_file_lock(handle):
                handle.seek(0)
                handle.write(json.dumps({'pid': os.getpid(), 'state': 'active',
                                         'purpose': 'test-launch'}).encode('utf-8'))
                handle.flush()
                yield {TEST_LAUNCH_ENV: json.dumps({'path': str(path), 'pid': os.getpid(), 'start': start})}
        finally:
            handle.close()
            path.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    from daecore.relay_support.environment import capture_handoffs

    capture_handoffs()
    from daecore import term
    from daecore.subprocesses import console_handoff_kwargs

    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ['--']:
        args.pop(0)
    if not args:
        term.step('fail', 'No test command supplied',
                  detail='Use python -m daecore.testing.launch -- COMMAND [ARG ...]', stream=sys.stderr)
        return 2
    with activate() as admission:
        # A foreground command keeps the caller's console and streams.
        return subprocess.run(args, env={**child_environment(), **admission},
                              **console_handoff_kwargs()).returncode


if __name__ == '__main__':
    raise SystemExit(main())
