"""The commands one Daecore runtime runs in another runtime's Python.

An update, a hand-over and setup start work in a Python other than their own: the runtime an update built,
the runtime it replaces, the runtime an interrupted update pinned, or the runtime setup verifies. That runtime can be older or newer than the
caller, so the caller never names one of its modules. It runs this module with the name of an entry::

    python -I -m daecore.entry <entry> [arguments...]

The entry names, their arguments and their answers are the contract between releases: an entry may be added,
never renamed or removed, and an answer may gain fields but never lose or change one. A runtime asked for an
entry it does not have exits with status 2, so a caller newer than the runtime it asks fails closed. Which
module carries out an entry is free to change.

A caller asks an older runtime only for an entry that every supported older runtime has: an entry ships in one
release, and a later release may start calling it in a runtime it restores or recovers. Every entry installs the
daemon side's operation hooks before it runs, as every Daecore process does.
"""
from __future__ import annotations

import json
import sys
from collections.abc import Callable
from dataclasses import dataclass

#: The exit status of a call that names no entry this runtime has, or gives an entry arguments it refuses.
USAGE = 2


def _update_protocol(arguments: list[str]) -> int:
    """Print the update protocol this runtime speaks, ``{"runtime_update_protocol": <version>}``."""
    from daecore.daemon.update.protocol import PROTOCOL_VERSION

    if arguments:
        return _usage('update-protocol takes no arguments')
    print(json.dumps({'runtime_update_protocol': PROTOCOL_VERSION}))
    return 0


def _update(arguments: list[str]) -> int:
    """Carry out a journaled update as its candidate.

    Arguments: the journal id, the parent's process id and start identity, then ``--defer-service-start`` when
    the parent restarts the daemon itself.
    """
    from daecore.daemon.update import transaction as update_transaction

    return update_transaction.run_candidate(arguments)


def _activate(arguments: list[str]) -> int:
    """Select this runtime on an install that has none selected; the arguments name the tree it was built from."""
    from daecore.daemon import handover_steps

    return handover_steps.run_step(lambda: handover_steps.activate(*arguments))


def _finish_update(arguments: list[str]) -> int:
    """Finish an interrupted update in the release that started it."""
    from daecore.daemon import handover_steps

    return handover_steps.run_step(handover_steps.finish_update)


def _candidate_check(arguments: list[str]) -> int:
    """Answer whether this runtime can serve the home ``DAECORE_HOME`` names, as one JSON object."""
    from daecore.server import candidate_check

    return candidate_check.report(arguments)


def _status_snapshot(arguments: list[str]) -> int:
    """Print the daemon status this runtime reads for its home, as one JSON object with sorted keys."""
    from daecore.daemon.status import build_snapshot

    if arguments:
        return _usage('status-snapshot takes no arguments')
    print(json.dumps(build_snapshot(), sort_keys=True))
    return 0


def _doctor(arguments: list[str]) -> int:
    """Verify this runtime for a setup running in another one: ``--authority <digest> --runtime <path>``."""
    from daecore.setup.bootstrap import doctor

    return doctor.report(arguments)


@dataclass(frozen=True)
class _Entry:
    run: Callable[[list[str]], int]
    #: Moves the launcher's hand-off values out of the environment first, as a command line does.
    captures_handoffs: bool = False
    #: The exit status an interruption ends with, for a caller that reads it as one; otherwise it propagates.
    interrupted_status: int | None = None


ENTRIES: dict[str, _Entry] = {
    'update-protocol': _Entry(_update_protocol, captures_handoffs=True),
    'update': _Entry(_update, captures_handoffs=True),
    'activate': _Entry(_activate),
    'finish-update': _Entry(_finish_update),
    'candidate-check': _Entry(_candidate_check),
    'status-snapshot': _Entry(_status_snapshot),
    'doctor': _Entry(_doctor, captures_handoffs=True, interrupted_status=130),
}


def _usage(message: str) -> int:
    print(f'daecore.entry: {message}', file=sys.stderr)
    return USAGE


def main(argv: list[str] | None = None) -> int:
    name, *arguments = (sys.argv[1:] if argv is None else argv) or ['']
    entry = ENTRIES.get(name)
    if entry is None:
        return _usage(f'this runtime has no entry {name!r}')
    try:
        return _start(entry, arguments)
    except KeyboardInterrupt:
        if entry.interrupted_status is None:
            raise
        return entry.interrupted_status


def _start(entry: _Entry, arguments: list[str]) -> int:
    if entry.captures_handoffs:
        from daecore.relay_support.environment import capture_handoffs

        capture_handoffs()
    from daecore.daemon import operation_hooks

    operation_hooks.install()
    return entry.run(arguments)


if __name__ == '__main__':
    raise SystemExit(main())
