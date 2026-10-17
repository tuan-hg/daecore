"""Named boundaries where a drill can kill the process outright.

A durability sequence is only proven by what survives an interruption that
grants no cleanup. Every softer failure mode a test can inject — an exception,
``sys.exit``, a signal — unwinds the stack, runs ``finally`` blocks, flushes
buffered writes and fires ``atexit`` handlers, so the state it leaves behind is
the state of an *orderly* abort and says nothing about a power cut. A
crashpoint is the harsher instrument: :func:`crashpoint` calls ``os._exit``,
the one primitive that stops the process between two syscalls and leaves disk
exactly as the last completed syscall left it. No logging, no printing, no
unwinding — emitting anything would itself be a flush the real failure would
not have granted.

Arming requires an explicit test launch and ``DAECORE_CRASHPOINT`` holding
``drill:<boundary-name>``. The acknowledgement prefix keeps an
accidental boundary-name value inert. It is read ONCE at import into a
module-level constant, so
a call reduces to comparing the caller's literal against that constant: no
environment lookup, no allocation, no I/O, and no configuration branch. The
honest cost of an unarmed call is therefore one Python call plus one
comparison against a constant that is ``None`` in every normal process — not
literally zero. Measured on the development host (CPython 3.12, Windows):
~44 ns per inert call, of which ~11 ns is the comparison and the rest is the
call itself. Today's call sites publish and reclaim index generations — work
measured in seconds and performed once per build — so the cost is unobservable
there; anyone placing a crashpoint in a genuinely hot loop should re-measure
rather than assume.

A process that dies at a crashpoint exits with :data:`CRASH_EXIT_CODE`, which
is outside the range daecore's CLI itself returns (0-4 and 130), so a drill can
distinguish "died at the armed boundary" from "failed on the way there".
"""
from __future__ import annotations

import os

from daecore import envconf

#: Exit status of a process killed at a crashpoint. Outside the range the CLI
#: returns on its own (``daecore.exit_codes``: 0-4, plus 130 for an
#: interrupt), so a drill asserting on it cannot mistake an unrelated failure
#: for a boundary crash.
CRASH_EXIT_CODE = 97


def _armed_from_environment() -> str | None:
    raw = str(envconf.get('DAECORE_CRASHPOINT') or '').strip()
    name = raw.removeprefix('drill:')
    if not raw.startswith('drill:') or not name:
        return None
    # Only a drill value pays for the admission check and its imports.
    from daecore.testing.launch import admitted

    return name if admitted() else None


#: The single boundary armed for this process, or ``None`` when the process is
#: unarmed. Resolved once at import: re-reading the environment per call would
#: put a lookup on a production path for a facility production never uses, and
#: would let a mid-run environment mutation arm a live process. ``None`` rather
#: than the empty string so a blank setting cannot arm an empty-named call.
_ARMED_CRASHPOINT: str | None = _armed_from_environment()


def armed_crashpoint() -> str | None:
    """Return the boundary armed for this process, or ``None`` if unarmed."""
    return _ARMED_CRASHPOINT


def crashpoint(name: str) -> None:
    """Kill this process immediately if it is armed for *name*; else return.

    Callers place a bare call at a boundary and never guard it: the guard is
    the comparison below, and a conditional around it would be a second,
    redundant check on a production path.
    """
    if name == _ARMED_CRASHPOINT:
        os._exit(CRASH_EXIT_CODE)


__all__ = ['CRASH_EXIT_CODE', 'armed_crashpoint', 'crashpoint']
