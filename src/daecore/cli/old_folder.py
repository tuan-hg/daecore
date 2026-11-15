"""How the commands describe the folder the last home move left, the same in `status` and after a move."""
from __future__ import annotations

from daecore import term


def describe_old_folder(old: dict, dot: str, *, verbose: bool) -> str:
    """The folder and what is happening to it: being removed, or removed except files that were never Daecore's.

    ``old`` is the dictionary :class:`daecore.daemon.relocation.last_move.OldFolder` gives. Why
    removal waits shows only when ``verbose`` is set.
    """
    if not old['removed']:
        size = f" {dot} {term.format_bytes(old['payload_bytes'])}" if old['payload_bytes'] else ''
        waiting = f" {dot} waiting: {old['waiting']}" if verbose and old['waiting'] else ''
        return f"{old['path']} {dot} being removed{size}{waiting}"
    if not old['left']:
        return f"{old['path']} {dot} removed"
    names = ', '.join(old['left']) + (', and more' if old['more'] else '')
    count = 'more than ' * old['more'] + term.count(len(old['left']), 'item')
    return f"{old['path']} {dot} removed, except {count} not Daecore's: {names}"
