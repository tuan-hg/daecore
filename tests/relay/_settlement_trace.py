"""Explain a spawn settlement that answered False.

Settlement turns every refusal and every caught error into the same False, so a
bare assertion shows nothing about which step stopped it.
"""
from __future__ import annotations

import sys
from pathlib import Path

import psutil

_STEPS = frozenset({
    'finish', 'settle_pending_spawn', '_stop_spawn_process', 'windows',
    '_spawn_children_protection', '_spawn_record_status', '_spawn_child_tree',
    '_spawn_descendants', 'process_start_token', '_read_spawn_pending',
})
_LIMIT = 80


def traced_settlement(relay, attempt, settle) -> tuple[object, str]:
    """Run ``settle`` once and return its result with an account of it.

    The account lists each relay step's result or error in order, the files the
    attempt keeps and the processes below the attempt's root.
    """
    events: list[str] = []
    relay_file = relay.__file__

    def local(frame, event, arg):
        name = frame.f_code.co_name
        if event == 'exception':
            events.append(f'{name}:{frame.f_lineno} raised {arg[1]!r}')
        elif event == 'return' and name in _STEPS:
            events.append(f'{name}:{frame.f_lineno} -> {arg!r}'[:300])
        return local

    def tracer(frame, event, _arg):
        if frame.f_code.co_filename != relay_file:
            return None
        frame.f_trace_lines = False
        return local

    previous = sys.gettrace()
    sys.settrace(tracer)
    try:
        result = settle()
    finally:
        sys.settrace(previous)
    lines = [f'settlement returned {result!r}']
    lines += events[-_LIMIT:]
    lines.append(f'executable={sys.executable} base={getattr(sys, "_base_executable", None)}')
    for label, path in (('state', attempt.state_path), ('pending', attempt.pending_path),
                        ('pidfile', relay.pidfile_path(attempt.path.parent.parent))):
        lines.append(f'{label} {path}: {_text(path)}')
    lines += _process_tree(attempt.process.pid)
    return result, '\n'.join(lines)


def _text(path: Path | None) -> str:
    if path is None:
        return 'none'
    try:
        return path.read_text(encoding='utf-8')[:2000]
    except OSError as exc:
        return f'unreadable ({exc!r})'


def _process_tree(pid: int) -> list[str]:
    # Every process that names a member as its parent, including one created
    # before that parent, as the relay's own snapshot of parent IDs sees it.
    table = {process.pid: process.info for process in
             psutil.process_iter(['ppid', 'name', 'status', 'create_time'])}
    lines, pending, seen = [], [pid], {pid}
    while pending:
        current = pending.pop()
        lines.append(f'process {current}: {table.get(current, "absent")}')
        for child, info in table.items():
            if info['ppid'] == current and child not in seen:
                seen.add(child)
                pending.append(child)
    return lines
