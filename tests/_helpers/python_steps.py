"""Count the work a call does in Python steps, a number a busy machine cannot change."""
from __future__ import annotations

import sys
from collections.abc import Callable


def python_steps(call: Callable[[], object], *, name: str = 'python-steps') -> int:
    """The Python lines run and loop jumps taken while ``call()`` runs.

    A monitoring tool of its own leaves any coverage or debugging tracer running beside it. Work done in C, such as
    hashing, takes no steps; a test that needs it counts what it hands to that work itself.
    """
    steps = 0

    def step(*_event):
        nonlocal steps
        steps += 1

    events = sys.monitoring.events
    tool = next(tool for tool in (3, 4, sys.monitoring.PROFILER_ID) if sys.monitoring.get_tool(tool) is None)
    sys.monitoring.use_tool_id(tool, name)
    try:
        for event in (events.LINE, events.JUMP):
            sys.monitoring.register_callback(tool, event, step)
        sys.monitoring.set_events(tool, events.LINE | events.JUMP)
        call()
    finally:
        sys.monitoring.set_events(tool, 0)
        for event in (events.LINE, events.JUMP):
            sys.monitoring.register_callback(tool, event, None)
        sys.monitoring.free_tool_id(tool)
    return steps
