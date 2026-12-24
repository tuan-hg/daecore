"""A second process's running row, drawn on the screen of the process that started it.

The starter captures that process's output. Each change of the row travels there as one marked line, which the
starter draws instead of keeping, so one process owns the screen and no step is silent.
"""
from __future__ import annotations

import json
import sys
import threading
import time
from contextlib import suppress
from dataclasses import asdict, fields, replace

from daecore.relay_support.environment import PROGRESS_HANDOFF, handoff_value
from daecore.term.events import ProgressEvent
from daecore.term.safety import safe_text

MARK = '\x1e'
"""Starts a line that carries progress. Ordinary output never holds this control character."""
_INTERVAL = 0.1
"""Seconds between two counts. A new step, note or place goes at once."""

_NUMBER, _TEXT, _FLAG = (int, float), (str,), (bool,)
_KINDS = {'label': _TEXT, 'done': _NUMBER, 'total': _NUMBER, 'note': _TEXT, 'unit': _TEXT, 'tally': _TEXT, 'place': _TEXT,
          'heading': (list,), 'left': _NUMBER, 'filled': _NUMBER, 'remote': _FLAG, 'step': _TEXT}
_UNSAID = {field.name: field.default for field in fields(ProgressEvent) if field.name != 'label'}


def encode(event: ProgressEvent | None) -> str:
    """One marked line for what the row shows now, or for a row that shows nothing."""
    said = None if event is None else {name: value for name, value in asdict(event).items()
                                       if name == 'label' or value != _UNSAID[name]}
    return MARK + json.dumps(said, separators=(',', ':')) + '\n'


def decode(line: str) -> ProgressEvent | None:
    """What :func:`encode` was given. A damaged line raises ``ValueError``. The sender can be another release, so
    what this one does not know is left out."""
    said = json.loads(line)
    if said is None:
        return None
    if not isinstance(said, dict) or not isinstance(said.get('label'), str):
        raise ValueError('damaged progress line')
    known = {name: value for name, value in said.items() if name in _KINDS}
    if not all(isinstance(value, _KINDS[name]) for name, value in known.items()):
        raise ValueError('damaged progress line')
    if 'heading' in known:
        title, detail = (*known.pop('heading'), None)[:2]
        known['heading'] = (safe_text(str(title)), safe_text(str(detail)) if detail else None)
    return ProgressEvent(**{name: safe_text(value) if isinstance(value, str) else value for name, value in known.items()})


def has_a_reader(stream) -> bool:
    """Whether the process that started this one draws what ``stream`` carries. Only the errors stream can: standard
    output can be an answer that a program reads."""
    return stream is sys.__stderr__ and bool(handoff_value(PROGRESS_HANDOFF))


class RelayDisplay:
    """The display of a second process's row: each change goes to the process that started it."""

    def __init__(self, stream) -> None:
        self._s = stream
        self._running = None
        self._said: ProgressEvent | None = None
        self._sent_at = 0.0
        self._waits = False
        self._lock = threading.Lock()

    def show(self, running) -> None:
        with self._lock:
            self._running = running
            event = None if running is None else running.event
            if event is not None or self._said is not None:
                self._send(event)

    def changed(self) -> None:
        """Counts are thinned; a new label, note or place is not."""
        with self._lock:
            event = self._running.event
            left = self._sent_at + _INTERVAL - time.monotonic()
            if left <= 0 or self._said is None or _without_counts(event) != _without_counts(self._said):
                self._send(event)
            elif not self._waits:
                # The work can stay at this count for minutes, so it follows even if nothing else does.
                self._waits = True
                timer = threading.Timer(left, self._catch_up)
                timer.daemon = True
                timer.start()

    def _catch_up(self) -> None:
        with self._lock:
            self._waits = False
            if self._running is not None and self._running.event != self._said:
                self._send(self._running.event)

    def close(self) -> None:
        self.show(None)

    def _send(self, event: ProgressEvent | None) -> None:
        self._said, self._sent_at = event, time.monotonic()
        # The starter can be gone. Its screen never decides whether this work goes on.
        with suppress(OSError, ValueError):
            self._s.write(encode(event))
            self._s.flush()


def _without_counts(event: ProgressEvent) -> ProgressEvent:
    return replace(event, done=None, left=None, filled=None)


__all__ = ['MARK', 'RelayDisplay', 'decode', 'encode', 'has_a_reader']
