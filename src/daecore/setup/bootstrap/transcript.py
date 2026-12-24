"""What setup's work writes while the wizard owns the screen, the progress and the problems in it."""
from __future__ import annotations

import io
import os
import re
import threading
import time
from collections import deque
from contextlib import contextmanager, suppress

from daecore.term.relay import MARK, decode
from daecore.term.wizard import literal_transcript_line

_LINE = 4096
"""The most of one line that is kept."""


class Transcript(io.TextIOBase):
    """Bound Python and child output without lending either the terminal screen."""
    encoding = 'utf-8'
    #: A child that is told so sends its running row here, and ``on_progress`` draws it.
    draws_progress = True

    def __init__(self, on_progress=None):
        self.lines = deque(maxlen=160)
        self.pending = ''
        self.on_progress = on_progress
        self._lock = threading.Lock()
        self._child_fd = None
        self._fence = ('', threading.Event())

    def write(self, value):
        with self._lock:
            *lines, pending = re.split(r'\r\n|\r|\n', self.pending + value)
            for line in lines:
                self._take(line)
            # Whole progress lines matter, and a long place can make one longer than a kept line.
            self.pending = pending[-16 * _LINE:]
        return len(value)

    def _take(self, line: str) -> None:
        text, mark, progress = line.partition(MARK)
        if text or not mark:
            self.lines.append(literal_transcript_line(text[-_LINE:]))
        if progress and progress == self._fence[0]:
            self._fence[1].set()
        elif mark and self.on_progress is not None:
            # A damaged line, or a screen that is gone, never costs the messages after it.
            with suppress(Exception):
                self.on_progress(decode(progress))

    def settle(self, timeout: float = 2.0) -> None:
        """Wait until everything that a finished child wrote is here."""
        if self._child_fd is not None:
            token = f'settled {time.monotonic_ns()}'
            self._fence = (token, threading.Event())
            os.write(self._child_fd, f'\n{MARK}{token}\n'.encode())
            self._fence[1].wait(timeout)

    def snapshot(self):
        with self._lock:
            return (*self.lines, *((literal_transcript_line(self.pending[-_LINE:]),) if self.pending else ()))

    def fileno(self):
        if self._child_fd is None:
            raise io.UnsupportedOperation('child output is not open')
        return self._child_fd

    @contextmanager
    def process_output(self):
        """Drain inherited child pipes while keeping one bounded screen owner."""
        import codecs

        read_fd, self._child_fd = os.pipe()
        stopped = threading.Event()

        def pump():
            decoder = io.IncrementalNewlineDecoder(
                codecs.getincrementaldecoder('utf-8')(errors='replace'), translate=True,
            )
            try:
                # Normal reads run until the owner closes. Shutdown drains at
                # most 1 MiB, so a stray inherited writer cannot hold the UI open.
                draining = 0
                while draining < 16:
                    closing = stopped.is_set()
                    try:
                        data = os.read(read_fd, 65536)
                    except BlockingIOError:
                        if closing:
                            break
                        stopped.wait(.025)
                        continue
                    if not data:
                        break
                    self.write(decoder.decode(data))
                    draining += int(closing)
                if draining == 16:
                    self.write('\nChild output reached the shutdown capture limit.\n')
                self.write(decoder.decode(b'', final=True))
            finally:
                os.close(read_fd)

        reader = threading.Thread(target=pump, name='daecore-wizard-output', daemon=True)
        try:
            os.set_blocking(read_fd, False)
            reader.start()
            yield
        finally:
            os.close(self._child_fd)
            self._child_fd = None
            stopped.set()
            if reader.ident is None:
                os.close(read_fd)
            else:
                reader.join()


def reported_problems(lines) -> list[tuple[int, list[str]]]:
    """Each failed row with the lines beneath it, once, and how far it is indented."""
    blocks: list[tuple[int, list[str]]] = []
    beneath = False
    for line in lines:
        text = line.lstrip()
        indent = len(line) - len(text)
        if text.startswith(('✗ ', 'x ')):
            blocks.append((indent, [line]))
            beneath = True
        elif beneath and text and indent > blocks[-1][0]:
            blocks[-1][1].append(line)
        else:
            beneath = False
    return [block for at, block in enumerate(blocks) if block not in blocks[:at]]
