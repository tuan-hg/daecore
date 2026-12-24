"""What setup's work writes while the wizard owns the screen, and the problems reported in it."""
from __future__ import annotations

import io
import os
import re
import threading
from collections import deque
from contextlib import contextmanager

from daecore.term.wizard import literal_transcript_line


class Transcript(io.TextIOBase):
    """Bound Python and child output without lending either the terminal screen."""
    encoding = 'utf-8'

    def __init__(self):
        self.lines = deque(maxlen=160)
        self.pending = ''
        self._lock = threading.Lock()
        self._child_fd = None

    def write(self, value):
        with self._lock:
            lines = re.split(r'\r\n|\r|\n', self.pending + value)
            self.lines.extend(literal_transcript_line(line[-4096:]) for line in lines[:-1])
            self.pending = lines[-1][-4096:]
        return len(value)

    def snapshot(self):
        with self._lock:
            return (*self.lines, *((literal_transcript_line(self.pending),) if self.pending else ()))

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
