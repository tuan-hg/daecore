"""Run the relay, the small program that passes requests to Daecore.

The SDK writes one JSON message per line to the relay's standard input and reads the responses from its output.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ._entry import Entry, relay_environment

if sys.platform == 'win32':
    _FLAGS = subprocess.CREATE_NO_WINDOW
else:
    _FLAGS = 0
# Seconds to wait for the relay to exit before it is killed.
_EXIT_TIMEOUT = 2.0


def to_line(message: dict[str, Any]) -> bytes:
    """Encode a message for the relay.

    Raises ``ValueError`` for values that JSON cannot hold and for invalid Unicode. The relay would ignore such a line,
    and the caller would wait for a response that never comes.
    """
    return json.dumps(message, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8') + b'\n'


class Relay:
    """A running relay process.

    ``on_message`` is called for each message from the relay, and ``on_exit`` after it has exited. Both are called from
    a background thread.
    """

    # What the relay printed to standard error before it exited, or None while it runs.
    exit_message: str | None = None

    def __init__(self, entry: Entry, folder: Path, on_message: Callable[[dict[str, Any]], None],
                 on_exit: Callable[[], None]) -> None:
        # bufsize=0, because a forked child would otherwise inherit a partly filled buffer.
        self._process = process = subprocess.Popen(
            [entry['command'], *entry['args']], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            cwd=folder, env=relay_environment(entry), bufsize=0, creationflags=_FLAGS,
        )
        assert process.stdin and process.stdout and process.stderr
        self._stdin, self._stdout, self._stderr = process.stdin, process.stdout, process.stderr
        self._on_message, self._on_exit = on_message, on_exit
        self._write_lock = threading.Lock()
        self._line_end = b''
        self._stderr_tail = b''
        self._stderr_reader = threading.Thread(target=self._read_stderr, name='daecore-stderr', daemon=True)
        self._stdout_reader = threading.Thread(target=self._read_stdout, name='daecore-stdout', daemon=True)
        self._stderr_reader.start()
        self._stdout_reader.start()

    def write(self, line: bytes) -> None:
        with self._write_lock:
            rest = memoryview(self._line_end + line)
            # Ctrl+C can interrupt this loop in the middle of a line. The next write then ends that line first.
            self._line_end = b'\n'
            while rest:
                rest = rest[self._stdin.write(rest) or 0:]
            self._line_end = b''

    def cancel(self, request_id: int) -> None:
        """Cancel a request. The relay sends no response for it."""
        try:
            self.write(to_line({'jsonrpc': '2.0', 'method': 'notifications/cancelled', 'params': {'requestId': request_id}}))
        except (OSError, ValueError):
            pass  # The relay has already exited.

    def close(self) -> None:
        """Close the relay's input, which makes it exit. Kill it if it does not."""
        with self._write_lock:
            self._stdin.close()
        try:
            self._process.wait(_EXIT_TIMEOUT)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()
        for thread, pipe in ((self._stdout_reader, self._stdout), (self._stderr_reader, self._stderr)):
            thread.join(_EXIT_TIMEOUT)
            if not thread.is_alive():
                pipe.close()

    def close_in_child(self) -> None:
        """Close the pipes that a forked child inherited. Otherwise the relay would not exit with the parent."""
        for pipe in (self._stdin, self._stdout, self._stderr):
            pipe.close()
        self._process.returncode = 0

    def _read_stdout(self) -> None:
        rest = b''
        while data := self._read(self._stdout):
            *lines, rest = (rest + data).split(b'\n')
            for line in lines:
                self._handle_line(line)
        self._stderr_reader.join(_EXIT_TIMEOUT)
        self.exit_message = self._stderr_tail.decode('utf-8', errors='replace').strip()
        self._on_exit()

    def _handle_line(self, line: bytes) -> None:
        try:
            message = json.loads(line)
        except ValueError:
            return
        if isinstance(message, dict):
            self._on_message(message)

    def _read_stderr(self) -> None:
        while data := self._read(self._stderr):
            self._stderr_tail = (self._stderr_tail + data)[-2000:]

    @staticmethod
    def _read(pipe: Any) -> bytes:
        try:
            return os.read(pipe.fileno(), 65536)
        except (OSError, ValueError):
            return b''
