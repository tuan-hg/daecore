"""A local stand-in for the model host, so that the real hub library downloads and fails as it would over a network."""
from __future__ import annotations

import contextlib
import hashlib
import http.server
import socket
import threading

BODY = bytes(range(256)) * 4096 * 24
"""24 MiB: the library's plain route reports every 10 MiB, so this takes three reports."""
REPO, FILE, REVISION = 'org/model', 'model.onnx', '0' * 40


class ModelHost(http.server.ThreadingHTTPServer):
    """Serves BODY under any name. ``drops`` answers break off after 11 MiB, and ``status`` replaces a good answer."""

    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(('127.0.0.1', 0), _Answer)
        self.requests: list[str] = []
        self.drops, self.status = 0, 200

    @property
    def url(self) -> str:
        return f'http://127.0.0.1:{self.server_port}'

    def handle_error(self, *_args) -> None:
        """A client that leaves early is part of these tests."""


class _Answer(http.server.BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *_args) -> None:
        """Nothing but the code under test may write to the terminal."""

    def _open(self, status: int, size: int) -> None:
        self.server.requests.append(f'{self.command} {self.path}')
        self.send_response(status)
        self.send_header('ETag', f'"{hashlib.sha256(BODY).hexdigest()}"')
        self.send_header('X-Repo-Commit', REVISION)
        self.send_header('Content-Length', str(size))
        self.end_headers()

    def do_HEAD(self) -> None:
        self._open(self.server.status, len(BODY) if self.server.status == 200 else 0)

    def do_GET(self) -> None:
        wanted = self.headers.get('Range')
        part = BODY[int(wanted.removeprefix('bytes=').partition('-')[0]) if wanted else 0:]
        self._open(206 if wanted else 200, len(part))
        if self.server.drops:
            self.server.drops -= 1
            self.wfile.write(part[:11 << 20])
            self.wfile.flush()
            self.connection.shutdown(socket.SHUT_RDWR)
            self.close_connection = True
        else:
            self.wfile.write(part)


@contextlib.contextmanager
def model_host():
    host = ModelHost()
    thread = threading.Thread(target=host.serve_forever, daemon=True)
    thread.start()
    try:
        yield host
    finally:
        host.shutdown()
        host.server_close()
        thread.join(5)
