"""A package index on this computer that can send parts of a file and counts what it sends."""
from __future__ import annotations

import hashlib
import re
import threading
from collections import Counter
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class PackageIndex:
    def __init__(self, folder: Path):
        self.folder = folder
        self.url = ''
        #: Bytes sent from each file.
        self.sent: Counter[str] = Counter()
        self.sends_parts = True
        #: So many answers break off in the middle.
        self.broken_answers = 0

    def page(self, project: str) -> bytes:
        links = [f'<a href="/files/{wheel.name}#sha256={hashlib.sha256(wheel.read_bytes()).hexdigest()}">{wheel.name}</a>'
                 for wheel in sorted(self.folder.glob(f'{project.replace("-", "_")}-*.whl'))]
        return f'<!DOCTYPE html><html><body>{"".join(links)}</body></html>'.encode()


@contextmanager
def package_index(folder: Path):
    """Serve the wheels in ``folder`` as an index at ``url``."""
    index = PackageIndex(folder)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, *_arguments):
            pass

        def do_HEAD(self):
            self._answer(body=False)

        def do_GET(self):
            self._answer(body=True)

        def _answer(self, *, body):
            section, _, name = self.path.strip('/').partition('/')
            if section == 'simple':
                # uv may use a page again for ten minutes, as it may with PyPI's.
                self._send(200, index.page(name), {'Content-Type': 'text/html', 'Cache-Control': 'max-age=600'}, body)
                return
            data = (index.folder / name).read_bytes()
            wanted = re.fullmatch(r'bytes=(\d+)-(\d*)', self.headers.get('Range', '')) if index.sends_parts else None
            headers = {'Accept-Ranges': 'bytes'} if index.sends_parts else {}
            if wanted is None:
                self._send(200, data, headers, body, name)
                return
            start, end = int(wanted[1]), min(int(wanted[2] or len(data) - 1), len(data) - 1)
            headers['Content-Range'] = f'bytes {start}-{end}/{len(data)}'
            self._send(206, data[start:end + 1], headers, body, name)

        def _send(self, status, data, headers, body, name=None):
            self.send_response(status)
            for header, value in {**headers, 'Content-Length': len(data)}.items():
                self.send_header(header, str(value))
            self.end_headers()
            if not body:
                return
            if name and index.broken_answers:
                index.broken_answers -= 1
                self.close_connection = True
                data = data[:len(data) // 2]
            index.sent[name] += len(data)
            self.wfile.write(data)

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    index.url = f'http://127.0.0.1:{server.server_port}/simple/'
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield index
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
