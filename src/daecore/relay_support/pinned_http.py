"""Pinned HTTP connection lifetime, including DNS and response deadlines.

Identity verification supplies the TLS context. This owner keeps expiry,
connection replacement and response cleanup on the same attempt.
"""
from __future__ import annotations

import contextlib
import threading
import time

from daecore.relay_support import protocol

# Resolver calls cannot be interrupted by closing a socket. Bound their number,
# keep them off sender threads, and never let an unresolved name authorize I/O.
_HTTP_RESOLVERS = threading.BoundedSemaphore(protocol.MAX_INFLIGHT_REQUESTS)


def _http_addresses(host, port, deadline):
    import ipaddress
    import socket

    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        address = None
    if address is not None:
        family = socket.AF_INET6 if address.version == 6 else socket.AF_INET
        return [(family, socket.SOCK_STREAM, 0, '', (host, port))]
    if deadline is None:
        return socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM)
    return _AddressResolution(host, port, deadline).wait()


class _AddressResolution:
    """Own one bounded resolver worker and its completion, even after timeout."""

    def __init__(self, host, port, deadline):
        self.host, self.port, self.deadline = host, port, deadline
        self.done, self.result = threading.Event(), []

    def _run(self):
        import socket

        try:
            self.result.append(socket.getaddrinfo(self.host, self.port, 0, socket.SOCK_STREAM))
        except BaseException as exc:  # noqa: BLE001 - settle this resolver's sole waiting caller
            self.result.append(exc)
        finally:
            _HTTP_RESOLVERS.release()
            self.done.set()

    def _start(self):
        if not _HTTP_RESOLVERS.acquire(timeout=max(0., self.deadline - time.monotonic())):
            raise TimeoutError('daemon name resolution deadline expired')
        try:
            threading.Thread(target=self._run, name='daecore-http-resolver', daemon=True).start()
        except BaseException:
            _HTTP_RESOLVERS.release()
            raise
    def wait(self):
        self._start()
        if not self.done.wait(max(0., self.deadline - time.monotonic())):
            raise TimeoutError('daemon name resolution deadline expired')
        if isinstance(self.result[0], BaseException):
            raise self.result[0]
        return self.result[0]


class Cancellation:
    """Let the stdin reader close whichever connection a request owns, now or once it opens."""

    def __init__(self):
        self.gate = threading.Lock()
        self.requested = False
        self.attempt = None

    def bind(self, attempt):
        with self.gate:
            self.attempt = attempt
            requested = self.requested
        if requested:
            attempt.cancel()

    def request(self):
        with self.gate:
            self.requested = True
            attempt = self.attempt
        if attempt is not None:
            attempt.cancel()


class HttpAttempt:
    """Own one connection's deadline and socket through response consumption.

    The timer and response share this owner. Closing a response retires its
    timer; expiry interrupts only the socket currently owned by this attempt.
    ``on_connect`` runs once a listener has taken the connection, before TLS.
    """

    def __init__(self, deadline, on_connect=None):
        self.deadline = deadline
        self.on_connect = on_connect
        self.gate = threading.Lock()
        self.active_socket = None
        self.finished = False
        self.cancelled = False
        self.timer = (None if self.deadline is None else
                      threading.Timer(max(0., self.deadline - time.monotonic()), self._expire_at_deadline))

    def check(self):
        if self.cancelled:
            raise ConnectionAbortedError('the host cancelled this request')
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise TimeoutError('daemon HTTP deadline expired')

    def cancel(self):
        # Sticky: closing one socket alone would let connection setup try the next address.
        self.cancelled = True
        self.expire()

    def _expire_at_deadline(self):
        # On Windows a timer can wake just before the monotonic deadline.
        # Closing then lets a reader mistake the interrupted body for EOF.
        remaining = self.deadline - time.monotonic()
        if remaining > 0:
            time.sleep(remaining)
        self.expire()

    def expire(self):
        import socket
        with self.gate:
            if not self.finished and self.active_socket is not None:
                # shutdown interrupts buffered reads even while makefile owns
                # another reference; close alone does not interrupt those reads.
                with contextlib.suppress(OSError):
                    self.active_socket.shutdown(socket.SHUT_RDWR)
                self.active_socket.close()

    def finish(self):
        with self.gate:
            self.finished = True
        if self.timer is not None:
            self.timer.cancel()

    def connect_socket(self, address, timeout=None, source_address=None):
        import socket
        error = OSError('daemon name resolved to no addresses')
        for family, kind, proto, _name, target in _http_addresses(*address, self.deadline):
            self.check()
            sock = socket.socket(family, kind, proto)
            try:
                with self.gate:
                    self.active_socket = sock
                    self.check()
                sock.settimeout(timeout if self.deadline is None else max(0., self.deadline - time.monotonic()))
                if source_address is not None:
                    sock.bind(source_address)
                sock.connect(target)
                # Told before the deadline check: the listener has taken this
                # connection however long this side took to notice.
                if self.on_connect is not None:
                    self.on_connect()
                self.check()
                return sock
            except OSError as exc:
                error = exc
                with self.gate:
                    self.active_socket = None
                    sock.close()
        raise error

    def connect(self, connection, context):
        from http.client import HTTPConnection

        self.check()
        if self.deadline is not None:
            connection.timeout = max(0., self.deadline - time.monotonic())
        HTTPConnection.connect(connection)
        # Publish the TLS socket before handshaking: expiry covers the handshake
        # and every later read, including buffered response bodies.
        with self.gate:
            self.active_socket = connection.sock
            self.check()
            connection.sock = context.wrap_socket(connection.sock, server_hostname=connection.host,
                                                  do_handshake_on_connect=False)
            self.active_socket = connection.sock
        connection.sock.do_handshake()
        self.check()

    def open(self, request, timeout, context, before_send):
        from urllib.error import HTTPError

        opener = _bounded_http_opener(self, context, before_send)
        if self.timer is not None:
            self.timer.daemon = True
            self.timer.start()
        try:
            self.check()
            response = opener.open(request, timeout=timeout)
            self.check()
            return response
        except HTTPError:
            # HTTPError owns a response body too; leave its deadline armed.
            raise
        except BaseException as exc:
            self.expire()
            self.finish()
            if isinstance(exc, Exception):
                # Expiry closes the socket from the timer's thread, which can surface as any error, even an AttributeError in ssl.
                self.check()
            raise


def _bounded_http_opener(attempt, context, before_send):
    """Adapt urllib's response and connection to the same attempt lifetime."""
    from http.client import HTTPResponse, HTTPSConnection
    from urllib.request import HTTPRedirectHandler, HTTPSHandler, ProxyHandler, build_opener

    class BoundedResponse(HTTPResponse):
        def read(self, *args, **kwargs):
            attempt.check()
            try:
                return super().read(*args, **kwargs)
            finally:
                # Windows can report our deadline shutdown as an aborted
                # connection; preserve the timeout even on that error path.
                attempt.check()

        def close(self):
            attempt.finish()
            super().close()

    class BoundedConnection(HTTPSConnection):
        response_class = BoundedResponse

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._create_connection = attempt.connect_socket

        def request(self, method, url, body=None, headers=None, *, encode_chunked=False):
            if self.sock is None:
                self.connect()
            attempt.check()
            if before_send is not None:
                body = before_send()
                headers = {key: value for key, value in (headers or {}).items()
                           if key.lower() != 'content-length'}
                headers['Content-Length'] = str(len(body))
            super().request(method, url, body, headers or {}, encode_chunked=encode_chunked)

        def connect(self):
            attempt.connect(self, context)

    class BoundedHTTPSHandler(HTTPSHandler):
        def https_open(self, req):
            return self.do_open(BoundedConnection, req, context=context)

    class NoRedirect(HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            return None

    # Otherwise HTTPSHandler loads system roots for an unused context on every request.
    return build_opener(ProxyHandler({}), BoundedHTTPSHandler(context=context), NoRedirect())
