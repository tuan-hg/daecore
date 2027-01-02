"""Start the relay, send requests to it and wait for the responses."""
from __future__ import annotations

import itertools
import os
import sys
import time
import weakref
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import Condition
from typing import Any

from ._entry import Entry, connection
from ._errors import RUN_DOCTOR, DaecoreError, NextStep
from ._relay import Relay, to_line
from ._replies import daecore_version, read_response, version_numbers
from ._version import OLDEST_DAECORE, __version__
from .tools import RETRY

# In a measurement, more parallel calls were not faster and slowed down the searches of agents.
MAX_PARALLEL_CALLS = 2
# On Windows, Ctrl+C does not interrupt a waiting thread. So it wakes up this often to check.
_WAKE_UP_SECONDS = .1 if sys.platform == 'win32' else 3600

_RECONNECT: NextStep = ('Open a new connection.', 'agent', False)
_TRY_AGAIN: NextStep = ('Try again. If this keeps happening, run `daecore doctor`.', 'agent', True)
_RUN_UPDATE: NextStep = ('Run `daecore update`.', 'operator', False)


class _Request:
    """A request that waits for its response."""

    def __init__(self) -> None:
        self.response: dict[str, Any] | None = None
        # True once a tool call was sent completely, so Daecore may have run it.
        self.may_have_run = False


class Session:
    """One relay process and the requests that are waiting for it. All threads of the program can share it.

    ``_changed`` guards every attribute. Each change notifies the waiting threads.
    """

    def __init__(self, entry: Entry | None, folder: Path, hello: dict[str, Any]) -> None:
        self._entry, self._folder, self._hello = entry, folder, hello
        self._request_ids = itertools.count(1)
        self._closed = False
        self._reset()
        _SESSIONS.add(self)

    def _reset(self) -> None:
        self._changed = Condition()
        self._relay: Relay | None = None
        self._requests: dict[int, _Request] = {}
        self._connecting = False
        self._running_calls = 0

    def after_fork(self) -> None:
        """Give a forked child a session of its own. It needs a new lock, because a parent thread may hold the old one."""
        relay = self._relay
        self._reset()
        if relay is not None:
            relay.close_in_child()

    def close(self) -> None:
        """Cancel all running requests and stop the relay."""
        with self._changed:
            self._closed = True
            relay, self._relay = self._relay, None
            unanswered = [request_id for request_id, request in self._requests.items() if request.response is None]
            self._changed.notify_all()
        if relay is not None:
            for request_id in unanswered:
                relay.cancel(request_id)
            relay.close()

    def _wait_until(self, condition: Callable[[], bool], deadline: float) -> bool:
        """Return whether the condition became true in time. The caller holds the lock."""
        while not condition():
            if self._closed:
                raise DaecoreError('closed', 'This connection to Daecore is closed.', _RECONNECT)
            left = deadline - time.monotonic()
            if left <= 0:
                return False
            self._changed.wait(min(left, _WAKE_UP_SECONDS))
        return True

    def wait_before_retry(self, error: DaecoreError, deadline: float) -> None:
        """Wait as long as Daecore asked. Raise the error if a retry is not safe or would come too late."""
        if error.retry_after_ms is None or error.unconfirmed:
            raise error
        end = time.monotonic() + error.retry_after_ms / 1000
        if end >= deadline:
            raise error
        with self._changed:
            self._wait_until(lambda: False, end)

    @contextmanager
    def call_slot(self, deadline: float) -> Iterator[None]:
        """Wait until fewer than ``MAX_PARALLEL_CALLS`` calls are running."""
        with self._changed:
            if not self._wait_until(lambda: self._running_calls < MAX_PARALLEL_CALLS and not self._closed, deadline):
                raise DaecoreError('timed_out', 'The call did not run, because other calls of this program took too long.',
                                   _TRY_AGAIN)
            self._running_calls += 1
        try:
            yield
        finally:
            with self._changed:
                self._running_calls -= 1
                self._changed.notify_all()

    def connect(self, deadline: float) -> Relay:
        """Return the running relay. Start one if there is none or if the last one has exited."""
        with self._changed:
            if not self._wait_until(lambda: not self._connecting and not self._closed, deadline):
                raise DaecoreError('timed_out', 'The call did not run, because Daecore was not ready in time.', _TRY_AGAIN)
            if self._relay is not None and self._relay.exit_message is None:
                return self._relay
            self._connecting = True
            exited, self._relay = self._relay, None
        try:
            if exited is not None:
                exited.close()
            return self._start_relay(deadline)
        finally:
            with self._changed:
                self._connecting = False
                self._changed.notify_all()

    def _start_relay(self, deadline: float) -> Relay:
        entry = self._entry or connection()
        try:
            relay = Relay(entry, self._folder, self._on_message, self._on_exit)
        except OSError as exc:
            raise DaecoreError('connection_lost', f'The command that connects to Daecore did not start: {exc}.') from exc
        with self._changed:
            self._relay = relay
        try:
            self._check_version(relay, deadline)
        except BaseException:
            with self._changed:
                self._relay = None
            relay.close()
            raise
        return relay

    def _check_version(self, relay: Relay, deadline: float) -> None:
        """Wait until Daecore is ready, and raise an error if it is too old."""
        error: DaecoreError | None = None
        while True:
            try:
                response = self.send(relay, self._hello, deadline)
            except DaecoreError as exc:
                # Daecore's last error explains the delay better than a timeout does.
                raise (error if error and exc.code == 'timed_out' else exc) from None
            if 'error' not in response:
                break
            _, error = read_response(response)
            assert error is not None
            # This request runs no tool. Daecore 0.3.18 and older do not say so.
            error.unconfirmed = False
            self.wait_before_retry(error, deadline)
        found = daecore_version(response)
        if version_numbers(found) < version_numbers(OLDEST_DAECORE):
            raise DaecoreError('version_mismatch', f'daecore-sdk {__version__} needs Daecore {OLDEST_DAECORE} or later, '
                                                   f'but Daecore {found} is running.', _RUN_UPDATE)

    def send(self, relay: Relay, message: dict[str, Any], deadline: float,
             if_unconfirmed: NextStep = RETRY) -> dict[str, Any]:
        """Send a request and return the response.

        If no response comes and the tool may have run, the error tells the program to follow ``if_unconfirmed``.
        """
        request_id, request = next(self._request_ids), _Request()
        with self._changed:
            self._requests[request_id] = request
        try:
            self._write(relay, {**message, 'id': request_id}, request)
            with self._changed:
                self._wait_until(lambda: request.response is not None or relay.exit_message is not None, deadline)
                if request.response is not None:
                    return request.response
            raise self._no_response_error(relay.exit_message, message is self._hello,
                                          if_unconfirmed if request.may_have_run else None)
        except DaecoreError as exc:
            if exc.code == 'closed':
                exc.message, exc.unconfirmed = 'The connection was closed during this call.', request.may_have_run
            raise
        finally:
            with self._changed:
                del self._requests[request_id]
            if request.response is None:
                relay.cancel(request_id)

    def _write(self, relay: Relay, message: dict[str, Any], request: _Request) -> None:
        # Set before the write, because Ctrl+C can interrupt it after the relay has received the line.
        request.may_have_run = message['method'] == 'tools/call'
        try:
            relay.write(to_line(message))
        except (OSError, ValueError):
            # The relay exited before it received the whole line. `_on_exit` then ends the wait for a response.
            request.may_have_run = False

    @staticmethod
    def _no_response_error(exit_message: str | None, connecting: bool, if_unconfirmed: NextStep | None) -> DaecoreError:
        unconfirmed = if_unconfirmed is not None
        next_step = if_unconfirmed or _TRY_AGAIN
        if exit_message is None:
            return DaecoreError('timed_out', 'Daecore did not answer in time.', next_step, unconfirmed=unconfirmed)
        details = f': {exit_message}' if exit_message else '.'
        return DaecoreError('connection_lost', f'The connection to Daecore was lost{details}',
                            RUN_DOCTOR if connecting else next_step, unconfirmed=unconfirmed)

    def _on_message(self, message: dict[str, Any]) -> None:
        with self._changed:
            request = self._requests.get(message.get('id', 0))
            if request is not None and ('result' in message or 'error' in message):
                request.response = message
                self._changed.notify_all()

    def _on_exit(self) -> None:
        with self._changed:
            self._changed.notify_all()


_SESSIONS: weakref.WeakSet[Session] = weakref.WeakSet()


def _after_fork() -> None:
    for session in list(_SESSIONS):
        session.after_fork()


if hasattr(os, 'register_at_fork'):
    os.register_at_fork(after_in_child=_after_fork)
