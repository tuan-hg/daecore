"""The `Daecore` class. Its methods for the tools are in the generated file `tools.py`."""
from __future__ import annotations

import os
import time
from collections.abc import Callable, Collection, Iterator
from pathlib import Path
from typing import Any, ParamSpec, Self, TypeVar, cast

from ._entry import Entry
from ._errors import DaecoreError, NextStep
from ._relay import to_line
from ._replies import MADE_FOR, META, daecore_version, read_response
from ._session import Session
from ._version import MADE_FROM, __version__
from .tools import RETRY, Tools

P = ParamSpec('P')
R = TypeVar('R')

_PROTOCOL_VERSION = '2026-07-28'
_FIX_ARGUMENT: NextStep = ('Correct the argument.', 'agent', False)


class Daecore(Tools):
    """A connection to the Daecore on this computer.

    Use it in a ``with`` block, or call :meth:`close` when you are done. Daecore keeps running while a connection is
    open. Threads can share one connection.

    Args:
        app: The name of your program. Daecore stores it with every memory that the program saves.
        workspace: The project folder whose documents a search covers. The default is the current folder.
        timeout: The longest time in seconds that a call may take, including the time that Daecore needs to start.
        connection: The command that connects to Daecore. By default it comes from the file that `daecore setup` writes.
    """

    def __init__(self, app: str, *, workspace: str | os.PathLike[str] | None = None, timeout: float = 120,
                 connection: Entry | None = None) -> None:
        folder = Path(workspace or '.').resolve()
        if not app.strip():
            raise DaecoreError('invalid_request', '`app` is empty.', _FIX_ARGUMENT, field='app')
        if not folder.is_dir():
            raise DaecoreError('invalid_request', f'The workspace folder {folder} does not exist.', _FIX_ARGUMENT,
                               field='workspace')
        self._app, self._timeout = app, timeout
        self._hello = self._message('server/discover')
        self._session = Session(connection, folder, self._hello)
        try:
            self._session.connect(time.monotonic() + timeout)
        except BaseException:
            self._session.close()
            raise

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the connection and cancel the calls that are still running."""
        self._session.close()

    def pages(self, method: Callable[P, R], *args: P.args, **arguments: P.kwargs) -> Iterator[R]:
        """Yield every page of a long result, for example ``memory.pages(memory.browse, query=...)``."""
        while True:
            page = method(*args, **arguments)
            yield page
            # Only the cursor says whether more pages follow. A page without items can still have one.
            cursor = cast(dict[str, Any], page).get('cursor')
            if cursor is None:
                return
            arguments['cursor'] = cursor

    def _call(self, tool: str, arguments: dict[str, Any], *, nullable: Collection[str] = (),
              if_unconfirmed: NextStep = RETRY) -> Any:
        """Call a tool and return its reply.

        ``None`` means that the program did not pass an argument. Only the arguments in ``nullable`` are sent as null.
        If the call fails after the tool may have run, the error tells the program to follow ``if_unconfirmed``.
        """
        given = {name: value for name, value in arguments.items() if value is not None or name in nullable}
        message = self._message('tools/call', name=tool, arguments=given)
        deadline = time.monotonic() + self._timeout
        while True:
            with self._session.call_slot(deadline):
                response = self._session.send(self._session.connect(deadline), message, deadline, if_unconfirmed)
            reply, error = read_response(response)
            if error is None:
                return reply
            if error.code in {'unknown_tool', 'invalid_arguments'}:
                raise self._with_versions(error, response, deadline)
            self._session.wait_before_retry(error, deadline)

    def _message(self, method: str, **params: Any) -> dict[str, Any]:
        meta = {META + 'protocolVersion': _PROTOCOL_VERSION, META + 'clientCapabilities': {},
                META + 'clientInfo': {'name': self._app, 'version': __version__}}
        message = {'jsonrpc': '2.0', 'method': method, 'params': {**params, '_meta': meta}}
        try:
            to_line(message)
        except UnicodeEncodeError as exc:
            raise DaecoreError('invalid_request', 'The arguments contain invalid Unicode text, such as half of an emoji.',
                               _FIX_ARGUMENT) from exc
        except ValueError as exc:
            raise DaecoreError('invalid_request', f'The arguments cannot be sent as JSON: {exc}.', _FIX_ARGUMENT) from exc
        return message

    def _with_versions(self, error: DaecoreError, response: dict[str, Any], deadline: float) -> DaecoreError:
        """Add both versions to an error that can mean that Daecore has changed a tool since this package was made."""
        try:
            found = (daecore_version(response)
                     or daecore_version(self._session.send(self._session.connect(deadline), self._hello, deadline)))
        except DaecoreError:
            found = ''
        if found and found != MADE_FROM:
            error.message = f'{error.message} Daecore {found} is running, but {MADE_FOR}'
        return error
