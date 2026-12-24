"""Fetch model files through the hub library, which reports to a listener here and writes nothing to the terminal."""
from __future__ import annotations

import contextlib
import inspect
import logging
import os
import threading
import time
import warnings
from collections.abc import Callable, Iterator
from contextvars import ContextVar, copy_context
from dataclasses import dataclass
from itertools import count
from pathlib import Path
from urllib.parse import urlsplit

from daecore.filesystem_walk import physical_path
from daecore.inference.model.assets import ArtifactFile

CONNECTING = 'connecting'
NO_CONNECTION = 'no connection, trying again'
SERVER_BUSY = 'the server is busy, trying again'

# The library tries a request again by itself, for about 40 seconds and on its faster route for 75. A connection that is
# still down then gets this many tries in all, this far apart, and none once this long has passed without a byte.
# Files that arrived are kept, so each try continues from them.
_TRIES = 3
_PAUSE_SECONDS = 5.0
_PATIENCE_SECONDS = 90.0
# The library's faster route is compiled code, which raises a plain RuntimeError with its HTTP client's words.
_FAST_ROUTE_UNREACHABLE = 'error sending request'
_BUSY = frozenset({408, 429})


class HubUnreachable(ConnectionError):
    """The model host did not deliver a file. The text says why in a reader's words, and ``remedy`` what clears it."""

    def __init__(self, problem: str = '', remedy: str = '', *, temporary: bool = False) -> None:
        super().__init__(problem)
        self.remedy, self.temporary = remedy, temporary


@dataclass(frozen=True, slots=True)
class TransferState:
    """A download as its listener hears it: the bytes that are here, how many of them this run fetched, and why
    nothing arrives when nothing does. ``steady`` says that bytes are reported as they arrive, so that a silence
    means that none do."""

    done: int
    total: int
    fetched: int
    waiting: str = ''
    steady: bool = False


_LISTENER: ContextVar[Callable[[TransferState], None] | None] = ContextVar('daecore_transfer_listener', default=None)


@contextlib.contextmanager
def observe_transfers(listener: Callable[[TransferState], None]) -> Iterator[None]:
    """Tell ``listener`` about every model download that starts in this context."""
    token = _LISTENER.set(listener)
    try:
        yield
    finally:
        _LISTENER.reset(token)


class Transfer:
    """The download of one bundle's files. Its listener hears from the first fetch on, so files that are here stay
    silent, and an error of the listener never reaches the download."""

    def __init__(self, total: int) -> None:
        self._total = total
        self._listener = _LISTENER.get()
        # The library counts on a thread of its own, which knows neither this context's screen nor its observers.
        self._context = copy_context()
        self._lock = threading.Lock()
        self._fetching = False
        self._here = self._fetched = self._arrived = 0
        self._waiting = ''
        self._steady = False
        self._heard = 0.0  # when the last byte arrived, or the wait for one began

    def have(self, size: int) -> None:
        """Count a file that is already here."""
        self._change(here=self._here + size)

    def connected(self, *, steady: bool) -> None:
        self._change(waiting='', steady=steady)

    def reached(self, size: int) -> None:
        """Take how much of the file on its way is here. It falls when a file has to start again."""
        if size > self._arrived:
            self._change(arrived=size, waiting='', heard=time.monotonic())
        elif size < self._arrived:
            self._change(arrived=size)

    def held_up(self, words: str) -> None:
        self._change(waiting=words)

    def _change(self, **values) -> None:
        with self._lock:
            for name, value in values.items():
                setattr(self, f'_{name}', value)
            if self._listener is None or not self._fetching:
                return
            state = TransferState(self._here + self._arrived, self._total, self._fetched + self._arrived,
                                  self._waiting, self._steady)
            with contextlib.suppress(Exception):
                self._context.run(self._listener, state)

    def fetch(self, repo: str, item: ArtifactFile, *, revision: str, folder: Path) -> Path:
        """Download one file into ``folder``, trying again when the connection drops for a moment."""
        library = _library()
        self._fetching, self._heard = True, time.monotonic()
        if not self._fetched:
            self.held_up(CONNECTING)
        with _heard_by(self), warnings.catch_warnings():
            warnings.simplefilter('ignore')
            # The library adds names after its own length checks, so it gets a folder that is safe for long paths.
            options = {'revision': revision, 'local_dir': str(physical_path(folder)), **self._reporting(library, item)}
            for tries in count(1):
                try:
                    path = Path(library.hf_hub_download(repo, item.source_path, **options))
                    break
                except Exception as exc:
                    failure = _failure(exc, library)
                    if failure is None:
                        raise
                    if not failure.temporary or tries == _TRIES or time.monotonic() - self._heard > _PATIENCE_SECONDS:
                        raise failure from exc
                time.sleep(_PAUSE_SECONDS)
                self.reached(0)  # What had arrived of this file is gone.
        size = item.download_bytes
        self._change(here=self._here + size, fetched=self._fetched + size, arrived=0, waiting='')
        return path

    def _reporting(self, library, item: ArtifactFile) -> dict[str, object]:
        """How the library reports this file. A version that takes no progress class of ours draws nothing instead."""
        if 'tqdm_class' in inspect.signature(library.hf_hub_download).parameters:
            return {'tqdm_class': _receiver(self, item.download_bytes)}
        library.utils.disable_progress_bars()
        return {}


def _receiver(transfer: Transfer, size: int) -> type:
    """The class the library takes for its progress bar, which tells ``transfer`` how much of one file is here."""

    class Receiver:
        def __init__(self, *_args, total=None, initial=0, **options) -> None:
            self.total, self.n = total, initial
            self._received = initial
            # Only the faster route, whose bar has a format of its own, reports as bytes arrive. The plain one
            # reports every 10 MiB, and tells its own silences.
            transfer.connected(steady='bar_format' in options)

        def update(self, count=1) -> None:
            """Bytes written to the file."""
            self.n += count
            self._tell()

        def update_transfer(self, count=1) -> None:
            """Bytes received, which run ahead of the written ones on a slow connection."""
            self._received += count
            self._tell()

        def _tell(self) -> None:
            transfer.reached(min(size, int(max(self.n, self._received))))

        def __enter__(self):
            return self

        def __exit__(self, *_error) -> None:
            """Nothing is drawn, so nothing is cleared."""

        def __getattr__(self, _name):
            """Whatever else a version of the library asks of its bar, such as a new speed beside it."""
            return lambda *_args, **_options: None

    return Receiver


# The library logs from the thread that asked for the file, so its words reach that file's own transfer.
_CURRENT: ContextVar[Transfer | None] = ContextVar('daecore_current_transfer', default=None)


@contextlib.contextmanager
def _heard_by(transfer: Transfer) -> Iterator[None]:
    token = _CURRENT.set(transfer)
    try:
        yield
    finally:
        _CURRENT.reset(token)


class _LibraryLog(logging.Handler):
    """Hears the library's warnings, which say why nothing arrives."""

    def emit(self, record: logging.LogRecord) -> None:
        transfer = _CURRENT.get()
        with contextlib.suppress(Exception):
            words = _trouble(record.getMessage())
            if transfer is not None and words:
                transfer.held_up(words)


def _trouble(message: str) -> str:
    if message.startswith(('HTTP Error', 'Rate limited')):
        return SERVER_BUSY
    if 'thrown while requesting' in message or message.startswith('Error while downloading'):
        return NO_CONNECTION
    return ''


_LOG = _LibraryLog()


def _library():
    """The hub library, silenced. The variables count only before its first import. Without the telemetry one it also
    asks its own server which agent program runs it."""
    os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
    os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING', '1')
    try:
        import huggingface_hub
        import huggingface_hub.file_download
    except ImportError as exc:  # pragma: no cover - a base dependency
        raise RuntimeError('huggingface_hub is required to download the models') from exc
    # Loading its download code gives its log a handler that writes to the terminal, so ours goes in after that. It
    # also hands every message up.
    log = logging.getLogger('huggingface_hub')
    log.handlers[:], log.propagate = [_LOG], False
    log.setLevel(logging.WARNING)
    return huggingface_hub


def _failure(exc: Exception, library) -> HubUnreachable | None:
    """``exc`` in a reader's words when the host or the connection is at fault, and ``None`` for any other error."""
    causes = list(_causes(exc))
    host = urlsplit(library.constants.ENDPOINT).hostname or library.constants.ENDPOINT
    if any(type(cause).__name__ == 'OfflineModeIsEnabled' for cause in causes):
        return HubUnreachable('HF_HUB_OFFLINE is set, so nothing can be downloaded', 'unset HF_HUB_OFFLINE')
    status = next(filter(None, map(_status, causes)), None)
    if status is not None and status not in _BUSY and status < 500:
        return HubUnreachable(f'{host} refused the download (error {status})')
    if status is not None:
        return HubUnreachable(f'{host} is too busy (error {status})', 'wait a few minutes', temporary=True)
    if _is_connection_fault(exc):
        return HubUnreachable(f'{host} could not be reached', 'check the internet connection', temporary=True)
    return None


def _causes(exc: BaseException) -> Iterator[BaseException]:
    seen: set[int] = set()
    cause: BaseException | None = exc
    while cause is not None and id(cause) not in seen:
        seen.add(id(cause))
        yield cause
        cause = cause.__cause__ or cause.__context__


def _status(exc: BaseException) -> int | None:
    """The status of the answer behind ``exc``, when the host did answer."""
    return getattr(getattr(exc, 'response', None), 'status_code', None)


def _is_connection_fault(exc: Exception) -> bool:
    from huggingface_hub.errors import LocalEntryNotFoundError

    # The library reports a host it cannot reach as a file found neither online nor on this device. A connection that
    # breaks later comes from its HTTP client: `requests` before version 1, `httpx` since.
    return (isinstance(exc, LocalEntryNotFoundError) or _FAST_ROUTE_UNREACHABLE in str(exc)
            or type(exc).__module__.partition('.')[0] in {'httpx', 'requests'})


__all__ = [
    'CONNECTING',
    'NO_CONNECTION',
    'SERVER_BUSY',
    'HubUnreachable',
    'Transfer',
    'TransferState',
    'observe_transfers',
]
