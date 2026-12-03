"""The parent's checked input, bounded decoder pipe and child lifetime."""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import sysconfig
import threading
import time
import weakref
from concurrent.futures import Future
from contextlib import ExitStack, contextmanager
from pathlib import Path

from daecore import runtime_use
from daecore.document_extraction import frames, limits
from daecore.document_extraction.result import (
    DecoderCrashed,
    DecoderReplyRefused,
    DecoderStartFailed,
    DocumentExtractionError,
    ExtractedDocument,
    read_result,
)
from daecore.file_read import FileChangedError, ReadFailed, open_checked_regular
from daecore.input_budget import (
    DocumentLimitExceeded,
    InputBudgetExceeded,
    MemoryLimitExceeded,
    TimeLimitExceeded,
    charge,
    document_input_limit,
    limit_size,
)
from daecore.operation_files import WorkArea
from daecore.paths import home
from daecore.relay_support.environment import child_environment
from daecore.stage_timings import stage
from daecore.subprocesses import no_window_kwargs, stop_process_tree

_LOCK = threading.RLock()
_ACTIVE_RESOURCES = None


def decoder_command():
    libraries = dict.fromkeys(sysconfig.get_path(name) for name in ('purelib', 'platlib'))
    return [sys.executable, '-I', '-B', '-S', str(Path(__file__).with_name('entry.py')), *libraries]


def _input_bytes(path, suffix, digest):
    limit = document_input_limit(suffix)
    try:
        with open_checked_regular(path) as fd:
            size = os.fstat(fd).st_size
            if size > limit:
                raise DocumentLimitExceeded(path, f'input byte limit exceeded ({limit_size(limit)})')
            charge(allocation=size)
            with os.fdopen(fd, 'rb', closefd=False) as source:
                data = source.read(size)
    except FileChangedError:
        pass
    except MemoryError:
        raise MemoryLimitExceeded(path, 'insufficient memory for the document input') from None
    except OSError:
        return ExtractedDocument(None, 'malformed', 'malformed_document')
    else:
        if len(data) == size and hashlib.sha256(data).hexdigest() == digest:
            return data
    return ExtractedDocument(None, 'malformed', 'source_changed', 'input_changed')


class _Worker:
    def __init__(self, spawn=None):
        self.completed = 0
        self.io = None
        self.abort = False
        self.start_deadline = time.monotonic() + limits.STARTUP_SECONDS
        try:
            self.child = spawn() if spawn is not None else runtime_use.runtime_popen(
                decoder_command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                env=child_environment(),
                **(no_window_kwargs() if os.name == 'nt' else {'start_new_session': True}),
            )
        except OSError as exc:
            raise DecoderStartFailed(f'document extraction worker could not start: {exc}') from exc
        self.classify_exit = getattr(self.child, 'classify_exit', None)

    def _until(self, deadline, operation):
        # A child can stop reading as easily as it can stop writing. Both pipe ends run under the same timer.
        done = Future()

        def exchange():
            try:
                done.set_result(operation())
            except BaseException as exc:  # noqa: BLE001 - deliver the pipe operation's original exception to its owner
                done.set_exception(exc)

        self.io = threading.Thread(target=exchange, daemon=True)
        self.io.start()
        try:
            value = done.result(timeout=max(0, deadline - time.monotonic()))
            if time.monotonic() > deadline:
                raise TimeoutError
            return value
        except BaseException:
            self.abort = True
            raise

    def ready(self, digest):
        try:
            self._until(self.start_deadline, lambda: frames.receive(self.child.stdout, frames.READY, 0))
        except frames.InvalidFrame as exc:
            raise DecoderReplyRefused(f'invalid decoder ready frame: {exc}', input_sha256=digest) from exc
        except (EOFError, OSError) as exc:
            if self.classify_exit is not None:
                self.classify_exit(None, digest, self.start_deadline)
            raise DecoderStartFailed('document extraction worker did not become ready') from exc

    def extract(self, data, suffix, path, digest):
        number = self.completed + 1

        def request():
            frames.send(self.child.stdin, suffix.encode('ascii'), number, data)
            return frames.receive(self.child.stdout, frames.RESULT, number)

        try:
            deadline = time.monotonic() + limits.WORKER_SECONDS
            encoded = self._until(deadline, request)
        except TimeoutError:
            raise TimeLimitExceeded(
                path, f'document extraction time limit exceeded ({limits.WORKER_SECONDS:g} seconds)') from None
        except frames.InvalidFrame as exc:
            raise DecoderReplyRefused(f'{path}: {exc}', input_sha256=digest) from exc
        except (OSError, EOFError) as exc:
            if self.classify_exit is not None:
                self.classify_exit(path, digest, deadline)
            raise DecoderCrashed(f'{path}: document extraction worker failed', input_sha256=digest) from exc
        result = read_result(encoded, source=path, sha256=digest)
        self.completed = number
        return result, encoded

    def close(self):
        child = self.child
        if child is None:
            return
        if owned_close := getattr(child, 'close', None):
            # The Windows launcher owns its job, diagnostic pipe and confirmed reap on all exits.
            owned_close()
            if self.io is not None:
                self.io.join(timeout=1)
                if self.io.is_alive():
                    raise DocumentExtractionError('document extraction pipe did not close')
            self.child = None
            return
        if not self.abort:
            try:
                child.stdin.close()
                child.wait(timeout=1)
            except (OSError, subprocess.SubprocessError):
                self.abort = True
        # The confined POSIX exit classifier can already have reaped the decoder. Its process group
        # has no reader-created children and its numeric ID is then eligible for reuse.
        if self.abort and not (self.classify_exit is not None and child.returncode is not None):
            # Reap first. Closing a buffered pipe while the exchange thread holds it can itself block.
            failure = DocumentExtractionError('document extraction worker could not be stopped')
            stop_process_tree(child, failure)
            if getattr(failure, '__notes__', None):
                raise failure
        if self.io is not None:
            self.io.join(timeout=1)
            if self.io.is_alive():
                raise DocumentExtractionError('document extraction pipe did not close')
        try:
            child.stdin.close()
        except OSError:
            # Closing a buffered writer to a dead child can report its pending flush even after closing the fd.
            if not child.stdin.closed:
                raise
        child.stdout.close()
        self.child = None
        self.classify_exit = None


class _Resources:
    """Keep input leases retryable until their last decoder has stopped."""

    def __init__(self, on_close):
        self.stack = ExitStack()
        if on_close is not None:
            self.stack.callback(on_close)
        self.worker = None
        # Only the active decoder owner retains a verified wire reply, bounded by limits.RESULT_BYTES.
        self.verified = None
        self.closing = False

    def stop_worker(self):
        with _LOCK:
            self.verified = None
            if self.worker is not None:
                self.worker.close()
            if self.closing:
                self.stack.close()

    def close(self):
        with _LOCK:
            self.closing = True
            # Do not pop resource callbacks if stopping fails. The active
            # resource owner survives even a failed garbage-collection cleanup;
            # starting another decoder must retry this stop first.
            self.stop_worker()


class ExtractionSession:
    """One decoder at a time. Only a fresh heap's crash, limit or damaged-document verdict counts."""

    def __init__(self, *, on_close=None, spawn=None):
        from daecore.document_extraction.level import installed_decoder

        self.installation = installed_decoder()
        self._spawn = self.installation.program if self.installation is not None else spawn
        self._resources = _Resources(on_close)
        self._cleanup = weakref.finalize(self, self._resources.close)
        self._stop_owed = False

    @contextmanager
    def source_snapshot(self):
        """Release a temporary input after decoding, or after a failed stop retries."""
        with ExitStack() as temporary:
            work = temporary.enter_context(WorkArea(home()).allocate(
                'parser-input', reason='parser input copy is no longer in use'))
            try:
                yield work.payload
                # Ingestion can record a decoder failure and return normally. Retry an owed stop here, outside
                # that file's error handler, before the batch can give another file to this session.
                with _LOCK:
                    if self._stop_owed and not self._resources.closing:
                        self.stop_worker()
            finally:
                with _LOCK:
                    worker = self._resources.worker
                    if (self._stop_owed or self._resources.closing) and worker is not None and worker.child is not None:
                        self._resources.stack.callback(temporary.pop_all().close)

    def extract(self, path, *, suffix, sha256, reader_identity=None, validate=None):
        from daecore.document_extraction.level import installed_decoder, reading_paused

        with _LOCK:
            if self.installation is not installed_decoder() or reading_paused():
                raise ReadFailed('decoder_level')
            if self._resources.closing or self._stop_owed:
                raise DocumentExtractionError('document extraction session is closed')
            suffix = suffix.lower()
            key = None
            if validate is not None and reader_identity is not None:
                from daecore.document_extraction.providers import document_format

                key = sha256, document_format(suffix), hashlib.sha256(reader_identity.encode()).digest()
            encoded = None
            try:
                with stage('decode'):
                    data = _input_bytes(path, suffix, sha256)
                    if isinstance(data, ExtractedDocument):
                        result = data
                    elif self._resources.verified is not None and self._resources.verified[0] == key:
                        result = read_result(self._resources.verified[1], source=path, sha256=sha256)
                    else:
                        self._resources.verified = None
                        result, encoded = self._decode(data, suffix, path, sha256)
                    del data
            except BaseException as exc:
                try:
                    self.stop_worker()
                except Exception as cleanup:
                    if not isinstance(exc, DocumentLimitExceeded):
                        exc.add_note(f'document extraction cleanup failed: {cleanup}')
                        raise exc from cleanup
                    cleanup.add_note(str(exc))
                    raise cleanup from exc
                if not isinstance(exc, Exception) or isinstance(
                    exc, (InputBudgetExceeded, DocumentLimitExceeded, DocumentExtractionError)
                ):
                    raise
                raise DocumentExtractionError(f'{path}: document extraction failed') from exc
            if validate is None:
                return result
            checked = validate(result)
            if (key is not None and encoded is not None and result.document is not None
                    and _ACTIVE_RESOURCES is self._resources):
                self._resources.verified = key, encoded
            return checked

    def _decode(self, data, suffix, path, digest):
        global _ACTIVE_RESOURCES
        while True:
            worker = self._resources.worker
            if worker is None or worker.child is None:
                if _ACTIVE_RESOURCES is not None:
                    _ACTIVE_RESOURCES.stop_worker()
                worker = self._resources.worker = _Worker(self._spawn)
                _ACTIVE_RESOURCES = self._resources
                worker.ready(digest)
            reused = worker.completed > 0
            try:
                result, encoded = worker.extract(data, suffix, path, digest)
            except DecoderReplyRefused:
                worker.abort = True
                raise
            except TimeLimitExceeded:
                # The elapsed request deadline belongs to the parent, independent of the decoder heap.
                raise
            except (DocumentLimitExceeded, DecoderCrashed):
                if not reused:
                    raise
                worker.close()
                continue
            if reused and result.disposition == 'malformed':
                worker.close()
                continue
            if worker.completed >= limits.DOCUMENTS_PER_WORKER:
                worker.close()
            return result, encoded

    def stop_worker(self):
        with _LOCK:
            self._stop_owed = True
            self._resources.stop_worker()
            self._stop_owed = False

    def close(self):
        with _LOCK:
            self._resources.close()
            self._cleanup.detach()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            self.close()
        except Exception as cleanup:  # noqa: BLE001 - keep the extraction failure primary
            if exc is None:
                raise
            exc.add_note(f'document extraction cleanup failed: {cleanup}')
