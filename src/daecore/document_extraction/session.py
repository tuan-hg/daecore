"""The parent's checked input, bounded decoder pipe and child lifetime."""
from __future__ import annotations

import hashlib
import os
import subprocess
import threading
import time
import weakref
from concurrent.futures import Future
from contextlib import ExitStack, contextmanager

from daecore.document_extraction import frames, limits
from daecore.document_extraction._inputs import InputGroup, input_lease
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
from daecore.stage_timings import stage
from daecore.subprocesses import stop_process_tree

_LOCK = threading.RLock()
_ACTIVE_RESOURCES = None


def _read_input(path, limit):
    with open_checked_regular(path) as fd:
        size = os.fstat(fd).st_size
        if size > limit:
            raise DocumentLimitExceeded(path, f'input byte limit exceeded ({limit_size(limit)})')
        charge(allocation=size)
        with os.fdopen(fd, 'rb', closefd=False) as source:
            return size, source.read(size)


def _input_bytes(path, suffix, digest):
    limit = document_input_limit(suffix)
    try:
        size, data = _read_input(path, limit)
    except FileChangedError:
        pass
    except MemoryError:
        raise MemoryLimitExceeded(path, 'insufficient memory for the document input') from None
    except OSError as exc:
        raise ReadFailed('input_unreadable') from exc
    else:
        if len(data) == size and hashlib.sha256(data).hexdigest() == digest:
            return data
    return ExtractedDocument(None, 'malformed', 'source_changed', 'input_changed')


class _Worker:
    def __init__(self, spawn):
        self.completed = 0
        self.io = None
        self.abort = False
        self.start_deadline = time.monotonic() + limits.STARTUP_SECONDS
        try:
            self.child = spawn()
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

    def _exchange(self, suffix, number, data):
        if begin := getattr(self.child, 'begin_request', None):
            begin()
        frames.send(self.child.stdin, suffix.encode('ascii'), number, data)
        return frames.receive(self.child.stdout, frames.RESULT, number)

    def extract(self, data, suffix, path, digest):
        number = self.completed + 1
        try:
            deadline = time.monotonic() + limits.WORKER_SECONDS
            encoded = self._until(deadline, lambda: self._exchange(suffix, number, data))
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

    def recycle_if_due(self):
        if self.completed >= limits.DOCUMENTS_PER_WORKER:
            self.close()

    def close(self):
        if self.child is None:
            return
        if owned_close := getattr(self.child, 'close', None):
            # The Windows launcher owns its job, diagnostic pipe and confirmed reap.
            owned_close()
            self._join_exchange()
        else:
            self._stop_child()
            self._join_exchange()
            self._close_pipes()
            self.classify_exit = None
        self.child = None

    def _stop_child(self):
        if not self.abort:
            try:
                self.child.stdin.close()
                self.child.wait(timeout=1)
            except (OSError, subprocess.SubprocessError):
                self.abort = True
        # A confined POSIX worker may already be reaped and its process group number reused.
        reaped = self.classify_exit is not None and self.child.returncode is not None
        if self.abort and not reaped:
            self._abort_tree()

    def _abort_tree(self):
        failure = DocumentExtractionError('document extraction worker could not be stopped')
        stop_process_tree(self.child, failure)
        if getattr(failure, '__notes__', None):
            raise failure

    def _join_exchange(self):
        if self.io is not None:
            self.io.join(timeout=1)
            if self.io.is_alive():
                raise DocumentExtractionError('document extraction pipe did not close')

    def _close_pipes(self):
        # Closing a buffered pipe before reaping its reader can block on the exchange thread.
        try:
            self.child.stdin.close()
        except OSError:
            if not self.child.stdin.closed:
                raise
        self.child.stdout.close()


class _Resources:
    """Keep input leases retryable until their last decoder has stopped."""

    def __init__(self, on_close):
        self.stack = ExitStack()
        if on_close is not None:
            self.stack.callback(on_close)
        self.inputs = InputGroup()
        self.stack.callback(self.inputs.close)
        self.after_stop = ExitStack()
        self.worker = None
        # Only the active decoder owner retains a verified wire reply, bounded by limits.RESULT_BYTES.
        self.verified = None
        self.closing = False

    def release_snapshot(self, path):
        with _LOCK:
            self.inputs.release(path)

    def retain_if_running(self, temporary):
        if self.worker is not None and self.worker.child is not None:
            self.after_stop.callback(temporary.pop_all().close)

    def stop_worker(self):
        with _LOCK:
            self.verified = None
            if self.worker is not None:
                self.worker.close()
            self.after_stop.close()
            if self.closing:
                self.stack.close()

    def close(self):
        with _LOCK:
            self.closing = True
            # A failed finalizer leaves the active owner and its callbacks available for a stop retry.
            self.stop_worker()


class ExtractionSession:
    """One decoder at a time. Only a fresh heap's crash, limit or damaged-document verdict counts."""

    def __init__(self, *, on_close=None):
        from daecore.document_extraction.level import installed_decoder

        self.installation = installed_decoder()
        self._resources = _Resources(on_close)
        self._cleanup = weakref.finalize(self, self._resources.close)
        self._stop_owed = False

    @contextmanager
    def source_snapshot(self, *, shared=False):
        """Release a temporary input after decoding, or after a failed stop retries."""
        with ExitStack() as temporary:
            path = self._snapshot_path(temporary, shared)
            try:
                yield path
                # Retry a stop that ingestion handled as a file failure before admitting more work.
                with _LOCK:
                    if self._stop_owed and not self._resources.closing:
                        self.stop_worker()
            finally:
                with _LOCK:
                    if self._stop_owed or self._resources.closing:
                        self._resources.retain_if_running(temporary)

    def _snapshot_path(self, temporary, shared):
        if not shared:
            return temporary.enter_context(input_lease()).payload
        with _LOCK:
            self._require_open()
            path = self._resources.inputs.acquire()
            temporary.callback(self._resources.release_snapshot, path)
            return path

    def _require_open(self):
        if self._resources.closing or self._stop_owed:
            raise DocumentExtractionError('document extraction session is closed')

    def _admit(self):
        """Check for a pause published by another process before each start and send."""
        from daecore.document_extraction.level import installed_decoder, reading_paused

        if self.installation is not installed_decoder() or reading_paused():
            raise ReadFailed('decoder_level')

    def extract(self, path, *, suffix, sha256, reader_identity=None, validate=None):
        with _LOCK:
            self._admit()
            self._require_open()
            suffix = suffix.lower()
            key = self._reply_key(suffix, sha256, reader_identity, validate)
            result, encoded = self._checked_read(path, suffix, sha256, key)
            if validate is None:
                return result
            checked = validate(result)
            self._cache_verified(key, result, encoded)
            return checked

    def _cache_verified(self, key, result, encoded):
        if key is None or encoded is None:
            return
        if result.document is not None and _ACTIVE_RESOURCES is self._resources:
            self._resources.verified = key, encoded

    def _checked_read(self, path, suffix, digest, key):
        try:
            with stage('decode'):
                return self._read(path, suffix, digest, key)
        except BaseException as exc:
            self._stop_after_failure(exc)
            if not isinstance(exc, Exception) or isinstance(
                exc, (InputBudgetExceeded, DocumentLimitExceeded, DocumentExtractionError, ReadFailed)
            ):
                raise
            raise DocumentExtractionError(f'{path}: document extraction failed') from exc

    @staticmethod
    def _reply_key(suffix, digest, reader_identity, validate):
        if validate is None or reader_identity is None:
            return None
        from daecore.document_extraction.providers import document_format

        return digest, document_format(suffix), hashlib.sha256(reader_identity.encode()).digest()

    def _read(self, path, suffix, digest, key):
        data = _input_bytes(path, suffix, digest)
        if isinstance(data, ExtractedDocument):
            return data, None
        verified = self._resources.verified
        if verified is not None and verified[0] == key:
            return read_result(verified[1], source=path, sha256=digest), None
        self._resources.verified = None
        del verified  # Release a stale wire reply before allocating the next one.
        return self._decode(data, suffix, path, digest)

    def _stop_after_failure(self, exc):
        try:
            self.stop_worker()
        except Exception as cleanup:
            if not isinstance(exc, DocumentLimitExceeded):
                exc.add_note(f'document extraction cleanup failed: {cleanup}')
                raise exc from cleanup
            cleanup.add_note(str(exc))
            raise cleanup from exc

    def _ready_worker(self, digest):
        global _ACTIVE_RESOURCES
        worker = self._resources.worker
        if worker is None or worker.child is None:
            self._admit()
            if _ACTIVE_RESOURCES is not None:
                _ACTIVE_RESOURCES.stop_worker()
            worker = self._resources.worker = _Worker(self.installation.program)
            _ACTIVE_RESOURCES = self._resources
            worker.ready(digest)
        return worker

    def _decode(self, data, suffix, path, digest):
        while True:
            worker = self._ready_worker(digest)
            self._admit()
            reused = worker.completed > 0
            try:
                result, encoded = self._request(worker, data, suffix, path, digest)
            except TimeLimitExceeded:
                raise  # The deadline belongs to the parent, not the decoder heap.
            except (DocumentLimitExceeded, DecoderCrashed):
                if not reused:
                    raise
                worker.close()
                continue
            if reused and result.disposition == 'malformed':
                worker.close()
                continue
            worker.recycle_if_due()
            return result, encoded

    @staticmethod
    def _request(worker, data, suffix, path, digest):
        try:
            return worker.extract(data, suffix, path, digest)
        except DecoderReplyRefused:
            worker.abort = True
            raise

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
