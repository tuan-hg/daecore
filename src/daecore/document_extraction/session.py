"""One build's bounded decoder process and disk-backed extraction results."""
from __future__ import annotations

import hashlib
import json
import os
import queue
import subprocess
import threading
import weakref
from contextlib import ExitStack, contextmanager

from daecore import runtime_use
from daecore.document_extraction import limits
from daecore.document_extraction.result import (
    DecoderCrashed,
    DecoderStartFailed,
    DocumentExtractionError,
    read_result,
)
from daecore.file_hash import sha256_file
from daecore.input_budget import (
    CaptureBudget,
    DocumentLimitExceeded,
    InputBudgetExceeded,
    TimeLimitExceeded,
)
from daecore.operation_files import WorkArea
from daecore.paths import home
from daecore.relay_support.environment import child_environment
from daecore.subprocesses import no_window_kwargs, python_module_command, stop_process_tree

_LOCK = threading.RLock()
_ACTIVE_RESOURCES = None
_DOCUMENTS_PER_WORKER = 32


class _Worker:
    def __init__(self, request):
        self.request = request
        self.completed = 0
        self.timed_out = False
        self.reader = None
        try:
            self.child = runtime_use.runtime_popen(
                python_module_command('daecore.document_extraction.worker', str(request)),
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                env=child_environment(),
                **(no_window_kwargs() if os.name == 'nt' else {'start_new_session': True}),
            )
        except OSError as exc:
            raise DecoderStartFailed(f'document extraction worker could not start: {exc}') from exc

    def extract(self, path, suffix, sha256, output):
        encoded = json.dumps([str(path), suffix, sha256, str(output)]).encode('utf-8')
        if len(encoded) > 128 * 1024:
            raise DocumentExtractionError('document extraction request exceeds its limit')
        self.request.write_bytes(encoded)
        child = self.child
        response = queue.Queue(maxsize=1)
        self.reader = threading.Thread(target=lambda: response.put(child.stdout.read(1)), daemon=True)
        self.reader.start()
        try:
            child.stdin.write(b'.')
            child.stdin.flush()
        except OSError:
            reply = None  # A decoder that died while idle fails like one that died while decoding.
        else:
            try:
                reply = response.get(timeout=limits.WORKER_SECONDS)
            except queue.Empty:
                self.timed_out = True
                raise TimeLimitExceeded(
                    path, f'document extraction time limit exceeded ({limits.WORKER_SECONDS:g} seconds)') from None
        if reply != b'.':
            raise DecoderCrashed(f'{path}: document extraction worker failed; '
                                 'check provider installation and worker resource limits', input_sha256=sha256)
        self.reader.join()
        self.completed += 1

    def close(self):
        child = self.child
        if child is None:
            return
        try:
            child.stdin.close()
            child.wait(timeout=1)
        except (OSError, subprocess.SubprocessError):
            failure = DocumentExtractionError('document extraction worker could not be stopped')
            stop_process_tree(child, failure)
            if getattr(failure, '__notes__', None):
                raise failure from None
        finally:
            if self.reader is not None:
                self.reader.join(timeout=1)
        self.child = None
        child.stdout.close()


class _Resources:
    """Keep input leases retryable until their last decoder has stopped."""

    def __init__(self, on_close):
        self.stack = ExitStack()
        if on_close is not None:
            self.stack.callback(on_close)
        self.worker = None
        self.closing = False

    def stop_worker(self):
        with _LOCK:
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
    """Share only verified results from this operation, never workspace sidecars.

    One decoder heap is live per parent process. It is recycled after 32 inputs;
    every request retains its own externally enforced deadline. The OS memory cap
    belongs to the decoder process, so a limit, a failure or a damaged-file result
    in a reused decoder is retried once in a fresh one before it counts. A document over its own limit
    stops only its decoder, and the session serves the next document; any other
    failure closes the session. Exports keep raw snapshots and rederive results
    in the receiving process.
    """

    def __init__(self, *, budget=None, on_close=None):
        self._resources = _Resources(on_close)
        self._cleanup = weakref.finalize(self, self._resources.close)
        self._root = None
        self._budget = budget
        self._results = {}
        self._closed = False

    @contextmanager
    def source_snapshot(self):
        """Release a temporary input after decoding, or after a failed stop retries."""
        with ExitStack() as temporary:
            work = temporary.enter_context(WorkArea(home()).allocate(
                'document-admission', reason='document admission input is no longer in use'))
            try:
                yield work.payload
            finally:
                with _LOCK:
                    worker = self._resources.worker
                    if self._closed and worker is not None and worker.child is not None:
                        self._resources.stack.callback(temporary.pop_all().close)

    def extract(self, path, *, suffix, sha256):
        with _LOCK:
            if self._closed:
                raise DocumentExtractionError('document extraction session is closed')
            try:
                if self._root is None:
                    work = self._resources.stack.enter_context(WorkArea(home()).allocate(
                        'document-extraction', reason='document projections have been consumed'))
                    work.payload.mkdir(mode=0o700)
                    self._root = work.payload
                    if self._budget is None:
                        self._budget = CaptureBudget(self._root)
                key = (suffix.lower(), sha256)
                cached = self._results.get(key)
                if cached is not None:
                    output, digest = cached
                    if sha256_file(path) != sha256 or sha256_file(output) != digest:
                        raise DocumentExtractionError(f'{path}: document extraction input or result changed')
                    return read_result(output, source=path, sha256=sha256)
                self._budget.check(path, timed=False)
                output = self._root / (hashlib.sha256(repr(key).encode()).hexdigest() + '.json')
                result = self._decode(path, key, output)
                self._budget.reserve(output.stat().st_size, path, copied=True, timed=False)
                self._results[key] = (output, sha256_file(output))
                return result
            except DocumentLimitExceeded:
                raise  # Only this document's decoder stopped; the session serves the next one.
            except BaseException as exc:
                self._closed = True
                try:
                    self.stop_worker()
                except Exception as cleanup:  # noqa: BLE001 - preserve the primary extraction failure
                    exc.add_note(f'document extraction cleanup failed: {cleanup}')
                if not isinstance(exc, Exception) or isinstance(exc, InputBudgetExceeded | DocumentExtractionError):
                    raise
                raise DocumentExtractionError(f'{path}: document extraction failed') from exc

    def _decode(self, path, key, output):
        global _ACTIVE_RESOURCES
        while True:
            worker = self._resources.worker
            if worker is None or worker.child is None:
                if _ACTIVE_RESOURCES is not None:
                    _ACTIVE_RESOURCES.stop_worker()
                worker = self._resources.worker = _Worker(self._root / 'request.json')
                _ACTIVE_RESOURCES = self._resources
            reused = worker.completed > 0
            try:
                worker.extract(path, *key, output)
                result = read_result(output, source=path, sha256=key[1])
                if reused and result.disposition == 'malformed' and result.cause is None:
                    # A damaged-file result from a decoder that served earlier documents proves nothing
                    # about this one: only a fresh decoder's answer counts.
                    worker.close()
                    output.unlink(missing_ok=True)
                    continue
            except (DocumentLimitExceeded, DocumentExtractionError) as exc:
                # Earlier documents can leave the shared heap fragmented. A
                # timeout is per request and is final; only a fresh decoder's
                # memory limit or failure counts.
                if reused and not worker.timed_out:
                    worker.close()
                    output.unlink(missing_ok=True)
                    continue
                if isinstance(exc, DocumentLimitExceeded):
                    try:
                        worker.close()
                    except DocumentExtractionError as failure:
                        failure.add_note(str(exc))  # A decoder that cannot stop ends the session.
                        raise
                    output.unlink(missing_ok=True)
                raise
            if worker.completed >= _DOCUMENTS_PER_WORKER:
                worker.close()
            return result

    def stop_worker(self):
        self._resources.stop_worker()

    def close(self):
        with _LOCK:
            self._closed = True
            self._resources.close()
            self._results.clear()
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
