"""Parent-side launch of the base interpreter in a Windows decoder job."""
from __future__ import annotations

import math
import os
import subprocess
import threading
import time
from contextlib import ExitStack
from pathlib import Path

from daecore.document_extraction import limits


def decoder_profile_sid(name: str) -> str:
    from daecore_core import _native

    return _native.decoder_profile_sid(name)


def create_decoder_profile(name: str) -> None:
    from daecore_core import _native

    _native.create_decoder_profile(name)


def delete_decoder_profile(name: str) -> None:
    from daecore_core import _native

    _native.delete_decoder_profile(name)


def _pipe(parent, child, *, child_reads):
    import msvcrt

    read, write = os.pipe()
    local, remote = (write, read) if child_reads else (read, write)
    child.callback(os.close, remote)
    try:
        stream = os.fdopen(local, 'wb' if child_reads else 'rb')
    except BaseException:
        os.close(local)
        raise
    return parent.enter_context(stream), msvcrt.get_osfhandle(remote)


class DecoderProcess:
    """Own the process, job and parent pipes through a confirmed stop."""

    def __init__(self, stdin, stdout, errors):
        self.stdin, self.stdout = stdin, stdout
        self._errors = errors
        self._owner = None
        self._drain = threading.Thread(target=self._discard, args=(errors,), daemon=True)

    @staticmethod
    def _discard(errors):
        scratch = bytearray(8192)
        while errors.readinto(scratch):
            pass

    @property
    def pid(self):
        return self._owner.pid

    def wait(self, timeout):
        """Return the exit status, or None if the decoder is still alive."""
        if timeout < 0:
            raise ValueError('negative decoder wait')
        return self._owner.wait(math.ceil(timeout * 1000))

    def terminate(self):
        self._owner.terminate()

    def begin_request(self):
        self._owner.take_memory_limit()  # Discard notifications from an earlier, completed request.

    def classify_exit(self, path, digest, deadline):
        from daecore.document_extraction.result import DecoderStartFailed, DocumentExtractionError
        from daecore.input_budget import MemoryLimitExceeded

        code = self.wait(max(0, deadline - time.monotonic()))
        if path is None:
            raise DecoderStartFailed('decoder stopped before ready', input_sha256=digest)
        if code is None:
            raise DocumentExtractionError('decoder pipe closed without a confirmed exit', input_sha256=digest)
        # NTSTATUS_NO_MEMORY, COMMITMENT_LIMIT and Chromium/PDFium's explicit OOM exception.
        if code in (0xC0000017, 0xC000012D, 0xE0000008) or self._owner.take_memory_limit():
            raise MemoryLimitExceeded(path, 'decoder allocation refused')

    def close(self):
        if self._owner is None:
            return
        if self.wait(0) is None:
            self.terminate()
            if self.wait(limits.WORKER_SECONDS) is None:
                raise TimeoutError('decoder job did not stop')
        self._drain.join(limits.WORKER_SECONDS)
        if self._drain.is_alive():
            raise TimeoutError('decoder diagnostic pipe did not close')
        try:
            self.stdin.close()
        except BrokenPipeError:
            if not self.stdin.closed:
                raise
        self.stdout.close()
        self._errors.close()
        self._owner = None

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()


def spawn_decoder(base_python: Path, entry: Path, libraries: tuple[Path, ...], profile: str) -> DecoderProcess:
    """Launch a trusted entry with only explicit package paths and three pipe ends."""
    try:
        from daecore_core import _native

        launch = _native.spawn_decoder
    except (ImportError, AttributeError) as error:
        raise OSError('Windows decoder confinement missing from the selected core') from error

    if not all(path.is_absolute() for path in (base_python, entry, *libraries)):
        raise ValueError('decoder program and package paths must be absolute')
    from daecore.windows_processes import DOCUMENT_READER, worker_image

    base_python = worker_image(base_python, DOCUMENT_READER)
    command = subprocess.list2cmdline([base_python, '-I', '-B', '-S', '-u', entry, '--parent-job', *libraries])
    with ExitStack() as parent:
        with ExitStack() as child:
            stdin, child_in = _pipe(parent, child, child_reads=True)
            stdout, child_out = _pipe(parent, child, child_reads=False)
            errors, child_err = _pipe(parent, child, child_reads=False)
            decoder = DecoderProcess(stdin, stdout, errors)
            decoder._owner = launch(base_python, command, entry.parent, profile,
                                    [child_in, child_out, child_err], limits.WORKER_BYTES,
                                    math.ceil(limits.WORKER_SECONDS * 1000))
        try:
            decoder._drain.start()
        except BaseException as start_error:
            try:
                decoder.terminate()
                if decoder.wait(limits.WORKER_SECONDS) is None:
                    raise TimeoutError('decoder job did not stop after diagnostic pipe setup failed')
            except OSError as stop_error:
                stop_error.decoder_process = decoder._owner
                raise stop_error from start_error
            raise
        parent.pop_all()
        return decoder
