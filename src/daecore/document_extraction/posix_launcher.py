"""Parent-side launch and exit classification for the confined POSIX decoder."""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from daecore.document_extraction.result import DecoderStartFailed, DocumentExtractionError
from daecore.input_budget import TimeLimitExceeded


class DecoderProcess(subprocess.Popen):
    def classify_exit(self, path, digest, deadline):
        # EOF can precede waitpid reporting the exit. Use only the original request's remaining time.
        try:
            code = self.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            if path is None:
                raise DecoderStartFailed('confined decoder did not become ready in time', input_sha256=digest) from None
            raise DocumentExtractionError(f'{path}: decoder closed its pipe without a confirmed exit',
                                          input_sha256=digest) from None
        if path is None:
            if code == os.EX_UNAVAILABLE:
                raise DecoderStartFailed(f'{sys.platform} decoder confinement unavailable at startup',
                                         input_sha256=digest)
            raise DecoderStartFailed(f'confined decoder stopped before ready (exit {code})', input_sha256=digest)
        if code == -signal.SIGXCPU:
            raise TimeLimitExceeded(path, 'document decoder CPU limit reached')
        # Native allocators can abort or trap after ENOMEM. waitpid cannot distinguish those
        # exits from other native aborts. Keep passages until there is a decisive reader result.
        if code in {-signal.SIGABRT, -signal.SIGILL, -signal.SIGTRAP}:
            raise DocumentExtractionError(f'{path}: decoder aborted without a confirmed cause', input_sha256=digest)
        if code == -signal.SIGSYS or code == -signal.SIGKILL:
            reason = ('decoder system call refused' if code == -signal.SIGSYS
                      else 'decoder killed by the system (policy or resource interruption)')
            raise DocumentExtractionError(f'{path}: {reason}', input_sha256=digest)


def spawn_decoder(base_python: Path, entry: Path, libraries: tuple[Path, ...]) -> DecoderProcess:
    """The calling runtime holds its pin. The decoder inherits only its standard streams."""
    if sys.platform not in ('linux', 'darwin'):
        raise OSError('POSIX decoder policy unavailable on this system')
    try:
        from daecore_core import _native

        launch = _native.spawn_posix_decoder
    except (ImportError, AttributeError) as error:
        raise OSError('POSIX decoder confinement missing from the selected core') from error

    return launch(DecoderProcess, base_python, entry, libraries)
