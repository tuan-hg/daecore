"""Exercise the packaged checker with the Linux release image's own loader and libraries."""
from __future__ import annotations

import hashlib
import os
import signal
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


def _read(stream):
    size = int.from_bytes(stream.read(4), 'little')
    assert 0 < size <= 66_560
    payload = stream.read(size)
    assert len(payload) == size
    return payload


def _observe(child, mode, root):
    key = b'DCF1\t' + os.urandom(16).hex().encode() + b'\t' + mode + b'\t'
    request = key + b'\t' + os.fsencode(root)
    child.stdin.write(len(request).to_bytes(4, 'little') + request)
    child.stdin.flush()
    reply = _read(child.stdout)
    assert reply.startswith(key + b'present\t'), reply
    assert reply.endswith(b'\t' + os.fsencode(root)), reply


def exercise(program, root):
    with subprocess.Popen([program], env={}, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
        try:
            assert _read(child.stdout) == b'DCF1\tready'
            for mode in (b'workspace', b'folder'):
                _observe(child, mode, root)
            child.stdin.close()
            assert child.wait(timeout=5) == 0
        finally:
            if child.poll() is None:
                child.kill()


def check_wheel(directory, digest):
    wheel, = directory.glob('*.whl')
    with wheel.open('rb') as stream:
        assert hashlib.file_digest(stream, 'sha256').hexdigest() == digest
        with zipfile.ZipFile(stream) as package:
            checker = package.read('daecore/_relay/daecore-file-check')
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch).resolve() / 'private β'
        root.mkdir()
        program = root / 'daecore-file-check'
        program.write_bytes(checker)
        program.chmod(0o700)
        exercise(program, root)


if __name__ == '__main__':
    assert os.confstr('CS_GNU_LIBC_VERSION') == 'glibc 2.28'
    signal.alarm(30)
    check_wheel(Path(sys.argv[1]), sys.argv[2])
