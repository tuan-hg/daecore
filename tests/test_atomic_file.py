from __future__ import annotations

import errno
from pathlib import Path

from daecore import _atomic_file


def test_atomic_write_retries_transient_replace_failure(
    tmp_path: Path,
    monkeypatch,
) -> None:
    destination = tmp_path / "state.json"
    destination.write_bytes(b"old")
    real_replace = _atomic_file.os.replace
    attempts = 0

    def flaky_replace(source, target):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise PermissionError(errno.EACCES, "sharing violation")
        return real_replace(source, target)

    monkeypatch.setattr(_atomic_file.os, "replace", flaky_replace)
    monkeypatch.setattr(
        _atomic_file,
        "_is_transient_replace_error",
        lambda _exc: True,
        raising=False,
    )
    monkeypatch.setattr(_atomic_file.time, "sleep", lambda _delay: None, raising=False)

    assert _atomic_file.atomic_write_bytes(destination, b"new") is True
    assert destination.read_bytes() == b"new"
    assert attempts == 2
