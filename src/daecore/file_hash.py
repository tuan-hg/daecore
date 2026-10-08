"""Bounded-memory hashing shared by file producers and verifiers."""
from __future__ import annotations

import hashlib
from pathlib import Path


def sha256_file(path: Path | str) -> str:
    """Stream a file's SHA-256 without loading it fully into RAM."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


__all__ = ["sha256_file"]
