"""What a setup target holds now, in the form a merge engine's apply takes."""
from __future__ import annotations

import hashlib
from pathlib import Path


def on_disk(path: Path) -> str | None:
    """SHA-256 of the target's current bytes, or ``None`` when it does not exist.

    A direct engine call applies its plan to whatever the target holds now;
    the setup executor passes the preimage its plan was computed against.
    """
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except FileNotFoundError:
        return None
