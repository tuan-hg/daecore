"""Create a folder for a test the way Daecore creates its own work folders."""
from __future__ import annotations

from pathlib import Path


def private_mkdir(path: Path) -> Path:
    """Create ``path``, and any parent that is missing, for the owner alone.

    A plain ``mkdir`` takes the process's default permissions, which on most POSIX systems let
    other accounts read the folder. Daecore refuses to use a work folder like that, so a test
    that stands in for the product creating one has to create it as the product does. Windows
    folders take their parent's access list, and the mode changes nothing there.
    """
    for folder in (*reversed(path.parents), path):
        if not folder.exists():
            folder.mkdir(mode=0o700)
    return path
