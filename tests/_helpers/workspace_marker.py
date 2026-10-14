"""A workspace's disabled marker, as `daecore disable <workspace>` leaves it."""
from __future__ import annotations

from pathlib import Path

from daecore.relay_support.identity import project_sentinel_path


def write_workspace_marker(home: Path, project: Path) -> Path:
    """Create ``project`` and its disabled marker under ``home``."""
    project.mkdir(parents=True, exist_ok=True)
    marker = project_sentinel_path(home, project)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text('{}', encoding='utf-8')
    return marker
