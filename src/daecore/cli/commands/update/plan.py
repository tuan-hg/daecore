"""The plan an update's handover wrote for the runtime it built."""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class UpdatePlan:
    """What the handover decided before this runtime took over.

    ``source`` is the local source tree this update installs. Without one it installs the published release.
    ``staging`` holds this update's files until the launcher removes it.
    """

    venv_root: Path
    source: str | None
    current_version: str
    version: str
    runtime_name: str
    wheels: tuple[str, ...] = ()
    core_identity: str | None = None
    core_built: str | None = None
    events: tuple[dict, ...] = ()
    repair_relay: bool = False
    staging: Path | None = None


def venv_root_of(executable: str | Path | None = None) -> Path:
    """Root of the venv this CLI runs from (parent of Scripts/bin)."""
    exe = Path(executable or sys.executable).resolve()
    return exe.parent.parent


def build_plan(args) -> UpdatePlan:
    """Read the plan an update's handover wrote for this runtime."""
    path = getattr(args, 'handover', None)
    if not path:
        raise ValueError('an update starts from the Daecore command: run `daecore update`')
    from daecore import __version__

    try:
        payload = json.loads(Path(path).read_text(encoding='utf-8'))
        return UpdatePlan(
            venv_root=venv_root_of(),
            source=payload['source'],
            current_version=__version__,
            version=payload['version'],
            runtime_name=payload['runtime_name'],
            wheels=tuple(payload.get('wheels', ())),
            core_identity=payload.get('core_identity'),
            core_built=payload.get('core_built'),
            events=tuple(payload.get('events', ())),
            repair_relay=payload.get('repair_relay') is True,
            staging=Path(path).parent,
        )
    except (OSError, KeyError, TypeError) as exc:
        raise ValueError(f'the update plan could not be read: {exc}') from exc


__all__ = ['UpdatePlan', 'build_plan', 'venv_root_of']
