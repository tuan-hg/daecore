"""Enroll new managed environments and record their verified terminal outcome."""
from __future__ import annotations

import json
import os
import sysconfig
import uuid
from pathlib import Path

from daecore import runtime_use
from daecore.private_files import open_private


def _publish_record(root: Path, record: dict) -> None:
    from daecore._atomic_file import publish_bytes

    publish_bytes(root / runtime_use.RUNTIME_USE_RECORD, json.dumps(record, sort_keys=True).encode('utf-8'),
                  owner_home=root.parent.parent)


def enroll_runtime(root: Path, *, control_pool: Path | None = None) -> None:
    """Only a newly created venv, before any installer or application child runs."""
    root = Path(root).absolute()
    if not runtime_use.is_managed_runtime_location(root):
        raise OSError('runtime enrollment requires an immediate managed environment directory')
    runtime_use.runtime_directory_identity(root)
    pool = runtime_use.runtime_control_directory(root.parent.parent) if control_pool is None else Path(control_pool)
    runtime_use.ensure_runtime_control_pool(pool, root.parent.parent)
    # The default venv uses this interpreter's version and layout. Keeping the
    # hook outside the distribution means package upgrades cannot remove it.
    site = Path(sysconfig.get_path('purelib', vars={'base': str(root), 'platbase': str(root)}))
    site.mkdir(parents=True, exist_ok=True)
    source = Path(runtime_use.__file__).read_bytes()
    for path, contents in (
        (site / '_daecore_runtime_use.py', source),
        (site / '_daecore_runtime_use.pth',
         b'import _daecore_runtime_use; _daecore_runtime_use.hold_runtime_startup()\n'),
    ):
        with os.fdopen(open_private(path), 'wb') as stream:
            stream.write(contents)
    _publish_record(root, {'protocol': runtime_use.RUNTIME_USE_PROTOCOL, 'id': uuid.uuid4().hex,
                           'control': str(pool), 'state': 'staged'})


def record_runtime_outcome(root: Path, *, verified: bool) -> None:
    """Terminal evidence changes fallback eligibility, never process ownership."""
    record = runtime_use.runtime_use_record(root)
    if record is None:
        raise OSError('runtime lacks tracked process use; its existing files remain retained')
    _publish_record(root, {**record, 'state': 'verified' if verified else 'failed'})


def prepare_runtime_candidate(root: Path) -> None:
    """Revoke a reused environment's fallback claim before validating it again."""
    record = runtime_use.runtime_use_record(root)
    if record is None:
        raise OSError('candidate process ownership is unknown; stage a new environment')
    _publish_record(root, {**record, 'state': 'staged'})
