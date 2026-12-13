"""Enroll new managed environments and record their verified terminal outcome.

The handover enrolls a runtime on the launcher's Python, so this module and what it
imports stay standard library only. A runtime's own interpreter names its site folder:
the caller's may be a different Python, whose path the runtime would never load.
"""
from __future__ import annotations

import json
import os
import subprocess
import uuid
from pathlib import Path

from daecore import runtime_use
from daecore.private_files import open_private


def _publish_record(root: Path, record: dict) -> None:
    from daecore._atomic_file import publish_bytes

    publish_bytes(root / runtime_use.RUNTIME_USE_RECORD, json.dumps(record, sort_keys=True).encode('utf-8'),
                  owner_home=root.parent.parent)


def enroll_runtime(root: Path, *, control_pool: Path | None = None) -> None:
    """Claim a new directory before any installer or application child runs in it."""
    root = Path(root).absolute()
    if not runtime_use.is_managed_runtime_location(root):
        raise OSError('runtime enrollment requires an immediate managed environment directory')
    runtime_use.runtime_directory_identity(root)
    pool = runtime_use.runtime_control_directory(root.parent.parent) if control_pool is None else Path(control_pool)
    runtime_use.ensure_runtime_control_pool(pool, root.parent.parent)
    _publish_record(root, {'protocol': runtime_use.RUNTIME_USE_PROTOCOL, 'id': uuid.uuid4().hex,
                           'control': str(pool), 'state': 'staged'})


def _site_packages(python: Path) -> Path:
    """Where this interpreter loads ``.pth`` files, asked of it and not of the caller."""
    done = subprocess.run(
        [str(python), '-I', '-S', '-c', "import sysconfig; print(sysconfig.get_path('purelib'))"],
        capture_output=True, text=True, encoding='utf-8', check=False,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0,
    )
    if done.returncode or not done.stdout.strip():
        raise OSError(f'runtime interpreter did not name its site folder: {done.stderr.strip()}')
    return Path(done.stdout.strip())


def install_runtime_hook(root: Path) -> None:
    """Make every later interpreter start pin this runtime.

    Keeping the hook outside the distribution means package upgrades cannot remove it.
    """
    root = Path(root).absolute()
    python = root / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    site = _site_packages(python)
    site.mkdir(parents=True, exist_ok=True)
    source = Path(runtime_use.__file__).read_bytes()
    for path, contents in (
        (site / '_daecore_runtime_use.py', source),
        (site / '_daecore_runtime_use.pth',
         b'import _daecore_runtime_use; _daecore_runtime_use.hold_runtime_startup()\n'),
    ):
        with os.fdopen(open_private(path), 'wb') as stream:
            stream.write(contents)
    prepare_process_names(root)


def prepare_process_names(root: Path) -> None:
    """Give the managed interpreter recognizable names without copying it.

    No setup preview, ordinary start or status read writes program files.
    Never replace an existing path or add files to the user's own Python.
    """
    from _daecore_entry import managed_python_root
    from daecore.private_files import control_directory
    from daecore.relay_support import processes, runtime_selection

    if not runtime_use.is_managed_runtime_location(root):
        return
    python = runtime_selection.venv_base_python(root)
    private = managed_python_root().absolute()
    if python is None or not python.is_relative_to(private):
        return

    def link(source, name, *, relative=False):
        try:
            with control_directory(source.parent, trusted=True) as parent:
                target = source.with_name(name)
                if relative:
                    os.symlink(source.name, name, dir_fd=parent)
                elif os.name == 'nt':
                    os.link(source, target)
                else:
                    os.link(source.name, name, src_dir_fd=parent, dst_dir_fd=parent, follow_symlinks=False)
        except (OSError, NotImplementedError):
            # Some volumes cannot link. Launchers check identity every time.
            pass

    if os.name == 'nt':
        link(python, processes.HOST_IMAGE)
        link(python.with_name('pythonw.exe'), processes.RELAY_IMAGE)
    else:
        link(root / 'bin' / 'python', processes.HOST_IMAGE, relative=True)
        link(python, processes.RELAY_IMAGE)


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
