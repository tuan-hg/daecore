"""Lease a private directory for a decoder run and retire each capture independently."""
from __future__ import annotations

import stat
import uuid
from contextlib import ExitStack

from daecore.operation_files.results import WorkError
from daecore.operation_files.work_area import WorkArea
from daecore.paths import home


def input_lease():
    return WorkArea(home()).allocate('parser-input', reason='parser input copy is no longer in use')


def _identity(path):
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise WorkError('decoder input directory was replaced or linked')
    return info.st_dev, info.st_ino


class InputGroup:
    """One lease per session, independent of decoder process recycling."""

    def __init__(self):
        self._lease = ExitStack()
        self._group = None
        self._active = 0
        self._retiring = False

    def _open(self):
        with ExitStack() as pending:
            group = pending.enter_context(input_lease())
            group.payload.mkdir(mode=0o700)
            self._identity = _identity(group.payload)
            self._lease = pending.pop_all()
            self._group = group

    def _directory(self):
        directory = self._group.payload_for('parser-input')
        if _identity(directory) != self._identity:
            raise WorkError('decoder input directory identity changed')
        return directory

    def acquire(self):
        if self._retiring:
            raise WorkError('decoder input group is retiring')
        if self._group is None:
            self._open()
        try:
            path = self._directory() / uuid.uuid4().hex
        except BaseException:
            self.close()
            raise
        self._active += 1
        return path

    def release(self, path):
        self._active -= 1
        try:
            self._directory()
            path.unlink(missing_ok=True)
        except (OSError, WorkError):
            # A locked file belongs to normal group cleanup. Never hand this directory out again.
            self._retiring = True
        finally:
            if self._retiring:
                self.close()

    def close(self):
        self._retiring = True
        if self._active == 0:
            self._lease.close()
            self._group = None
            self._retiring = False
