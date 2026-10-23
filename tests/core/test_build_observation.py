"""Build identity never certifies source bytes hidden by an incomplete walk."""
import errno
import os
from pathlib import Path

import pytest

from daecore.package_build import source_tree_hash


def test_source_identity_refuses_an_unreadable_nested_directory(tmp_path, monkeypatch):
    source = tmp_path / 'src' / 'daecore'
    source.mkdir(parents=True)
    module = source / '__init__.py'
    module.write_text('VALUE = 1\n')
    before = source_tree_hash(str(tmp_path))
    module.write_text('VALUE = 2\n')
    assert source_tree_hash(str(tmp_path)) != before
    original = os.scandir

    def scan(path):
        if Path(path) == source:
            raise PermissionError(errno.EACCES, 'source scan denied', str(source))
        return original(path)

    monkeypatch.setattr(os, 'scandir', scan)
    with pytest.raises(PermissionError, match='source scan denied'):
        source_tree_hash(str(tmp_path))
