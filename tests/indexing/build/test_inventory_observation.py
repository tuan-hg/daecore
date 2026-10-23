"""Missing-source authorization never authorizes unreadable-source deletion."""
from __future__ import annotations

import errno
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.retrieval.build.inventory import InventoryUnreadableError, capture_current_inventory
from daecore.retrieval.delta import delta_update_for_file


def _config(root):
    source = SimpleNamespace(name='guide', path='guide.md', path_glob=None, glob=None,
                             recursive=False, exclude_globs=(), parser='markdown')
    return SimpleNamespace(workspace_id='ws', repo_root=root, sources=(source,))


@pytest.mark.parametrize('denied_part', ['root', 'anchor'])
@pytest.mark.parametrize('allow_missing', [False, True])
def test_access_error_never_becomes_an_authorized_deletion(tmp_path, monkeypatch, denied_part, allow_missing):
    guide = tmp_path / 'guide.md'
    guide.write_text('the retained source')
    config = _config(tmp_path)
    previous = capture_current_inventory([config])
    denied = tmp_path if denied_part == 'root' else guide
    original = os.stat

    def inspect(path, *args, **kwargs):
        if not isinstance(path, int) and Path(path) == denied:
            raise PermissionError(errno.EACCES, 'cannot inspect source', str(denied))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(os, 'stat', inspect)
    with pytest.raises(InventoryUnreadableError, match='cannot inspect source'):
        capture_current_inventory([config], previous=previous, allow_missing_roots=allow_missing)


def test_missing_override_does_not_accept_a_root_replaced_by_a_file(tmp_path):
    root = tmp_path / 'root'
    root.write_text('not a directory')
    with pytest.raises(InventoryUnreadableError, match='workspace root'):
        capture_current_inventory([_config(root)], allow_missing_roots=True)


def test_delta_refuses_inaccessible_source_before_opening_a_writer(tmp_path, monkeypatch):
    guide = tmp_path / 'guide.md'
    guide.write_text('the retained source')
    original = os.stat

    def inspect(path, *args, **kwargs):
        if not isinstance(path, int) and Path(path) == guide:
            raise PermissionError(errno.EACCES, 'cannot inspect source', str(guide))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(os, 'stat', inspect)
    with pytest.raises(PermissionError):
        delta_update_for_file(_config(tmp_path), guide)
