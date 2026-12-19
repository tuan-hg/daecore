"""A survey records the difference between an empty folder and one it could not inspect."""

import pytest

from daecore import filesystem_walk
from daecore.eligibility.survey_walk import survey_workspace
from daecore.ignore_policy import WorkspaceIgnore


@pytest.mark.parametrize('state', ['empty', 'unlistable', 'replaced-by-file'])
def test_an_unobservable_root_cannot_prove_an_empty_workspace(tmp_path, monkeypatch, state):
    root = tmp_path / 'root'
    if state == 'replaced-by-file':
        root.write_bytes(b'a file is not a workspace folder')
    else:
        root.mkdir()
    if state == 'unlistable':
        scandir = filesystem_walk.os.scandir
        def list_directory(path):
            if filesystem_walk.logical_path(path) == root.resolve():
                raise PermissionError('cannot list root')
            return scandir(path)
        monkeypatch.setattr(filesystem_walk.os, 'scandir', list_directory)
    survey = survey_workspace(root, discovers=True, ignore_rules=WorkspaceIgnore(root))
    assert survey.files == {}
    assert survey.complete == (state == 'empty')
    if state != 'empty':
        assert survey.error or survey.unlisted
