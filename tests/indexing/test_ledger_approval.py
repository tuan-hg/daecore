"""A setup or ``add`` build: a ledger candidate brought to exactly the files an approval listed."""
from __future__ import annotations

import os
from datetime import timedelta

import pytest

from daecore.retrieval import sweep
from daecore.retrieval.build.ledger_publication import CannotPublish, publish_ledger_candidate
from daecore.retrieval.build.loss_checks import LossNotProven
from daecore.retrieval.build.workspaces import Approval, ApprovalStale, check_approval
from daecore.storage.index import file_ledger
from tests._authority_fixtures import sync_authority_with_registry
from tests._helpers.git import run_git
from tests._helpers.held_files import held_open
from tests.indexing.test_ledger_candidate import (
    _DOCS,
    _NOW,
    _forced_fresh,
    _note,
    _passage_ids,
    _reads,
    _rows,
    _texts,
    _unlistable,
    _Workspaces,
)
from tests.indexing.test_ledger_publication import _owes, _served, _settle_served
from tests.indexing.test_sweep import _NOTE, _T0, _Workspace
from tests.indexing.test_sweep import _unlistable as _unlistable_in

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')


def test_a_restart_sweep_cannot_finish_an_interrupted_add_by_listing_the_remaining_files(tmp_path):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE})
    workspace.write('docs/new.md', _NOTE + b'new')
    assert workspace.sweep(_T0).due == {'docs/new.md': 'new'}
    with workspace.connect() as conn:
        sweep.owe_sweep(conn, 'ws-a', file_ledger.INITIAL_INDEXING, _T0)
        assert file_ledger.initial_indexing(conn, ('ws-a',))

    workspace.sweep(_T0 + timedelta(minutes=1))
    with workspace.connect() as conn:
        assert file_ledger.initial_indexing(conn, ('ws-a',))
    assert workspace.drain(_T0 + timedelta(minutes=1)) == {'docs/new.md': 'indexed'}
    with workspace.connect() as conn:
        assert not file_ledger.initial_indexing(conn, ('ws-a',))
    workspace.write('docs/later.md', _NOTE + b'later')
    assert workspace.sweep(_T0 + timedelta(minutes=2)).due == {'docs/later.md': 'new'}
    with workspace.connect() as conn:
        assert not file_ledger.initial_indexing(conn, ('ws-a',))


@pytest.mark.parametrize(('folder', 'still_open'), [('docs/private', False), ('.', True)])
def test_a_first_read_nobody_can_make_yet_does_not_keep_an_add_open(tmp_path, folder, still_open):
    """It waits in a folder that cannot be listed. While the project's own folder cannot be, the add stays open."""
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE})
    workspace.write('docs/private/new.md', _NOTE + b'new')
    assert workspace.sweep(_T0).due == {'docs/private/new.md': 'new'}
    with workspace.connect() as conn:
        sweep.owe_sweep(conn, 'ws-a', file_ledger.INITIAL_INDEXING, _T0)
    with _unlistable_in(workspace, folder):
        workspace.sweep(_T0 + timedelta(minutes=1))
        with workspace.connect() as conn:
            assert file_ledger.initial_indexing(conn, ('ws-a',)) == still_open
    # Once it can be listed, the file arrives as ordinary work. It does not reopen the add.
    workspace.sweep(_T0 + timedelta(minutes=2))
    with workspace.connect() as conn:
        assert file_ledger.initial_indexing(conn, ('ws-a',)) == still_open
    assert workspace.drain(_T0 + timedelta(minutes=2)) == {'docs/private/new.md': 'indexed'}


@pytest.mark.parametrize('cold', [False, True])
def test_an_approved_build_never_drops_what_a_locked_folder_holds(tmp_path, cold):
    """A copy keeps it as the index had it. A build from the files alone would lose it unseen, so it refuses."""
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md'), 'b.md': _note('b.md'), 'private/c.md': _note('c.md')}})
    docs = workspaces.roots['ws-a'] / 'docs'
    kept = _passage_ids(workspaces.served_path(), 'ws-a', 'docs/private/c.md')
    workspaces.write('ws-a', 'a.md', _note('a.md') + b'edited')
    (docs / 'b.md').unlink()
    with _unlistable(docs / 'private'):
        approval = _approve(workspaces)
        assert set(approval.files) == {'docs/a.md'}
        if cold:
            with pytest.raises(LossNotProven, match=r'docs/private/c\.md'):
                workspaces.candidate('ws-a', approvals={'ws-a': approval}, cold=True)
            return
        candidate, result = workspaces.candidate('ws-a', approvals={'ws-a': approval})
    assert kept and result['outcomes'] == {'ws-a': 'approved'}
    assert _passage_ids(candidate, 'ws-a', 'docs/private/c.md') == kept
    assert set(_rows(candidate, 'ws-a')['ledger']) == {'docs/a.md', 'docs/private/c.md'}
    assert any('edited' in text for text in _texts(candidate, 'docs/a.md'))


def _approve(workspaces: _Workspaces) -> Approval:
    """What setup or ``add`` approves for ws-a now: the files a look under its current rules lists."""
    workspace = workspaces.workspace('ws-a')
    return Approval.listed(workspace.policy, workspace.survey())


def test_rechecking_an_approval_cannot_call_a_declaration_empty_while_its_only_child_is_unlisted(tmp_path):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'private/only.md': _note('retained')}})
    workspace = workspaces.workspace('ws-a')
    approval = _approve(workspaces)
    assert set(approval.files) == {'docs/private/only.md'}
    with _unlistable(workspace.root / 'docs/private'):
        survey = check_approval(workspace, approval)
    assert not survey.complete and not survey.files and set(survey.unlisted) == {'docs/private'}


def _listed_without(workspaces: _Workspaces, name: str) -> Approval:
    """An approval made while ``name`` was away; it is back by the time the build runs."""
    path = workspaces.roots['ws-a'] / 'docs' / name
    data = path.read_bytes()
    path.unlink()
    approval = _approve(workspaces)
    path.write_bytes(data)
    return approval


def _narrowed_rules() -> None:
    sync_authority_with_registry({'ws-a': _DOCS.format(id='ws-a').replace('files = ["*"]', 'files = ["*.md"]')})


def test_an_approved_workspace_holds_exactly_the_files_its_approval_listed(tmp_path):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md'), 'b.md': _note('b.md')}})
    docs = workspaces.roots['ws-a'] / 'docs'
    # Written well before the served build read it, so no recheck mark makes a sweep look at its content.
    hour_ago = os.stat(docs / 'a.md').st_mtime_ns - 3_600_000_000_000
    os.utime(docs / 'a.md', ns=(hour_ago, hour_ago))
    workspaces.full_build()
    _settle_served(workspaces)
    approval = _approve(workspaces)
    (docs / 'b.md').unlink()
    workspaces.write('ws-a', 'later.md', _note('later.md'))
    # Edited after the approval with its size and modified time kept: only its content tells.
    stamp = os.stat(docs / 'a.md')
    (docs / 'a.md').write_bytes(_note('a.md').replace(b'decision', b'DECISION'))
    os.utime(docs / 'a.md', ns=(stamp.st_atime_ns, stamp.st_mtime_ns))

    candidate, result = workspaces.candidate('ws-a', approvals={'ws-a': approval})

    assert result['outcomes'] == {'ws-a': 'approved'}
    rows = _rows(candidate, 'ws-a')
    # The approved file that has gone is withdrawn; the file added after the approval waits for the owed sweep.
    assert set(rows['ledger']) == {'docs/a.md'}
    assert any('DECISION' in text for text in _texts(candidate, 'docs/a.md'))
    assert (rows['record'].policy_owed, rows['record'].sweep_owed_reason) == (None, 'files the approval did not list')


def test_an_approved_workspace_leaves_out_a_file_the_copy_held_that_its_approval_did_not_list(tmp_path):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md'), 'extra.md': _note('extra.md')}})
    approval = _listed_without(workspaces, 'extra.md')
    assert _passage_ids(workspaces.served_path(), 'ws-a', 'docs/extra.md')

    candidate, result = workspaces.candidate('ws-a', approvals={'ws-a': approval})

    assert result['start'] == 'copy'
    assert not _passage_ids(candidate, 'ws-a', 'docs/extra.md')
    assert set(_rows(candidate, 'ws-a')['ledger']) == {'docs/a.md'}


@pytest.mark.parametrize('change', ['its rules', 'an ignore file it did not have', 'its declared folder'])
def test_an_approval_that_no_longer_describes_its_workspace_is_refused_before_anything_is_read(
        tmp_path, monkeypatch, change):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    root = workspaces.roots['ws-a']
    if change == 'an ignore file it did not have':
        run_git(root, 'init', '-q')
    approval = _approve(workspaces)
    if change == 'its rules':
        _narrowed_rules()
    elif change == 'an ignore file it did not have':
        (root / 'docs' / '.gitignore').write_bytes(b'a.md\n')
    else:
        (root / 'docs').rename(root / 'moved')
    read = _reads(monkeypatch)

    with pytest.raises(ApprovalStale, match='no longer describes it'):
        workspaces.candidate('ws-a', approvals={'ws-a': approval})

    assert read == [] and not workspaces.target.exists()


def test_an_empty_start_drops_what_an_approval_did_not_list_but_still_guards_an_approved_file(tmp_path):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md'), 'b.md': _note('b.md'),
                                                 'extra.md': _note('extra.md')}})
    approval = _listed_without(workspaces, 'extra.md')
    _forced_fresh(workspaces)
    workspaces.write('ws-a', 'b.md', _note('b.md') + b'edited')

    # An approved file the served index holds, which this build cannot read.
    with held_open(workspaces.roots['ws-a'] / 'docs' / 'b.md'), pytest.raises(LossNotProven) as refused:
        workspaces.candidate('ws-a', approvals={'ws-a': approval})

    assert 'docs/b.md' in str(refused.value) and 'docs/extra.md' not in str(refused.value)


@pytest.mark.parametrize('how', ['with its approval', 'without its approval', 'after its rules changed'])
def test_publishing_an_approved_candidate_checks_its_approval_again(tmp_path, how):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    approval = _approve(workspaces)
    _candidate, result = workspaces.candidate('ws-a', approvals={'ws-a': approval})
    predecessor = _served(workspaces)
    if how == 'after its rules changed':
        _narrowed_rules()
    approved = () if how == 'without its approval' else ((workspaces.workspace('ws-a'), approval),)

    def publish():
        return publish_ledger_candidate(workspaces.config, candidate_path=workspaces.target,
                                        target_encryption_key=None, now=_NOW, built=result['build_id'],
                                        watched_quiet={'ws-a'}, approved=approved)

    if how != 'with its approval':
        with pytest.raises(CannotPublish if how == 'without its approval' else ApprovalStale):
            publish()
        assert _served(workspaces) == predecessor
        return
    publish()
    # Watched quiet or not, the files the approval did not list are owed a sweep.
    requested, covered, reason = _owes(_served(workspaces), 'ws-a')
    assert requested > covered and reason == 'files the approval did not list'


@pytest.mark.parametrize('payload', [{}, {'files': []}, {'policy_sha256': 'x' * 64}])
def test_a_malformed_export_is_refused_as_an_invalid_approval(payload):
    from daecore.retrieval.build.workspaces import Approval

    with pytest.raises(ValueError, match='invalid workspace approval'):
        Approval.from_export(payload)
