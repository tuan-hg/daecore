"""The sweep: what it marks due from metadata alone, what it holds back, and what it never opens."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from contextlib import closing, contextmanager, nullcontext
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest import mock
from weakref import WeakValueDictionary

import numpy as np
import pytest

from daecore import source_capture
from daecore.config import (
    SourceConfig,
    load_authority_document,
    load_config,
    resolve_workspace_policy,
)
from daecore.eligibility import survey_workspace
from daecore.ignore_policy import WorkspaceIgnore
from daecore.retrieval import (
    applied_rules,
    due_files,
    embedders,
    file_ingest,
    observed_edits,
    rebuild,
    sweep,
)
from daecore.retrieval.build import settling
from daecore.retrieval.due_files import Reading
from daecore.retrieval.ledger_comparison import SweepResult
from daecore.retrieval.workspace_rules import WorkspaceRules
from daecore.storage.index import chunk_projection, connections, file_ledger, vector_encoding
from daecore.workspace.registry import WorkspaceEntry, load_registry
from tests._helpers.workspace_registry import register_workspace

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')

_NOTE = b'# Note\n\nA decision and the reason for it, written for a person to read.\n'
_BLANK = b'   \n\n   \n'
# Content a cloud provider keeps elsewhere, told apart by its size alone.
_CLOUD = _NOTE + b'kept in the cloud until it is opened'
_T0 = datetime(2026, 11, 24, 12, 0, tzinfo=UTC)
_VECTOR = np.ones(768, dtype=np.float32)
_DECLARED = '[[workspace."ws-a".sources]]\nname = "{name}"\npath = "{name}"\nfiles = ["*"]\n'
_DISCOVERY = '[workspace."ws-a".discovery]\nenabled = true\n'
_IGNORE_SUB = '[workspace."ws-a".ignore]\npatterns = ["notes/sub/"]\n'
# What reads a discovered file in these tests.
_DISCOVERED = SourceConfig('discovered', '.', origin='discovered', origin_subtype='convention')


class _Embedder:
    def embed(self, texts, batch_size=None, parallel=None):
        return [_VECTOR for _ in texts]

    def close(self):
        """No native model allocation to release."""


def _embed(chunks: list[dict]) -> dict[str, bytes]:
    return {chunk_projection.resolve_chunk_id(chunk, workspace_id='ws-a'): vector_encoding.pack_embedding(_VECTOR)
            for chunk in chunks}


class _Workspace:
    """One workspace, built once and then brought onto the ledger by the ingestion step.

    Unless a stanza is given, each top folder is a declaration taking every file in it.
    """

    def __init__(self, tmp_path: Path, files: dict[str, bytes], *, stanza: str | None = None, git: bool = False):
        self.root = tmp_path / 'ws-a'
        # Written well before any read, so no read lands close enough to a file's time to need a recheck.
        old = time.time_ns() - 3_600_000_000_000
        for key, data in files.items():
            self.write(key, data, mtime_ns=old)
        if git:
            from tests._helpers.git import run_git

            run_git(self.root, 'init', '-q')
        folders = sorted({key.split('/')[0] for key in files})
        register_workspace(WorkspaceEntry('ws-a', 'ws-a', str(self.root), added_at='2026-11-24T00:00:00Z'))
        self.declare(stanza if stanza is not None else ''.join(_DECLARED.format(name=name) for name in folders))
        with mock.patch.object(embedders, 'make_embedder', return_value=_Embedder()):
            rebuild.build_global_index(load_config(repo_root=self.root), load_registry())
        # The configuration the index was published under; a later policy edit changes only the sources.
        self.config = self._served()
        self.settle(_T0)

    def declare(self, stanza: str) -> None:
        from tests._authority_fixtures import sync_authority_with_registry

        sync_authority_with_registry({'ws-a': stanza})

    def policy(self):
        return resolve_workspace_policy(load_authority_document(), 'ws-a')

    def sources(self) -> dict:
        return {**{source.name: source for source in self.policy().sources}, None: _DISCOVERED}

    def rules(self) -> WorkspaceRules:
        return WorkspaceRules('ws-a', self.root, self.policy().policy_hash, self.sources())

    def write(self, key: str, data: bytes, *, mtime_ns: int | None = None) -> Path:
        path = self.root / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        if mtime_ns is not None:
            os.utime(path, ns=(mtime_ns, mtime_ns))
        return path

    def _served(self):
        config = load_config(repo_root=self.root)
        from daecore.retrieval.build.workspaces import CandidateWorkspace

        return CandidateWorkspace.from_policy(config, load_registry().get('ws-a'), self.policy()).config

    def survey(self):
        policy = self.policy()
        return survey_workspace(self.root, declarations=policy.sources, discovers=policy.discovery.enabled,
                                ignore_rules=WorkspaceIgnore(self.root, policy.ignore_patterns))

    def connect(self):
        return closing(connections.open_db(load_config(repo_root=self.root).index_path))

    def sweep(self, now: datetime, **kwargs) -> SweepResult:
        with self.connect() as conn:
            return sweep.sweep_workspace(conn, self.rules(), self.survey, now=now, **kwargs)

    def apply_policy(self, now: datetime) -> sweep.PolicyResult:
        with self.connect() as conn:
            return sweep.apply_policy(conn, self.rules(), self.survey, now=now)

    def drain(self, now: datetime) -> dict[str, str]:
        policy = self.policy()
        actions = {}
        with self.connect() as conn:
            due_files.drain(conn, self.rules(), WorkspaceIgnore(self.root, policy.ignore_patterns),
                            Reading(self.config, _embed, now), on_turn=actions.__setitem__)
        return actions

    def settle(self, now: datetime, **kwargs) -> dict[str, str]:
        self.sweep(now, **kwargs)
        return self.drain(now)

    def row(self, key: str):
        with self.connect() as conn:
            return file_ledger.read_file(conn, 'ws-a', key)

    def workspace(self):
        with self.connect() as conn:
            return file_ledger.read_workspace(conn, 'ws-a')


@contextmanager
def _opens():
    """Count every checked open of a source file."""
    real, opened = source_capture.open_checked_regular, []

    def counted(path, *args, **kwargs):
        opened.append(Path(path).name)
        return real(path, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(source_capture, 'open_checked_regular', counted)
        yield opened


@contextmanager
def _locked(name: str):
    """Every open of the named file fails as a file another program holds does."""
    real = source_capture.open_checked_regular

    def refuse(path, *args, **kwargs):
        if Path(path).name == name:
            raise PermissionError(13, 'The process cannot access the file', str(path))
        return real(path, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(source_capture, 'open_checked_regular', refuse)
        yield


def test_an_unchanged_workspace_is_swept_without_opening_a_document(tmp_path):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE, 'docs/b.md': _NOTE + b'b', 'docs/blank.md': _BLANK})
    assert {key: workspace.row(key).verdict for key in ('docs/a.md', 'docs/blank.md')} == {
        'docs/a.md': 'indexed', 'docs/blank.md': 'left_out'}

    with _opens() as opened:
        result = workspace.sweep(_T0 + timedelta(hours=1))

    assert (result.due, result.held, opened, result.complete) == ({}, {}, [], True)
    assert workspace.workspace().last_sweep_at is not None


def test_an_unchanged_sweep_pairs_files_whose_folder_order_differs_from_path_order(tmp_path):
    """A folder walk lists docs/a/ before docs/a-c.md, but in full paths docs/a-c.md comes first ('-' sorts before
    '/'). A comparison that paired the two orders would find docs/a-c.md both gone and new."""
    workspace = _Workspace(tmp_path, {'docs/a/b.md': _NOTE, 'docs/a-c.md': _NOTE + b'c', 'docs/a.md': _NOTE + b'a'})

    result = workspace.sweep(_T0 + timedelta(hours=1))

    assert (result.due, result.held, result.complete) == ({}, {}, True)


def test_ordinary_changes_are_marked_due_and_settle(tmp_path):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE, 'docs/b.md': _NOTE + b'b'})
    workspace.write('docs/a.md', _NOTE + b'\n## Later\n\nAn added section.\n')
    workspace.write('docs/new.md', _NOTE + b'new')
    (workspace.root / 'docs' / 'b.md').unlink()

    result = workspace.sweep(_T0)

    assert result.due == {'docs/a.md': 'changed', 'docs/new.md': 'new', 'docs/b.md': 'gone'}
    assert workspace.drain(_T0) == {'docs/a.md': 'indexed', 'docs/new.md': 'indexed',
                                            'docs/b.md': 'withdrawn'}
    assert workspace.sweep(_T0).due == {}


def test_unchanged_ledger_rows_are_released_during_the_comparison(tmp_path):
    workspace = _Workspace(tmp_path, {f'docs/{n:02}.md': _NOTE for n in range(32)})
    live = WeakValueDictionary()
    peak = count = 0

    class TracedRow(list):
        pass

    with workspace.connect() as conn:
        factory = conn.row_factory

        def observed(cursor, raw):
            nonlocal peak, count
            if cursor.description[0][0] == 'workspace_id' and cursor.description[1][0] == 'source_path':
                row = TracedRow(raw)
                live[id(row)] = row
                count += 1
                peak = max(peak, len(live))
                return row
            return factory(cursor, raw)

        conn.row_factory = observed
        result = sweep.sweep_workspace(conn, workspace.rules(), workspace.survey, now=_T0)
    assert result.complete and result.due == {}
    assert count == 32 and peak <= 2


def test_an_edit_that_keeps_size_and_time_is_found_only_by_sync(tmp_path):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE})
    path = workspace.root / 'docs' / 'a.md'
    info = path.stat()
    workspace.write('docs/a.md', _NOTE.replace(b'decision', b'DECISION'), mtime_ns=info.st_mtime_ns)

    assert workspace.sweep(_T0).due == {}
    result = workspace.sweep(_T0, fingerprint_all=True)

    assert result.due == {'docs/a.md': 'changed'}
    assert workspace.workspace().last_full_check_at is not None


def test_a_recheck_mark_is_fingerprinted_once_and_cleared(tmp_path):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE})
    # Written now and read at once: the read is too close to the file's own time to trust its stamp.
    workspace.write('docs/a.md', _NOTE + b'again')
    workspace.settle(_T0)
    assert workspace.row('docs/a.md').recheck is True

    with _opens() as opened:
        first = workspace.sweep(_T0)
    with _opens() as reopened:
        second = workspace.sweep(_T0)

    assert (first.due, opened, workspace.row('docs/a.md').recheck) == ({}, ['a.md'], False)
    assert (second.due, reopened) == ({}, [])


def test_a_failed_read_waits_for_its_retry_unless_the_file_changes(tmp_path):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE})
    workspace.write('docs/a.md', _NOTE + b'edited')
    with _locked('a.md'):
        assert workspace.settle(_T0) == {'docs/a.md': 'attempt'}
    # Still waiting for its turn, which comes when the retry is due.
    row = workspace.row('docs/a.md')
    assert (row.pending, datetime.fromisoformat(row.next_attempt_at)) == ('read', _T0 + timedelta(minutes=15))

    assert workspace.sweep(_T0 + timedelta(minutes=10)).due == {}
    assert workspace.sweep(_T0 + timedelta(minutes=16)).due == {'docs/a.md': 'retry'}
    workspace.write('docs/a.md', _NOTE + b'edited again')
    assert workspace.sweep(_T0 + timedelta(minutes=10)).due == {'docs/a.md': 'changed'}
    # Changed since that read, it waits no longer.
    assert datetime.fromisoformat(workspace.row('docs/a.md').next_attempt_at) == _T0 + timedelta(minutes=10)


def test_a_reported_edit_wakes_a_failed_read_only_if_the_file_changed(tmp_path):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE})
    workspace.write('docs/a.md', _NOTE + b'edited')
    with _locked('a.md'):
        assert workspace.settle(_T0) == {'docs/a.md': 'attempt'}

    def report(now):
        with workspace.connect() as conn:
            assert observed_edits.mark_observed(conn, workspace.config, 'docs/a.md', workspace.policy(), now) is None
        return datetime.fromisoformat(workspace.row('docs/a.md').next_attempt_at)

    later = _T0 + timedelta(minutes=5)
    assert report(later) == _T0 + timedelta(minutes=15)
    workspace.write('docs/a.md', _NOTE + b'edited again')
    assert report(later) == later
    assert workspace.drain(later) == {'docs/a.md': 'indexed'}


def test_a_failed_read_waits_for_its_retry_unless_its_reader_changes(tmp_path):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE})
    assert workspace.apply_policy(_T0).applied
    workspace.write('docs/a.md', _NOTE + b'edited')
    with _locked('a.md'):
        assert workspace.settle(_T0) == {'docs/a.md': 'attempt'}
    workspace.declare(_DECLARED.format(name='docs') + '[workspace."ws-a".sources.parser_options]\n'
                      'csv_rows_per_chunk = 2\n')
    later = _T0 + timedelta(minutes=5)

    # The file is unchanged since the attempt, but the reader it failed under is gone: a new reader reads it now.
    assert workspace.apply_policy(later).sweep.due == {'docs/a.md': 'reader'}
    assert datetime.fromisoformat(workspace.row('docs/a.md').next_attempt_at) == later
    assert workspace.drain(later) == {'docs/a.md': 'indexed'}


def test_a_new_file_stays_due_until_it_is_read_even_across_a_restart(tmp_path):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE})
    workspace.write('docs/new.md', _NOTE + b'new')
    assert workspace.sweep(_T0).due == {'docs/new.md': 'new'}
    assert workspace.row('docs/new.md').selected_as == 'new.md'

    # The process stops before the file is read; the next sweep, as after a restart, finds it due again.
    later = workspace.sweep(_T0 + timedelta(minutes=1))
    assert later.due == {'docs/new.md': 'new'}
    assert workspace.drain(_T0) == {'docs/new.md': 'indexed'}
    # The read keeps the path its owner's walk reached the file by, and the file is owed nothing more.
    assert (workspace.row('docs/new.md').selected_as, workspace.row('docs/new.md').pending) == ('new.md', None)
    assert workspace.sweep(_T0 + timedelta(minutes=2)).due == {}


def test_a_file_marked_again_while_it_is_read_still_waits_afterwards(tmp_path, monkeypatch):
    from daecore.retrieval import file_ingest

    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE})
    workspace.write('docs/a.md', _NOTE + b'edited')
    workspace.sweep(_T0)
    read = file_ingest.packed_files.read_file

    def edited_while_read(*args, **kwargs):
        workspace.write('docs/a.md', _NOTE + b'edited again')
        workspace.sweep(_T0 + timedelta(minutes=1))
        return read(*args, **kwargs)

    monkeypatch.setattr(file_ingest.packed_files, 'read_file', edited_while_read)
    assert workspace.drain(_T0 + timedelta(minutes=1)) == {'docs/a.md': 'indexed'}

    # What it read is stored, and the later mark stands: the step answered only the one it took.
    row = workspace.row('docs/a.md')
    assert (row.verdict_fingerprint, row.pending) == (hashlib.sha256(_NOTE + b'edited').hexdigest(), 'read')


def test_a_file_recreated_after_a_sweep_found_it_gone_is_read_on_its_turn_not_withdrawn(tmp_path):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE, 'docs/b.md': _NOTE + b'b'})
    (workspace.root / 'docs' / 'b.md').unlink()
    result = workspace.sweep(_T0)
    assert result.due == {'docs/b.md': 'gone'}
    workspace.write('docs/b.md', _NOTE + b'b written again')

    # Its turn reads the file as it is now, not the mark that queued it.
    assert workspace.drain(_T0) == {'docs/b.md': 'indexed'}
    row = workspace.row('docs/b.md')
    assert (row.verdict_fingerprint, row.pending) == (hashlib.sha256(_NOTE + b'b written again').hexdigest(), None)
    assert workspace.sweep(_T0 + timedelta(minutes=1)).due == {}


def test_a_full_check_that_could_not_fingerprint_every_file_is_not_recorded_as_done(tmp_path):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE, 'docs/b.md': _NOTE + b'b'})
    with _locked('b.md'):
        result = workspace.sweep(_T0, fingerprint_all=True)

    assert (result.complete, result.unexamined) == (False, {'docs/b.md': 'could not be fingerprinted'})
    assert workspace.workspace().last_full_check_at is None
    workspace.sweep(_T0, fingerprint_all=True)
    assert workspace.workspace().last_full_check_at is not None


def test_a_loss_resting_on_a_declaration_that_cannot_be_listed_is_held_even_by_sync(tmp_path, monkeypatch):
    from daecore import filesystem_walk

    files = {f'records/r{number:02}.md': _NOTE + f'record {number}'.encode() for number in range(11)}
    workspace = _Workspace(tmp_path, files)
    for key in files:
        (workspace.root / key).unlink()
    real = filesystem_walk.os.scandir

    def scandir(path):
        # The patch reaches every caller of `os.scandir`. Removing the test's folders scans by
        # descriptor on POSIX, and only the walk, which passes a path, is refused.
        if not isinstance(path, int) and os.fspath(path).rstrip('\\/').endswith('records'):
            raise PermissionError(13, 'denied', os.fspath(path))
        return real(path)

    monkeypatch.setattr(filesystem_walk.os, 'scandir', scandir)
    # Every file the workspace held is gone, and the folder that held them cannot be listed: that proves nothing,
    # however many files it was.
    result = workspace.sweep(_T0, release_held=True)

    assert (set(result.unexamined), result.due, result.held) == (set(files), {}, {})
    assert all(workspace.row(key).pending is None for key in files)


def _link(path: Path, target: Path) -> None:
    if os.name == 'nt':
        import _winapi

        _winapi.CreateJunction(str(target), str(path))
    else:
        path.symlink_to(target, target_is_directory=True)


def _unlink(path: Path) -> None:
    (os.rmdir if os.name == 'nt' else os.unlink)(path)


@pytest.mark.parametrize('route', ['sweep', 'turn', 'build'])
def test_a_folder_link_outside_the_workspace_is_never_read_or_enrolled(tmp_path, route):
    from daecore.server.lifecycle import ServingContext

    key = 'notes/guide.md'
    files = {'keep.md': _NOTE + b'stable'}
    if route == 'turn':
        files[key] = _NOTE
    workspace = _Workspace(tmp_path, files, stanza='')
    folder = workspace.root / 'notes'
    outside = tmp_path / 'outside'
    if route == 'turn':
        assert workspace.row(key).verdict == 'indexed'
        workspace.write(key, _NOTE + b'changed before the turn')
        assert key in workspace.sweep(_T0).due
        folder.rename(outside)
    else:
        outside.mkdir()
        (outside / 'guide.md').write_bytes(_NOTE)
    (outside / 'new.md').write_bytes(_NOTE + b'never indexed')
    _link(folder, outside)
    try:
        with _opens() as opened:
            if route == 'turn':
                with ServingContext(workspace.config) as serving:
                    serving.file_turns.foreground(workspace.config, key, embed=_embed, now=_T0)
            elif route == 'sweep':
                workspace.write('keep.md', _NOTE + b'changed inside the workspace')
                assert set(workspace.sweep(_T0).due) == {'keep.md'}
            else:
                config = load_config(repo_root=workspace.root)
                result = rebuild.rebuild_index(config, load_registry(), cold=True)
                assert not result.get('publication_incomplete')
                assert 'keep.md' in opened
        assert set(opened).isdisjoint({'guide.md', 'new.md'})
        with workspace.connect() as conn:
            assert set(file_ledger.read_files(conn, 'ws-a')) == {'keep.md'}
            paths = {row[0] for row in conn.execute('SELECT source_path FROM chunks WHERE memory_id IS NULL')}
            assert paths == {'keep.md'}
    finally:
        _unlink(folder)


def _written_before(root: Path, files: dict[str, bytes]) -> None:
    """Write files well before any read, as `_Workspace` does, for a workspace that needs links before its build."""
    old = time.time_ns() - 3_600_000_000_000
    for key, data in files.items():
        path = root / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        os.utime(path, ns=(old, old))


def test_a_loss_under_a_declared_link_that_leads_nowhere_is_held_even_by_sync(tmp_path):
    root = tmp_path / 'ws-a'
    _written_before(root, {f'real/r{number}.md': _NOTE + f'record {number}'.encode() for number in range(2)})
    _link(root / 'linked', root / 'real')
    workspace = _Workspace(tmp_path, {}, stanza=_DECLARED.format(name='linked'))
    shutil.rmtree(root / 'real')

    # The declared link is still there but its folder is not, as when the drive it leads to is unavailable.
    result = workspace.sweep(_T0, release_held=True)

    assert (set(result.unexamined), result.due, result.held) == ({'real/r0.md', 'real/r1.md'}, {}, {})


_THROUGH_LINK = '[[workspace."ws-a".sources]]\nname = "first"\npath = "docs"\nfiles = ["linked/x.md"]\n'
_BY_NAME = '[[workspace."ws-a".sources]]\nname = "second"\npath = "real/x.md"\n'


def _linked_workspace(tmp_path, stanza: str) -> _Workspace:
    """One file in real/, which docs/linked leads to, under the given declarations."""
    root = tmp_path / 'ws-a'
    _written_before(root, {'real/x.md': _NOTE + b'linked'})
    (root / 'docs').mkdir()
    _link(root / 'docs' / 'linked', root / 'real')
    return _Workspace(tmp_path, {}, stanza=stanza)


def _passage_owners(workspace: _Workspace, key: str) -> set[str]:
    with workspace.connect() as conn:
        return {name for (name,) in conn.execute(
            'SELECT DISTINCT source FROM chunks WHERE workspace_id = ? AND source_path = ?', ('ws-a', key))}


def test_removing_the_first_owners_link_moves_the_file_to_the_next_declaration(tmp_path):
    workspace = _linked_workspace(tmp_path, _THROUGH_LINK + _BY_NAME)
    row = workspace.row('real/x.md')
    assert (row.source_name, row.selected_as, row.stored_source_name) == ('first', 'linked/x.md', 'first')
    _unlink(workspace.root / 'docs' / 'linked')

    result = workspace.sweep(_T0 + timedelta(minutes=1))

    # The later declaration names the file itself; its passages stay those the first built until it is read again.
    row = workspace.row('real/x.md')
    assert result.due == {'real/x.md': 'owner'}
    assert (row.source_name, row.selected_as, row.stored_source_name, row.queued_at is not None) == (
        'second', '', 'first', True)
    workspace.drain(_T0 + timedelta(minutes=1))
    assert (workspace.row('real/x.md').stored_source_name, _passage_owners(workspace, 'real/x.md')) == (
        'second', {'second'})


def test_a_new_path_to_the_same_file_is_recorded_without_reading_it(tmp_path):
    workspace = _linked_workspace(tmp_path, _THROUGH_LINK.replace('linked/x.md', '*/x.md'))
    _link(workspace.root / 'docs' / 'moved', workspace.root / 'real')
    _unlink(workspace.root / 'docs' / 'linked')

    result = workspace.sweep(_T0 + timedelta(minutes=1))

    assert (result.due, workspace.row('real/x.md').selected_as) == ({}, 'moved/x.md')


def test_an_owner_seen_while_an_earlier_declaration_cannot_be_listed_is_not_taken(tmp_path, monkeypatch):
    from daecore import filesystem_walk
    from daecore.status.sources import build_sources_snapshot

    workspace = _linked_workspace(tmp_path, _THROUGH_LINK + _BY_NAME)
    real = filesystem_walk.os.scandir

    def scandir(path):
        # The patch reaches every caller of `os.scandir`. Removing the test's folders scans by
        # descriptor on POSIX, and only the walk, which passes a path, is refused.
        if not isinstance(path, int) and os.path.basename(os.fspath(path).rstrip('\\/')) == 'docs':
            raise PermissionError(13, 'denied', os.fspath(path))
        return real(path)

    monkeypatch.setattr(filesystem_walk.os, 'scandir', scandir)
    # The first declaration may still select the file; only the second was seen to.
    result = workspace.sweep(_T0 + timedelta(minutes=1))

    row = workspace.row('real/x.md')
    assert (result.due, row.source_name, row.selected_as) == ({}, 'first', 'linked/x.md')
    report = build_sources_snapshot(workspace='ws-a', source_path='real/x.md')
    eligibility = report['sources'][0]['eligibility']
    assert report['complete'] and eligibility['declared_by'] is None and eligibility['reason']


def test_a_wholly_unlistable_declaration_keeps_a_visible_later_claim_provisional(tmp_path):
    key = 'docs/guide.md'
    later = '[[workspace."ws-a".sources]]\nname = "guide"\npath = "docs/guide.md"\n'
    workspace = _Workspace(tmp_path, {key: _NOTE}, stanza=_DECLARED.format(name='docs') + later + _DISCOVERY)
    # The ledger can already serve this file under discovery from an earlier incomplete look.
    with workspace.connect() as conn:
        old = file_ingest.ingest_file(workspace.config, workspace.sources()[None], workspace.root / key,
                                      conn=conn, embed=_embed, now=_T0)
        assert old.row.lane == 'discovered'

    with _unlistable(workspace, 'docs'):
        seen = workspace.survey()
        assert set(seen.unlisted) == {'docs'} and seen.observations[key][0].source_name == 'guide'
        assert seen.ownership(key).undecided and key not in seen.files
        assert workspace.sweep(_T0).due == {}
        assert workspace.row(key).lane == 'discovered'

    assert workspace.settle(_T0) == {key: 'indexed'}
    assert workspace.row(key).source_name == 'docs'


def test_a_proven_loss_is_held_when_a_later_sweep_holds_it(tmp_path):
    # Files that parse to nothing store no passages, so only the count decides.
    files = {f'records/r{number:02}.md': _BLANK + b' ' * number for number in range(11)}
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE, **files})
    (workspace.root / 'records' / 'r00.md').unlink()
    workspace.sweep(_T0)
    assert workspace.row('records/r00.md').pending == 'withdraw'

    for key in files:
        (workspace.root / key).unlink(missing_ok=True)
    workspace.sweep(_T0 + timedelta(minutes=1))

    # Every file of the declaration went at once now, so none of the losses stands alone any more.
    assert {workspace.row(key).pending for key in files} == {'held'}


def test_a_loss_a_later_look_cannot_prove_again_waits_for_one_that_can(tmp_path, monkeypatch):
    from daecore import filesystem_walk

    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE, 'notes/b.md': _NOTE + b'b', 'notes/c.md': _NOTE + b'c'})
    (workspace.root / 'notes' / 'b.md').unlink()
    workspace.sweep(_T0)
    assert workspace.row('notes/b.md').pending == 'withdraw'
    workspace.write('notes/b.md', _NOTE + b'b again')
    real = filesystem_walk.os.scandir

    def scandir(path):
        # The patch reaches every caller of `os.scandir`. Removing the test's folders scans by
        # descriptor on POSIX, and only the walk, which passes a path, is refused.
        if not isinstance(path, int) and os.path.basename(os.fspath(path).rstrip('\\/')) == 'notes':
            raise PermissionError(13, 'denied', os.fspath(path))
        return real(path)

    monkeypatch.setattr(filesystem_walk.os, 'scandir', scandir)
    workspace.sweep(_T0 + timedelta(minutes=1))

    assert workspace.row('notes/b.md').pending == 'withdraw'
    assert workspace.drain(_T0) == {'notes/b.md': 'unexamined'}
    assert workspace.row('notes/b.md').verdict == 'indexed'


def test_a_loss_is_dropped_when_the_file_is_seen_eligible_and_unchanged(tmp_path):
    workspace = _policy_workspace(tmp_path)
    before = (workspace.root / 'notes' / 'a.md').stat()
    workspace.write('notes/a.md', b'')
    workspace.sweep(_T0)
    assert workspace.row('notes/a.md').pending == 'withdraw'

    # Emptied, then put back as it was before anything read it.
    workspace.write('notes/a.md', _NOTE + b'a', mtime_ns=before.st_mtime_ns)
    assert workspace.sweep(_T0 + timedelta(minutes=1)).due == {}
    assert (workspace.row('notes/a.md').pending, workspace.row('notes/a.md').queued_at) == (None, None)


@pytest.mark.parametrize('held_policy', [False, True], ids=['sweep', 'held-policy'])
def test_a_folder_keeps_its_first_failure_while_its_parent_hides_it(tmp_path, held_policy):
    key = 'data/private/a.md'
    workspace = _Workspace(tmp_path, {key: _NOTE, 'elsewhere/b.md': _NOTE}, stanza=_DISCOVERY)
    if held_policy:
        workspace.declare(_DISCOVERY + _DECLARED.format(name='elsewhere'))

    def look(hours, blocked=None):
        at = _T0 + timedelta(hours=hours)
        with _unlistable(workspace, blocked) if blocked else nullcontext():
            if held_policy:
                assert workspace.apply_policy(at).applied
            else:
                assert workspace.sweep(at).complete is (blocked is None)
        # The next look opens a fresh connection. Its only record of earlier failures is the served database.
        record = workspace.workspace()
        if blocked and held_policy:
            assert (record.policy_sha256, record.policy_owed) == (workspace.policy().policy_hash, None)
        assert workspace.row(key).verdict == 'indexed'
        return {path: datetime.fromisoformat(since) for path, since in record.listing.since.items()}

    assert look(0, 'data/private') == {'data/private': _T0}
    assert look(23, 'data') == {'data/private': _T0, 'data': _T0 + timedelta(hours=23)}
    assert look(25, 'data/private') == {'data/private': _T0}
    assert look(26) == {}
    assert look(27, 'data/private') == {'data/private': _T0 + timedelta(hours=27)}


def test_a_failed_read_seen_again_unchanged_keeps_waiting_for_its_retry(tmp_path):
    workspace = _policy_workspace(tmp_path)
    workspace.write('notes/a.md', _NOTE + b'edited')
    with _locked('a.md'):
        assert workspace.settle(_T0) == {'notes/a.md': 'attempt'}
    edited = (workspace.root / 'notes' / 'a.md').stat()
    workspace.write('notes/a.md', b'')
    workspace.sweep(_T0 + timedelta(minutes=1))
    assert workspace.row('notes/a.md').pending == 'withdraw'

    workspace.write('notes/a.md', _NOTE + b'edited', mtime_ns=edited.st_mtime_ns)
    workspace.sweep(_T0 + timedelta(minutes=2))

    row = workspace.row('notes/a.md')
    assert (row.pending, datetime.fromisoformat(row.next_attempt_at)) == ('read', _T0 + timedelta(minutes=15))


@pytest.mark.parametrize(('count', 'held'), [(10, False), (11, True)])
def test_a_declaration_that_lost_more_than_ten_files_at_once_is_held_until_sync(tmp_path, count, held):
    # Files that parse to nothing store no passages, so only the count decides.
    files = {f'records/r{number:02}.md': _BLANK + b' ' * number for number in range(count)}
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE, **files})
    shutil.rmtree(workspace.root / 'records')
    (workspace.root / 'records').mkdir()

    result = workspace.sweep(_T0)

    assert set(result.held if held else result.due) == set(files)
    assert set(workspace.sweep(_T0, release_held=True).due) == set(files)


def test_a_declaration_that_held_passages_and_now_matches_nothing_is_held(tmp_path):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE, 'records/one.md': _NOTE + b'one'})
    (workspace.root / 'records' / 'one.md').unlink()

    result = workspace.sweep(_T0)

    assert (result.due, result.held) == (
        {}, {'records/one.md': "declaration 'records' held passages and now matches nothing"})
    assert workspace.sweep(_T0, release_held=True).due == {'records/one.md': 'gone'}


def test_nothing_is_withdrawn_when_the_workspace_root_is_missing(tmp_path):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE})
    sources = workspace.sources()
    before = workspace.row('docs/a.md')
    shutil.rmtree(workspace.root)

    with workspace.connect() as conn:
        assert observed_edits.mark_observed(conn, workspace.config, 'docs/a.md', workspace.policy(), _T0) == 'deferred'
        result = sweep.sweep_workspace(conn, replace(workspace.rules(), sources=sources), workspace.survey, now=_T0,
                                       release_held=True)

    assert (result.due, result.held, result.complete) == ({}, {}, False)
    assert set(result.unexamined) == {'docs/a.md'}
    assert not workspace.drain(_T0) and workspace.row('docs/a.md') == before
    unlisted = workspace.workspace().listing.since
    assert list(unlisted) == ['.'] and datetime.fromisoformat(unlisted['.']) == _T0


def test_a_stopped_declaration_cannot_clear_an_unreached_folders_first_failure(tmp_path, monkeypatch):
    from daecore import filesystem_walk

    key = 'docs/private/old.md'
    work = _Workspace(tmp_path, {key: _NOTE, 'docs/a.md': _NOTE, 'docs/b.md': _NOTE},
                      stanza=_DECLARED.format(name='docs') + '[workspace."ws-a".discovery]\nenabled = false\n')
    with _unlistable(work, 'docs/private'):
        assert not work.sweep(_T0).complete
    since = work.workspace().listing.since['docs/private']
    with monkeypatch.context() as limited:
        limited.setattr(filesystem_walk, 'MAX_TRAVERSAL_FILES', 1)
        assert work.apply_policy(_T0 + timedelta(hours=23)).applied
    assert work.workspace().listing.since['docs/private'] == since
    assert work.sweep(_T0 + timedelta(hours=25)).complete
    assert not work.workspace().listing.since


@pytest.mark.parametrize('folder', ['.', 'docs'], ids=['root', 'ancestor'])
def test_a_declaration_below_a_failed_listing_cannot_change_hidden_membership(tmp_path, folder):
    declaration = '[[workspace."ws-a".sources]]\nname = "docs"\npath = "docs/under"\nfiles = ["*"]\n'
    existing, new = 'docs/under/a.md', 'docs/under/b.md'
    workspace = _Workspace(tmp_path, {existing: _NOTE, 'notes/sub/ignored.md': _NOTE},
                           stanza=_DISCOVERY + declaration + _IGNORE_SUB)
    before = workspace.row(existing)
    pruned = workspace.workspace().pruned_folders
    assert 'notes/sub' in json.loads(pruned)
    workspace.write(existing, _NOTE + b'changed')
    workspace.write(new, _NOTE)
    with _unlistable(workspace, folder):
        result = workspace.sweep(_T0, fingerprint_all=True, release_held=True)
        assert not result.complete and not result.due
        assert workspace.row(existing) == before and workspace.row(new) is None
        assert folder in workspace.workspace().listing.since
        assert workspace.workspace().pruned_folders == pruned
    workspace.sweep(_T0)
    assert set(workspace.drain(_T0)) == {existing, new}


def test_a_queued_withdrawal_waits_when_the_root_disappears_during_a_drain(tmp_path):
    workspace = _policy_workspace(tmp_path)
    key = 'notes/b.md'
    (workspace.root / key).unlink()
    workspace.write('notes/a.md', _NOTE + b'changed')
    workspace.sweep(_T0)
    before = workspace.row(key)
    assert before.pending == 'withdraw'
    actions = {}

    def after_turn(path, action):
        actions[path] = action
        if path == 'notes/a.md':
            workspace.root.rename(tmp_path / 'away')

    with workspace.connect() as conn:
        due_files.drain(conn, workspace.rules(), WorkspaceIgnore(workspace.root),
                        Reading(workspace.config, _embed, _T0), on_turn=after_turn)
    assert actions == {'notes/a.md': 'indexed', key: 'unexamined'}
    assert workspace.row(key) == before


def _replace_at_next_open(path, tmp_path, monkeypatch):
    from daecore.input_budget import JSON_MAX_INPUT_BYTES

    oversized = tmp_path / 'replacement'
    with oversized.open('wb') as stream:
        stream.truncate(JSON_MAX_INPUT_BYTES + 1)
    checked_open = source_capture.open_checked_regular

    def replace_before_open(target, **kwargs):
        if target == path and oversized.exists():
            oversized.replace(path)
        return checked_open(target, **kwargs)

    monkeypatch.setattr(source_capture, 'open_checked_regular', replace_before_open)


def test_a_file_that_grows_over_its_limit_at_capture_is_left_out_until_it_shrinks(tmp_path, monkeypatch):
    from daecore.input_budget import JSON_MAX_INPUT_BYTES

    key, later = 'docs/a.json', 'docs/b.md'
    small = b'{"title":"Guide","body":"Evidence for this decision."}'
    workspace = _Workspace(tmp_path, {key: small})
    assert workspace.row(key).passage_count > 0
    path = workspace.write(key, small + b' ')
    workspace.write(later, _NOTE)
    assert set(workspace.sweep(_T0).due) == {key, later}
    _replace_at_next_open(path, tmp_path, monkeypatch)
    assert list(workspace.drain(_T0).items()) == [(key, 'left_out'), (later, 'indexed')]
    info = path.stat()
    stamp = (info.st_size, info.st_mtime_ns, source_capture.file_identity(info))
    assert info.st_size == JSON_MAX_INPUT_BYTES + 1
    row = workspace.row(key)
    assert (row.verdict, row.reason, row.detail) == ('left_out', 'file_limit', 'input byte limit exceeded (16 MiB)')
    assert (row.verdict_size, row.verdict_mtime_ns, row.verdict_identity) == stamp
    assert (row.observed_size, row.observed_mtime_ns, row.observed_identity) == stamp
    assert (row.verdict_fingerprint, row.stored_fingerprint, row.attempt_cause) == (None, None, None)
    with workspace.connect() as conn:
        assert conn.execute('SELECT count(*) FROM chunks WHERE source_path = ?', (key,)).fetchone()[0] == 0
    assert workspace.row(later).passage_count > 0
    assert not workspace.sweep(_T0, fingerprint_all=True).due

    workspace.write(key, small)
    assert set(workspace.sweep(_T0).due) == {key}
    assert workspace.drain(_T0) == {key: 'indexed'}
    assert workspace.row(key).stored_fingerprint == hashlib.sha256(small).hexdigest()


@pytest.mark.parametrize('reader', ['fingerprint', 'document'])
def test_a_file_that_grows_at_a_proof_read_has_no_current_text(tmp_path, monkeypatch, reader):
    key = 'docs/guide.json'
    workspace = _Workspace(tmp_path, {key: b'{"title":"Guide","body":"A guide to the project."}'})
    path = workspace.root / key
    before = workspace.row(key)
    _replace_at_next_open(path, tmp_path, monkeypatch)
    if reader == 'fingerprint':
        look = workspace.sweep(_T0, fingerprint_all=True)
        assert look.complete and look.due == {key: 'changed'}
    else:
        assert file_ingest.read_document(workspace.config, workspace.sources()['docs'], path, corpus=None) is None
    assert workspace.row(key).stored_fingerprint == before.stored_fingerprint


def test_exhausting_the_copy_volume_reserve_stops_the_drain(tmp_path, monkeypatch):
    from daecore import disk_capacity
    from daecore.input_budget import InputBudgetExceeded

    workspace = _Workspace(tmp_path, {'docs/seed.md': _NOTE})
    keys = ['docs/a.md', 'docs/b.md', 'docs/c.md']
    for key in keys:
        workspace.write(key, _NOTE)
    assert set(workspace.sweep(_T0).due) == set(keys)
    checked_open = source_capture.open_checked_regular

    def open_with_full_volume(target, **kwargs):
        if target == workspace.root / keys[1]:
            monkeypatch.setattr(disk_capacity, 'free_bytes', lambda directory: 0)
        return checked_open(target, **kwargs)

    monkeypatch.setattr(source_capture, 'open_checked_regular', open_with_full_volume)
    with pytest.raises(InputBudgetExceeded, match='disk'):
        workspace.drain(_T0)
    assert workspace.row(keys[0]).verdict == 'indexed'
    assert [(workspace.row(key).verdict, workspace.row(key).pending) for key in keys[1:]] == [(None, 'read')] * 2


def test_a_file_the_survey_cannot_examine_keeps_its_row(tmp_path, monkeypatch):
    from daecore import eligibility

    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE, 'docs/b.md': _NOTE + b'b'})
    before = workspace.row('docs/a.md')
    real_stat = eligibility.os.stat

    def stat(path, *args, **kwargs):
        if Path(path).name == 'a.md':
            raise PermissionError(13, 'denied', str(path))
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(eligibility.os, 'stat', stat)
    result = workspace.sweep(_T0)

    assert (result.due, set(result.unexamined), result.complete) == ({}, {'docs/a.md'}, False)
    assert workspace.row('docs/a.md') == before


def test_file_states_hold_across_restarts_and_a_day(tmp_path, monkeypatch):
    from daecore import input_budget

    workspace = _Workspace(tmp_path, {'docs/blank.md': _BLANK, 'docs/later.md': _BLANK + b' ', 'docs/a.md': _NOTE,
                                      'docs/cloud.md': _CLOUD})
    # A record file over its limit is refused before any read; a placeholder is never opened.
    monkeypatch.setattr(input_budget, 'JSON_MAX_INPUT_BYTES', 8)
    workspace.write('docs/big.json', b'{"key": "a value over the limit"}', mtime_ns=time.time_ns() - 10**12)
    monkeypatch.setattr(source_capture, 'content_locality',
                        lambda info: 'nonlocal' if info.st_size == len(_CLOUD) else 'local')
    monkeypatch.setattr(file_ingest, 'content_locality', source_capture.content_locality)
    assert workspace.settle(_T0) == {'docs/big.json': 'left_out', 'docs/cloud.md': 'left_out'}
    workspace.write('docs/later.md', _NOTE + b'later')
    with _locked('later.md'):
        assert workspace.settle(_T0) == {'docs/later.md': 'attempt'}

    def states() -> dict:
        rows = {key: workspace.row(key) for key in ('docs/blank.md', 'docs/big.json', 'docs/cloud.md',
                                                    'docs/later.md')}
        return {key: (row.verdict, row.reason, row.attempt_cause) for key, row in rows.items()}

    expected = {'docs/blank.md': ('left_out', 'empty', None), 'docs/big.json': ('left_out', 'file_limit', None),
                'docs/cloud.md': ('left_out', 'not_local', None),
                'docs/later.md': (None, None, 'input_unreadable')}
    assert states() == expected
    first_seen = workspace.row('docs/later.md').queued_at
    # An hour later and a day later, each sweep a fresh look as after a restart: the retry comes due and fails
    # again with a longer wait, the warning clock is kept, and nothing else is read.
    with _locked('later.md'):
        assert workspace.settle(_T0 + timedelta(hours=1)) == {'docs/later.md': 'attempt'}
        assert workspace.settle(_T0 + timedelta(hours=25)) == {'docs/later.md': 'attempt'}
    assert states() == expected
    later = workspace.row('docs/later.md')
    assert (later.attempt_count, later.queued_at) == (3, first_seen)

    # The placeholder's content arrives without a change of size or time: it is read, and indexed.
    monkeypatch.setattr(source_capture, 'content_locality', lambda info: 'local')
    monkeypatch.setattr(file_ingest, 'content_locality', source_capture.content_locality)
    result = workspace.sweep(_T0 + timedelta(hours=26))
    assert result.due == {'docs/cloud.md': 'local', 'docs/later.md': 'retry'}
    assert workspace.drain(_T0 + timedelta(hours=26)) == {'docs/cloud.md': 'indexed',
                                                                  'docs/later.md': 'indexed'}


def test_sweeps_run_every_fifteen_minutes_or_a_hundred_times_a_sweep():
    assert sweep.next_sweep_after(timedelta(seconds=2)) == timedelta(minutes=15)
    assert sweep.next_sweep_after(timedelta(seconds=30)) == timedelta(minutes=50)


def test_a_row_the_ingestion_step_writes_while_the_sweep_compares_keeps_what_it_wrote(tmp_path):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE, 'docs/b.md': _NOTE + b'b'})
    workspace.write('docs/a.md', _NOTE + b'edited')
    # An earlier sweep marked the edit, which the step reads while the next sweep compares.
    workspace.sweep(_T0)

    class IngestDuringComparison(dict):
        """The sources mapping, which reads docs/a.md the first time the comparison consults it."""

        fired = False

        def __getitem__(self, name):
            if not self.fired:
                self.fired = True
                assert workspace.drain(_T0) == {'docs/a.md': 'indexed'}
            return super().__getitem__(name)

    with workspace.connect() as conn:
        result = sweep.sweep_workspace(conn,
                                       replace(workspace.rules(), sources=IngestDuringComparison(workspace.sources())),
                                       workspace.survey, now=_T0)

    # The sweep marked the file it compared as changed; the newer row keeps its own verdict and adds the mark.
    assert result.due == {'docs/a.md': 'changed'}
    row = workspace.row('docs/a.md')
    assert row.verdict_fingerprint == hashlib.sha256(_NOTE + b'edited').hexdigest()
    assert row.queued_at is not None


_MIXED = {'docs/guide.md': _NOTE, 'notes/a.md': _NOTE + b'a', 'notes/b.md': _NOTE + b'b',
          'notes/sub/c.md': _NOTE + b'c'}


def _policy_workspace(tmp_path, stanza: str = _DECLARED.format(name='docs') + _DISCOVERY, *,
                      git: bool = False) -> _Workspace:
    workspace = _Workspace(tmp_path, _MIXED, stanza=stanza, git=git)
    assert workspace.apply_policy(_T0).applied
    return workspace


def test_an_ignore_edit_withdraws_exactly_the_files_it_now_excludes(tmp_path):
    workspace = _policy_workspace(tmp_path)
    with workspace.connect() as conn:
        assert not applied_rules.needs_policy_pass(conn, 'ws-a', workspace.policy().policy_hash)
    workspace.declare(_DECLARED.format(name='docs') + _DISCOVERY + _IGNORE_SUB)

    with workspace.connect() as conn:
        assert applied_rules.needs_policy_pass(conn, 'ws-a', workspace.policy().policy_hash)
    result = workspace.apply_policy(_T0)

    assert (result.applied, result.withdrawn, result.sweep.due) == (True, ('notes/sub/c.md',), {})
    assert workspace.row('notes/sub/c.md') is None and workspace.row('notes/a.md').verdict == 'indexed'
    assert workspace.workspace().policy_sha256 == workspace.policy().policy_hash


def test_a_policy_pass_that_applies_answers_the_sweeps_owed_before_it(tmp_path):
    workspace = _policy_workspace(tmp_path)
    before = workspace.workspace().sweep_requested
    with workspace.connect() as conn:
        sweep.owe_sweep(conn, 'ws-a', 'lost events', _T0)
    workspace.declare(_DECLARED.format(name='docs') + _DISCOVERY + _IGNORE_SUB)

    # It compared the whole workspace under the new policy, as a sweep does.
    assert workspace.apply_policy(_T0 + timedelta(minutes=1)).applied
    assert (workspace.workspace().sweep_covered, workspace.workspace().sweep_owed_reason) == (before + 1, None)


def test_a_parser_option_edit_marks_exactly_its_declarations_files_due(tmp_path):
    workspace = _Workspace(tmp_path, {**_MIXED, 'docs/blank.md': _BLANK},
                           stanza=_DECLARED.format(name='docs') + _DISCOVERY)
    assert workspace.apply_policy(_T0).applied
    before = workspace.row('docs/guide.md')
    assert workspace.row('docs/blank.md').verdict == 'left_out'
    workspace.declare(_DECLARED.format(name='docs') + '[workspace."ws-a".sources.parser_options]\n'
                      'csv_rows_per_chunk = 2\n' + _DISCOVERY)

    result = workspace.apply_policy(_T0)

    # Its last good passages stay in place until the ingestion step reads it under the new options. A file left
    # out under the old options is read again too, since the new ones could change what it yields.
    assert (result.applied, result.withdrawn, result.sweep.due) == (
        True, (), {'docs/blank.md': 'reader', 'docs/guide.md': 'reader'})
    row = workspace.row('docs/guide.md')
    assert (row.verdict, row.passage_count, row.queued_at is not None) == ('indexed', before.passage_count, True)
    assert workspace.drain(_T0) == {'docs/blank.md': 'left_out', 'docs/guide.md': 'indexed'}


def test_a_declaration_reorder_moves_a_shared_files_owner_without_withdrawing_it(tmp_path):
    one = '[[workspace."ws-a".sources]]\nname = "one"\npath = "docs"\nfiles = ["guide.md"]\n'
    two = '[[workspace."ws-a".sources]]\nname = "two"\npath = "docs"\nfiles = ["*"]\n'
    workspace = _policy_workspace(tmp_path, one + two + _DISCOVERY)
    assert workspace.row('docs/guide.md').source_name == 'one'
    workspace.declare(two + one + _DISCOVERY)

    result = workspace.apply_policy(_T0)

    assert (result.withdrawn, result.sweep.due) == ((), {'docs/guide.md': 'owner'})
    row = workspace.row('docs/guide.md')
    assert (row.source_name, row.stored_source_name, row.verdict) == ('two', 'one', 'indexed')


def _first_pass(workspace: _Workspace, root: Path) -> tuple[sweep.PolicyResult, object, dict]:
    """A first policy pass for a workspace the index holds nothing of: its result, record and rows."""
    policy = hashlib.sha256(b'first policy').hexdigest()

    def survey():
        return survey_workspace(root, declarations=(), discovers=True, ignore_rules=WorkspaceIgnore(root, ()))

    with workspace.connect() as conn:
        result = sweep.apply_policy(conn, WorkspaceRules('ws-new', root, policy, {None: _DISCOVERED}), survey,
                                    now=_T0)
        return result, file_ledger.read_workspace(conn, 'ws-new'), file_ledger.read_files(conn, 'ws-new')


def test_a_first_policy_pass_takes_what_it_could_list_and_records_the_folder_it_could_not(tmp_path):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE})
    root = tmp_path / 'ws-new'
    for key in ('notes/b.md', 'private/c.md'):
        (root / key).parent.mkdir(parents=True, exist_ok=True)
        (root / key).write_bytes(_NOTE + key.encode())

    with _unlistable(workspace, '../ws-new/private'):
        result, record, rows = _first_pass(workspace, root)

    assert (result.applied, sorted(rows), record.policy_owed) == (True, ['notes/b.md'], None)
    assert (record.walk_complete, sorted(record.listing.since)) == (False, ['private'])


@pytest.mark.parametrize('root_state', ['missing', 'unlistable'])
def test_a_first_policy_pass_takes_nothing_when_the_root_cannot_be_listed(tmp_path, root_state):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE})
    root = tmp_path / 'ws-new'
    blocked = _unlistable(workspace, '../ws-new') if root_state == 'unlistable' else nullcontext()
    if root_state == 'unlistable':
        (root / 'notes').mkdir(parents=True)
        (root / 'notes' / 'b.md').write_bytes(_NOTE)

    with blocked:
        result, record, rows = _first_pass(workspace, root)

    assert (result.applied, rows, record.policy_owed) == (False, {}, hashlib.sha256(b'first policy').hexdigest())


def test_a_first_pass_that_could_not_list_the_root_leaves_the_next_pass_first(tmp_path):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE})
    root = tmp_path / 'ws-new'
    for key in ('notes/b.md', 'private/c.md'):
        (root / key).parent.mkdir(parents=True, exist_ok=True)
        (root / key).write_bytes(_NOTE + key.encode())
    with _unlistable(workspace, '../ws-new'):
        assert not _first_pass(workspace, root)[0].applied

    # The deferred pass left a record that owes the policy, but nothing was applied and no file was taken.
    with _unlistable(workspace, '../ws-new/private'):
        result, record, rows = _first_pass(workspace, root)

    assert (result.applied, sorted(rows), record.policy_owed) == (True, ['notes/b.md'], None)


def test_a_workspace_with_prior_rows_and_no_stamped_policy_keeps_its_unseen_files(tmp_path):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE, 'docs/private/b.md': _NOTE + b'private'})
    with workspace.connect() as conn:
        # Rows without a recorded policy, as a build that recorded none leaves them.
        file_ledger.write_workspace(conn, replace(file_ledger.read_workspace(conn, 'ws-a'), policy_sha256=None))
        conn.commit()

    with _unlistable(workspace, 'docs/private'):
        result = workspace.apply_policy(_T0)

    assert result.applied
    assert workspace.row('docs/private/b.md') is not None


def test_a_partial_policy_applies_to_visible_files_and_defers_only_the_hidden_files(tmp_path):
    workspace = _policy_workspace(tmp_path)
    hidden = 'notes/sub/c.md'
    _marked(workspace, hidden)
    before = workspace.row(hidden)
    workspace.write(hidden, _NOTE + b'new private text')
    workspace.write('notes/sub/new.md', _NOTE)
    workspace.write('notes/new.md', _NOTE)
    workspace.declare(_DISCOVERY + '[workspace."ws-a".ignore]\npatterns = ["notes/b.md", "notes/sub/c.md"]\n')
    with _unlistable(workspace, 'notes/sub'):
        result = workspace.apply_policy(_T0)
        assert result.applied and result.withdrawn == ('notes/b.md',)
        assert workspace.workspace().policy_owed is None
        assert workspace.row('docs/guide.md').lane == 'discovered'
        with workspace.connect() as conn:
            assert observed_edits.mark_observed(conn, workspace.config, hidden, workspace.policy(), _T0) == 'survey'
            assert observed_edits.mark_observed(conn, workspace.config, 'notes/sub/new.md', workspace.policy(), _T0) == 'survey'
            assert observed_edits.mark_observed(conn, workspace.config, 'notes/a.md', workspace.policy(), _T0) is None
        workspace.sweep(_T0, fingerprint_all=True, release_held=True)
        workspace.drain(_T0)
        assert workspace.row(hidden) == before
        assert workspace.row('notes/sub/new.md') is None
        assert workspace.row('notes/new.md').verdict == 'indexed'
    workspace.settle(_T0, release_held=True)
    assert workspace.row(hidden) is None
    assert workspace.row('notes/sub/new.md').verdict == 'indexed'


def test_a_queued_file_reached_through_an_unlisted_declaration_waits_under_both_spellings(tmp_path):
    root = tmp_path / 'ws-a'
    _written_before(root, {'real/x.md': _NOTE, 'docs/guide.md': _NOTE})
    _link(root / 'docs/linked', root / 'real')
    workspace = _Workspace(tmp_path, {}, stanza=_THROUGH_LINK)
    key = 'real/x.md'
    _marked(workspace, key)
    before = workspace.row(key)
    assert before.selected_as == 'linked/x.md'
    workspace.write(key, _NOTE + b'changed')
    with _unlistable(workspace, 'docs'):
        assert workspace.apply_policy(_T0).applied
        with workspace.connect() as conn:
            assert observed_edits.mark_observed(conn, workspace.config, key, workspace.policy(), _T0) == 'survey'
        assert workspace.drain(_T0)[key] == 'unexamined'
        assert workspace.row(key) == before
    workspace.settle(_T0)
    assert workspace.row(key).stored_fingerprint != before.stored_fingerprint


def test_a_traversal_limit_gives_no_evidence_about_the_rest_of_the_workspace(tmp_path):
    from daecore.filesystem_walk import TraversalLimits

    workspace = _policy_workspace(tmp_path, stanza=_DISCOVERY)
    survey = survey_workspace(workspace.root, discovers=True, ignore_rules=WorkspaceIgnore(workspace.root),
                              limits=TraversalLimits(files=1, directories=20))
    assert not survey.complete and set(_MIXED) - survey.files.keys()
    with workspace.connect() as conn:
        result = sweep.apply_policy(conn, workspace.rules(), lambda: survey, now=_T0)
    assert not result.withdrawn
    assert all(workspace.row(key).verdict == 'indexed' for key in _MIXED)


def test_a_policy_pass_keeps_a_guarded_loss_while_a_sibling_changes(tmp_path):
    workspace = _policy_workspace(tmp_path)
    (workspace.root / 'docs/guide.md').unlink()
    workspace.write('notes/a.md', _NOTE + b'new text for the healthy sibling')
    workspace.declare(_DECLARED.format(name='docs') + _DISCOVERY + _IGNORE_SUB)
    result = workspace.apply_policy(_T0)
    assert result.applied and set(result.sweep.held) == {'docs/guide.md'}
    assert workspace.row('docs/guide.md').pending == 'held'
    assert workspace.drain(_T0)['notes/a.md'] == 'indexed'
    assert workspace.row('docs/guide.md').passage_count
    workspace.write('docs/new.md', _NOTE + b'new member of the declaration')
    assert workspace.settle(_T0) == {'docs/new.md': 'indexed'}
    assert workspace.row('docs/guide.md').pending == 'held'
    workspace.settle(_T0, release_held=True)
    assert workspace.row('docs/guide.md') is None


def test_an_ignore_file_edit_in_the_tree_leaves_out_exactly_the_files_it_names(tmp_path):
    workspace = _policy_workspace(tmp_path, git=True)
    # A new ignore file below the root is read by the next walk, which the workspace's policy was not applied with:
    # the walk changes nothing and owes the policy pass, which withdraws what the file leaves out.
    workspace.write('notes/.gitignore', b'sub/\n')
    assert (workspace.sweep(_T0).due, workspace.workspace().policy_owed) == ({}, workspace.policy().policy_hash)
    assert workspace.drain(_T0) == {}
    assert workspace.row('notes/sub/c.md').verdict == 'indexed'
    with workspace.connect() as conn:
        assert applied_rules.needs_policy_pass(conn, 'ws-a', workspace.policy().policy_hash)
    assert workspace.apply_policy(_T0).withdrawn == ('notes/sub/c.md',)

    # An edit to an ignore file the last walk read changes the policy the workspace ran under.
    workspace.write('.gitignore', b'notes/b.md\n')
    with workspace.connect() as conn:
        assert applied_rules.needs_policy_pass(conn, 'ws-a', workspace.policy().policy_hash)
    policy = workspace.apply_policy(_T0)
    assert (policy.applied, policy.withdrawn, policy.sweep.due) == (True, ('notes/b.md',), {})
    assert workspace.row('notes/a.md').verdict == 'indexed'


@pytest.mark.parametrize('change', ['an ignore file', 'the stanza'])
def test_a_sweep_under_rules_its_workspace_has_not_applied_changes_nothing_and_owes_the_policy_pass(tmp_path, change):
    workspace = _policy_workspace(tmp_path, git=True)
    with workspace.connect() as conn:
        sweep.owe_sweep(conn, 'ws-a', 'lost events', _T0)
        before = (file_ledger.read_files(conn, 'ws-a'), file_ledger.read_workspace(conn, 'ws-a'))
    if change == 'an ignore file':
        workspace.write('notes/.gitignore', b'sub/\n')
    else:
        workspace.declare(_DECLARED.format(name='docs') + _DISCOVERY + _IGNORE_SUB)
    workspace.write('notes/new.md', _NOTE + b'new')

    result = workspace.sweep(_T0 + timedelta(minutes=1))

    # Nothing a worker could act on was written: no row added, marked or moved, and the request is still owed.
    with workspace.connect() as conn:
        assert file_ledger.read_files(conn, 'ws-a') == before[0]
        assert not any(file_ledger.due_files(conn, 'ws-a', '9999-12-31T00:00:00Z'))
    record = workspace.workspace()
    assert (result.due, result.complete) == ({}, False)
    assert record == replace(before[1], policy_owed=workspace.policy().policy_hash)
    assert record.sweep_covered < record.sweep_requested
    policy = workspace.apply_policy(_T0 + timedelta(minutes=2))
    assert (policy.applied, policy.withdrawn) == (True, ('notes/sub/c.md',))
    assert workspace.workspace().sweep_covered == workspace.workspace().sweep_requested


def test_turns_run_from_the_ledger_alone_and_touch_only_the_files_it_holds_due(tmp_path):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE, 'docs/b.md': _NOTE + b'b', 'docs/c.md': _NOTE + b'c'})
    workspace.write('docs/a.md', _NOTE + b'edited')
    (workspace.root / 'docs' / 'b.md').unlink()
    workspace.sweep(_T0)
    # Edited after the sweep, so the ledger does not hold it due.
    workspace.write('docs/c.md', _NOTE + b'c edited')
    before = workspace.row('docs/c.md')

    # As after a restart: the turns read the ledger, not the sweep that marked it.
    with _opens() as opened:
        assert workspace.drain(_T0) == {'docs/a.md': 'indexed', 'docs/b.md': 'withdrawn'}
    assert ({name for name in opened if name.endswith('.md')}, workspace.row('docs/c.md')) == ({'a.md'}, before)
    assert workspace.drain(_T0) == {}


def test_no_turn_runs_under_a_policy_the_workspace_has_not_applied(tmp_path):
    workspace = _policy_workspace(tmp_path)
    workspace.write('notes/a.md', _NOTE + b'a edited')
    (workspace.root / 'notes' / 'b.md').unlink()
    assert workspace.sweep(_T0).due == {'notes/a.md': 'changed', 'notes/b.md': 'gone'}
    workspace.declare(_DECLARED.format(name='docs') + _DISCOVERY + _IGNORE_SUB)

    assert workspace.drain(_T0) == {}
    assert (workspace.row('notes/a.md').pending, workspace.row('notes/b.md').pending) == ('read', 'withdraw')
    assert workspace.apply_policy(_T0).withdrawn == ('notes/b.md', 'notes/sub/c.md')
    assert workspace.drain(_T0) == {'notes/a.md': 'indexed'}


def test_no_turn_runs_while_the_workspace_root_is_missing(tmp_path):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE, 'docs/b.md': _NOTE + b'b'})
    (workspace.root / 'docs' / 'b.md').unlink()
    workspace.sweep(_T0)
    shutil.rmtree(workspace.root)

    assert workspace.drain(_T0) == {}
    assert workspace.row('docs/b.md').pending == 'withdraw'


def test_a_failed_read_waits_for_its_retry_but_a_proven_loss_does_not(tmp_path):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE, 'docs/b.md': _NOTE + b'b'})
    workspace.write('docs/a.md', _NOTE + b'edited')
    workspace.write('docs/b.md', _NOTE + b'b edited')
    with _locked('a.md'), _locked('b.md'):
        assert workspace.settle(_T0) == {'docs/a.md': 'attempt', 'docs/b.md': 'attempt'}
    (workspace.root / 'docs' / 'b.md').unlink()
    workspace.sweep(_T0 + timedelta(minutes=1))

    assert workspace.drain(_T0 + timedelta(minutes=10)) == {'docs/b.md': 'withdrawn'}
    assert workspace.drain(_T0 + timedelta(minutes=15)) == {'docs/a.md': 'indexed'}


def test_a_file_its_turn_cannot_examine_keeps_its_mark(tmp_path, monkeypatch):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE, 'docs/b.md': _NOTE + b'b'})
    (workspace.root / 'docs' / 'b.md').unlink()
    workspace.sweep(_T0)
    real_stat = os.stat

    def stat(path, *args, **kwargs):
        if Path(path).name == 'b.md':
            raise PermissionError(13, 'denied', str(path))
        return real_stat(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, 'stat', stat)
        assert workspace.drain(_T0) == {'docs/b.md': 'unexamined'}
    assert (workspace.row('docs/b.md').verdict, workspace.row('docs/b.md').pending) == ('indexed', 'withdraw')


def test_a_file_gone_with_the_folder_its_declared_link_led_to_is_not_withdrawn_by_its_turn(tmp_path):
    root = tmp_path / 'ws-a'
    _written_before(root, {f'real/r{number}.md': _NOTE + f'record {number}'.encode() for number in range(2)})
    _link(root / 'linked', root / 'real')
    workspace = _Workspace(tmp_path, {}, stanza=_DECLARED.format(name='linked'))
    workspace.write('real/r0.md', _NOTE + b'record 0 edited')
    assert workspace.sweep(_T0).due == {'real/r0.md': 'changed'}
    shutil.rmtree(root / 'real')

    # The link is still there but its folder is not, as when the drive it leads to is unavailable: the file's
    # absence proves nothing, and only a complete look can decide.
    assert workspace.drain(_T0) == {'real/r0.md': 'confirm'}
    assert (workspace.row('real/r0.md').verdict, workspace.row('real/r0.md').pending) == ('indexed', 'confirm')
    assert workspace.workspace().sweep_owed_reason == 'losses that need a complete look'


def test_a_turn_reads_a_file_only_under_the_owner_that_still_reaches_it(tmp_path):
    workspace = _linked_workspace(tmp_path, _THROUGH_LINK + _BY_NAME)
    workspace.write('real/x.md', _NOTE + b'linked edited')
    assert workspace.sweep(_T0).due == {'real/x.md': 'changed'}
    _unlink(workspace.root / 'docs' / 'linked')

    # The later declaration names the file too, but only a complete look decides which declaration takes it now.
    assert workspace.drain(_T0) == {'real/x.md': 'confirm'}
    assert workspace.workspace().sweep_owed_reason == 'losses that need a complete look'
    assert workspace.sweep(_T0 + timedelta(minutes=1)).due == {'real/x.md': 'owner'}
    assert workspace.drain(_T0 + timedelta(minutes=1)) == {'real/x.md': 'indexed'}
    assert (_passage_owners(workspace, 'real/x.md'), workspace.workspace().sweep_owed_reason) == ({'second'}, None)


def test_a_loss_a_complete_look_proved_is_withdrawn_only_while_the_present_agrees(tmp_path):
    root = tmp_path / 'ws-a'
    _written_before(root, {'real/x.md': _NOTE + b'linked', 'docs/own.md': _NOTE + b'own'})
    _link(root / 'docs' / 'linked', root / 'real')
    workspace = _Workspace(tmp_path, {}, stanza=_THROUGH_LINK.replace('"linked/x.md"', '"linked/x.md", "own.md"')
                           + _DISCOVERY.replace('true', 'false'))
    _unlink(root / 'docs' / 'linked')
    assert workspace.sweep(_T0).due == {'real/x.md': 'ineligible'}

    # Its owner reaches it again before its turn, so the turn reads it.
    _link(root / 'docs' / 'linked', root / 'real')
    assert workspace.drain(_T0) == {'real/x.md': 'reused'}
    _unlink(root / 'docs' / 'linked')
    assert workspace.sweep(_T0 + timedelta(minutes=1)).due == {'real/x.md': 'ineligible'}
    assert workspace.drain(_T0 + timedelta(minutes=1)) == {'real/x.md': 'withdrawn'}


def test_an_emptied_or_deleted_discovered_file_is_withdrawn_on_its_turn(tmp_path):
    workspace = _policy_workspace(tmp_path)
    workspace.write('notes/a.md', b'')
    workspace.write('notes/b.md', _NOTE + b'b edited')
    assert workspace.sweep(_T0).due == {'notes/a.md': 'ineligible', 'notes/b.md': 'changed'}
    (workspace.root / 'notes' / 'b.md').unlink()

    assert workspace.drain(_T0) == {'notes/a.md': 'withdrawn', 'notes/b.md': 'withdrawn'}
    assert (workspace.row('notes/a.md'), workspace.row('notes/b.md')) == (None, None)


def _marked(workspace: _Workspace, *keys: str) -> None:
    """Mark files due for a read, as the event that reports each one does."""
    with workspace.connect() as conn:
        conn.execute('BEGIN IMMEDIATE')
        file_ledger.mark(conn, 'ws-a', dict.fromkeys(keys, 'read'), '2026-11-24T12:00:00Z')
        conn.commit()


_MANY = {f'notes/n{number:02}.md': _NOTE + f'note {number}'.encode() for number in range(12)}


def test_an_isolated_delete_is_withdrawn_on_its_turn(tmp_path):
    workspace = _Workspace(tmp_path, _MANY, stanza=_DISCOVERY)
    (workspace.root / 'notes' / 'n00.md').unlink()
    _marked(workspace, 'notes/n00.md')

    # Its siblings are still there, so it is not part of a loss a guard would hold.
    assert workspace.drain(_T0) == {'notes/n00.md': 'withdrawn'}


def test_a_workspace_that_lost_every_file_asks_for_a_look_instead_of_withdrawing_on_turns(tmp_path):
    workspace = _Workspace(tmp_path, _MANY, stanza=_DISCOVERY)
    for key in _MANY:
        (workspace.root / key).unlink()
    _marked(workspace, *_MANY)

    assert workspace.drain(_T0) == dict.fromkeys(_MANY, 'confirm')
    assert workspace.workspace().sweep_owed_reason == 'losses that need a complete look'
    assert workspace.sweep(_T0 + timedelta(minutes=1)).held == dict.fromkeys(
        _MANY, 'the workspace lost all of its 12 files at once')


def test_a_file_whose_folder_went_with_it_asks_for_a_look_instead_of_withdrawing_on_its_turn(tmp_path):
    workspace = _Workspace(tmp_path, _MIXED, stanza=_DISCOVERY)
    shutil.rmtree(workspace.root / 'notes' / 'sub')
    _marked(workspace, 'notes/sub/c.md')

    # A folder moved or removed, or a drive behind it gone, is not an isolated delete: a look decides.
    assert workspace.drain(_T0) == {'notes/sub/c.md': 'confirm'}
    assert workspace.sweep(_T0 + timedelta(minutes=1)).due == {'notes/sub/c.md': 'gone'}
    assert workspace.drain(_T0 + timedelta(minutes=1)) == {'notes/sub/c.md': 'withdrawn'}


def test_a_declarations_last_file_gone_asks_for_a_look_instead_of_withdrawing_on_its_turn(tmp_path):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE, 'notes/b.md': _NOTE + b'b'})
    (workspace.root / 'docs' / 'a.md').unlink()
    _marked(workspace, 'docs/a.md')

    assert workspace.drain(_T0) == {'docs/a.md': 'confirm'}
    assert workspace.sweep(_T0 + timedelta(minutes=1)).held == {
        'docs/a.md': "declaration 'docs' held passages and now matches nothing"}


def test_a_loss_below_a_folder_that_cannot_be_listed_is_held_even_by_sync(tmp_path):
    workspace = _Workspace(tmp_path, _MIXED, stanza=_DISCOVERY)
    (workspace.root / 'notes' / 'sub' / 'c.md').unlink()

    # The folder's listing failed, as a link to a drive no longer there does: the file's absence proves nothing.
    with _unlistable(workspace, 'notes/sub'):
        result = workspace.sweep(_T0, release_held=True)
    assert (result.unexamined, result.due, result.held) == (
        {'notes/sub/c.md': 'a folder above it could not be listed'}, {}, {})
    row = workspace.row('notes/sub/c.md')
    assert (row.verdict, row.pending) == ('indexed', None)


def test_a_file_replaced_by_a_folder_is_withdrawn_on_its_turn(tmp_path):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE, 'docs/b.md': _NOTE + b'b'})
    workspace.write('docs/b.md', _NOTE + b'b edited')
    assert workspace.sweep(_T0).due == {'docs/b.md': 'changed'}
    (workspace.root / 'docs' / 'b.md').unlink()
    (workspace.root / 'docs' / 'b.md').mkdir()

    assert workspace.drain(_T0) == {'docs/b.md': 'withdrawn'}


def test_a_file_a_declaration_names_is_withdrawn_only_once_a_complete_look_proves_it_gone(tmp_path):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE, 'docs/b.md': _NOTE + b'b', 'real/x.md': _NOTE + b'x'},
                           stanza=_DECLARED.format(name='docs') + _BY_NAME)
    workspace.write('docs/a.md', _NOTE + b'a edited')
    workspace.write('real/x.md', _NOTE + b'x edited')
    assert workspace.sweep(_T0).due == {'docs/a.md': 'changed', 'real/x.md': 'changed'}
    (workspace.root / 'docs' / 'a.md').unlink()
    (workspace.root / 'real' / 'x.md').unlink()

    # Gone from the folder its declaration takes it from, a file is proven gone. A file a declaration names is its
    # own anchor, so its absence alone proves nothing.
    assert workspace.drain(_T0) == {'docs/a.md': 'withdrawn', 'real/x.md': 'confirm'}
    # Listing its parent establishes the named file's absence and releases it without a manual sync.
    later = _T0 + timedelta(minutes=1)
    result = workspace.sweep(later)
    assert (result.held, result.due) == ({}, {'real/x.md': 'gone'})
    assert workspace.drain(later) == {'real/x.md': 'withdrawn'}
    assert workspace.row('real/x.md') is None


def test_a_discovered_files_turn_reads_it_under_the_ignore_files_the_build_recorded(tmp_path):
    workspace = _Workspace(tmp_path, {'.gitignore': b'build/\n', 'notes/a.md': _NOTE + b'a',
                                      'notes/sub/.gitignore': b'draft.md\n', 'notes/sub/c.md': _NOTE + b'c'},
                           stanza=_DISCOVERY, git=True)
    in_tree = {Path(path).relative_to(workspace.root).as_posix()
               for path, inside, _digest in json.loads(workspace.workspace().ignore_files) if inside}
    assert in_tree == {'.gitignore', 'notes/sub/.gitignore'}
    workspace.write('notes/sub/c.md', _NOTE + b'c edited')
    assert workspace.sweep(_T0).due == {'notes/sub/c.md': 'changed'}

    # The ignore files that decide it are the ones the build read, so the turn reads it.
    assert workspace.drain(_T0) == {'notes/sub/c.md': 'indexed'}
    assert workspace.workspace().policy_owed is None


def test_a_turn_that_meets_an_edited_ignore_file_stops_until_the_policy_pass(tmp_path):
    workspace = _policy_workspace(tmp_path, git=True)
    workspace.write('.gitignore', b'other/\n')
    assert workspace.apply_policy(_T0).applied
    workspace.write('notes/a.md', _NOTE + b'a edited')
    assert workspace.sweep(_T0).due == {'notes/a.md': 'changed'}
    # Under the ignore files the policy was applied with, its turn reads it.
    assert workspace.drain(_T0) == {'notes/a.md': 'indexed'}
    workspace.write('notes/a.md', _NOTE + b'a edited again')
    assert workspace.sweep(_T0).due == {'notes/a.md': 'changed'}
    workspace.write('.gitignore', b'notes/a.md\n')

    # The ignore file that decides the file changed since the policy was applied: nothing is read or withdrawn
    # until the pass applies it.
    assert workspace.drain(_T0) == {}
    assert workspace.workspace().policy_owed == workspace.policy().policy_hash
    assert workspace.apply_policy(_T0).withdrawn == ('notes/a.md',)


def test_a_drain_that_meets_an_edited_ignore_file_gives_no_later_file_its_turn(tmp_path):
    workspace = _Workspace(tmp_path, {'archive/a.md': _NOTE + b'a', 'docs/b.md': _NOTE + b'b'},
                           stanza=_DECLARED.format(name='docs') + _DISCOVERY, git=True)
    workspace.write('archive/a.md', _NOTE + b'a edited')
    workspace.write('docs/b.md', _NOTE + b'b edited')
    assert set(workspace.sweep(_T0).due) == {'archive/a.md', 'docs/b.md'}
    workspace.write('.gitignore', b'other/\n')

    # No ignore file decides the declared file, but the workspace's rules wait for their pass, so it waits too.
    assert workspace.drain(_T0) == {}
    assert workspace.row('docs/b.md').pending == 'read'
    assert workspace.workspace().policy_owed == workspace.policy().policy_hash
    assert workspace.apply_policy(_T0).applied
    assert workspace.drain(_T0) == {'archive/a.md': 'indexed', 'docs/b.md': 'indexed'}


def test_a_sweep_answers_only_the_requests_made_before_it_began(tmp_path):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE})
    workspace.sweep(_T0)
    before = workspace.workspace().sweep_requested
    with workspace.connect() as conn:
        sweep.owe_sweep(conn, 'ws-a', 'lost events', _T0 + timedelta(minutes=1))
        sweep.owe_sweep(conn, 'ws-a', 'lost events again', _T0 + timedelta(minutes=3))
    owed = workspace.workspace()
    # The cause and time that began the wait stand while any request is unanswered.
    assert (owed.sweep_requested, owed.sweep_covered, owed.sweep_owed_reason) == (before + 2, before, 'lost events')
    assert datetime.fromisoformat(owed.sweep_owed_since) == _T0 + timedelta(minutes=1)

    def survey_while_events_are_lost():
        # Events are lost while the walk runs, stamped by a clock set back an hour: the walk may already have passed
        # the folder they changed, and no clock decides that.
        surveyed = workspace.survey()
        with workspace.connect() as conn:
            sweep.owe_sweep(conn, 'ws-a', 'lost during the walk', _T0 - timedelta(hours=1))
        return surveyed

    with workspace.connect() as conn:
        assert sweep.sweep_workspace(conn, workspace.rules(), survey_while_events_are_lost,
                                     now=_T0 + timedelta(minutes=4)).complete
    after = workspace.workspace()
    assert (after.sweep_requested, after.sweep_covered, after.sweep_owed_reason) == (before + 3, before + 2, 'lost events')
    workspace.sweep(_T0 + timedelta(minutes=5))
    answered = workspace.workspace()
    assert (answered.sweep_covered, answered.sweep_owed_since, answered.sweep_owed_reason) == (before + 3, None, None)


def test_a_sweep_overtaken_while_it_walks_writes_nothing(tmp_path):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE})
    workspace.write('docs/new.md', _NOTE + b'new')

    def survey_then_sweep_again():
        surveyed = workspace.survey()
        workspace.sweep(_T0 + timedelta(minutes=1))
        return surveyed

    with workspace.connect() as conn:
        late = sweep.sweep_workspace(conn, workspace.rules(), survey_then_sweep_again, now=_T0 + timedelta(minutes=2))
    # The sweep that finished first stands; the one it overtook reports itself incomplete.
    assert (late.due, late.complete) == ({}, False)
    assert datetime.fromisoformat(workspace.workspace().last_sweep_at) == _T0 + timedelta(minutes=1)

    # Only a sweep under the rules the workspace applied can overtake a policy pass: one under the new rules marks
    # nothing.
    applied, sources = workspace.survey, workspace.sources()
    applied_policy = workspace.policy().policy_hash
    workspace.declare(_DECLARED.format(name='docs') + _IGNORE_SUB)
    policy = workspace.policy().policy_hash

    def survey_then_sweep_under_the_applied_rules():
        surveyed = workspace.survey()
        with workspace.connect() as conn:
            assert sweep.sweep_workspace(conn,
                                         replace(workspace.rules(), policy_sha256=applied_policy, sources=sources),
                                         applied, now=_T0 + timedelta(minutes=3)).complete
        return surveyed

    with workspace.connect() as conn:
        passed = sweep.apply_policy(conn, replace(workspace.rules(), policy_sha256=policy),
                                    survey_then_sweep_under_the_applied_rules, now=_T0 + timedelta(minutes=4))
        assert not passed.applied and applied_rules.needs_policy_pass(conn, 'ws-a', policy)


def test_a_sweep_that_outlives_its_workspaces_removal_brings_back_nothing(tmp_path):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE})
    workspace.write('docs/new.md', _NOTE + b'new')
    with workspace.connect() as conn:
        sweep.owe_sweep(conn, 'ws-a', 'lost events', _T0)

    def survey_then_remove():
        surveyed = workspace.survey()
        with workspace.connect() as conn:
            conn.execute('BEGIN IMMEDIATE')
            file_ledger.clear_workspace(conn, 'ws-a')
            conn.commit()
        return surveyed

    with workspace.connect() as conn:
        result = sweep.sweep_workspace(conn, workspace.rules(), survey_then_remove, now=_T0 + timedelta(minutes=1))
        rows = file_ledger.read_files(conn, 'ws-a')
    assert (result.complete, rows, workspace.workspace()) == (False, {}, None)


def test_a_sweep_that_could_not_fingerprint_a_marked_file_does_not_pay_what_is_owed(tmp_path):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE})
    # Written now and read at once, so its row carries a recheck mark the next sweep must fingerprint.
    workspace.write('docs/a.md', _NOTE + b'again')
    workspace.settle(_T0)
    assert workspace.row('docs/a.md').recheck
    with workspace.connect() as conn:
        sweep.owe_sweep(conn, 'ws-a', 'lost events', _T0)

    with _locked('a.md'):
        incomplete = workspace.sweep(_T0 + timedelta(minutes=1))
    assert (incomplete.complete, workspace.workspace().sweep_owed_reason) == (False, 'lost events')
    assert workspace.sweep(_T0 + timedelta(minutes=2)).complete
    assert workspace.workspace().sweep_owed_since is None


@pytest.mark.skipif(os.name != 'nt', reason='Windows directory change reads')
def test_a_burst_that_drops_events_ends_with_every_changed_file_marked_due(tmp_path, monkeypatch):
    from watchdog.events import FileSystemEventHandler
    from watchdog.observers import winapi

    from daecore import file_watch

    files = {f'docs/n{number:02}.md': _NOTE + f'note {number}'.encode() for number in range(20)}
    workspace = _Workspace(tmp_path, files)
    monkeypatch.setattr(winapi, 'BUFFER_SIZE', 64)

    def owe(_root: str) -> None:
        with workspace.connect() as conn:
            sweep.owe_sweep(conn, 'ws-a', 'lost events', _T0)

    observer = file_watch.create_observer(on_lost=owe)
    observer.schedule(FileSystemEventHandler(), str(workspace.root), recursive=True)
    observer.start()
    try:
        for key, data in files.items():
            workspace.write(key, data + b' edited')
        deadline = time.monotonic() + 10
        while workspace.workspace().sweep_owed_since is None and time.monotonic() < deadline:
            time.sleep(0.05)
    finally:
        observer.stop()
        observer.join()

    assert workspace.workspace().sweep_owed_reason == 'lost events'
    result = workspace.sweep(_T0 + timedelta(minutes=1))
    assert result.due == {key: 'changed' for key in files}
    assert workspace.workspace().sweep_owed_since is None


_BUILT = {'docs/locked.md': _NOTE + b'locked', 'docs/sibling.md': _NOTE + b'sibling', 'docs/gone.md': _NOTE + b'gone',
          'docs/stable.md': _NOTE + b'stable', 'docs/restless.md': _NOTE + b'restless',
          'notes/open.md': _NOTE + b'open', 'notes/private/hidden.md': _NOTE + b'hidden'}


@contextmanager
def _candidate(workspace: _Workspace):
    """A private candidate generation copied from the served index, and a connection to it."""
    from daecore.storage.index import generations

    index_path = load_config(repo_root=workspace.root).index_path
    target = generations.begin_generation(index_path)
    with closing(connections.open_db(index_path)) as served, closing(connections.open_db(target)) as copy:
        served.backup(copy)
    with closing(connections.open_db(target)) as conn:
        yield target, conn


def _switch(workspace: _Workspace, target: Path) -> None:
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope
    from daecore.storage.index import generations

    with operation_scope('daecore.cli.refresh', initiator=Initiator.INTERNAL):
        generations.commit_generation(load_config(repo_root=workspace.root).index_path, target)


@contextmanager
def _unlistable(workspace: _Workspace, folder: str):
    from daecore import filesystem_walk
    from daecore.filesystem_walk import logical_path

    real, blocked = filesystem_walk.os.scandir, (workspace.root / folder).resolve()

    def scandir(path):
        if logical_path(path) == blocked:
            raise PermissionError(13, 'denied', str(path))
        return real(path)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(filesystem_walk.os, 'scandir', scandir)
        yield


@contextmanager
def _held_open(path: Path):
    with path.open('r+b') as holder:
        if os.name == 'nt':
            import msvcrt

            # Deny reads of the first byte while leaving metadata visible to the survey.
            msvcrt.locking(holder.fileno(), msvcrt.LK_NBLCK, 1)
            try:
                yield
            finally:
                msvcrt.locking(holder.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            # POSIX file locks are advisory. Inject the same read refusal at the checked open.
            with _locked(path.name):
                yield


@pytest.mark.parametrize('route', ['build', 'sweep', 'served'])
def test_reading_more_files_starts_no_more_git_processes_or_copies(tmp_path, monkeypatch, route):
    import subprocess

    from daecore.operation_files import WorkArea
    from daecore.server.lifecycle import ServingContext
    from tests._helpers.git import run_git

    keys = [f'{folder}/n{number}.md' for folder in ('docs', 'notes') for number in range(4)]
    workspace = _Workspace(tmp_path, {key: _NOTE + key.encode() for key in keys}, git=True)
    run_git(workspace.root, 'add', '-A')
    run_git(workspace.root, 'commit', '-q', '-m', 'notes')
    gits, copies = [], []
    run, allocate = subprocess.run, WorkArea.allocate

    def counted(command, *args, **kwargs):
        if Path(str(command[0])).stem.lower() == 'git':
            gits.append(command)
        return run(command, *args, **kwargs)

    def allocated(self, kind, **kwargs):
        if kind == 'parser-input':
            copies.append(kind)
        return allocate(self, kind, **kwargs)

    monkeypatch.setattr(subprocess, 'run', counted)
    monkeypatch.setattr(WorkArea, 'allocate', allocated)

    def costs_to_take(changed: list[str], revision: bytes, now: datetime) -> tuple[int, int]:
        gits.clear()
        copies.clear()
        for key in changed:
            workspace.write(key, _NOTE + key.encode() + revision)
        if route == 'build':
            with mock.patch.object(embedders, 'make_embedder', return_value=_Embedder()):
                rebuild.build_global_index(load_config(repo_root=workspace.root), load_registry())
        elif route == 'sweep':
            workspace.settle(now)
        else:
            with ServingContext(workspace.config) as serving:
                serving.file_turns.check_workspace(workspace.config, trigger='sync')
                serving.file_turns.drain_ready(workspace.config, embed=_embed)
        assert {key: workspace.row(key).stored_fingerprint for key in changed} == {
            key: hashlib.sha256(_NOTE + key.encode() + revision).hexdigest() for key in changed}
        return len(gits), len(copies)

    # Warm up before comparing one changed file with all of them at the same HEAD.
    costs_to_take(keys[-1:], b' first', _T0 + timedelta(minutes=1))
    # One run of reads reads each repository its files live in once, for their dates, and copies its text files
    # into one private file in turn, however many files it reads, as the build before the per-file route did.
    one, every = costs_to_take(keys[:1], b' one', _T0 + timedelta(minutes=2)), costs_to_take(
        keys, b' all', _T0 + timedelta(minutes=3))
    assert one == every and min(every) >= 1


@pytest.mark.parametrize('checkout_eol', ['lf', 'crlf'])
def test_a_second_file_edited_during_a_drain_has_the_same_date_as_a_single_turn(tmp_path, checkout_eol):
    from tests._helpers.git import run_git

    first, second, control = ('docs/a.md', 'docs/b.md', 'docs/c.md')
    work = _Workspace(tmp_path, dict.fromkeys((first, second, control), _NOTE), git=True)
    (work.root / '.gitattributes').write_bytes(f'*.md text eol={checkout_eol}\n'.encode())
    committed = _NOTE + b'Committed text.\n'
    if checkout_eol == 'crlf':
        committed = committed.replace(b'\n', b'\r\n')
    edited = committed.replace(b'Committed', b'Different')
    for key in (first, second, control):
        work.write(key, committed)
    run_git(work.root, 'add', '.gitattributes', 'docs')
    run_git(work.root, 'commit', '-qm', 'Record notes', date='2026-10-01T00:00:00Z')

    # Queue two files. The third takes a separate turn with its own fresh repository state.
    with work.connect() as conn:
        file_ledger.mark(conn, 'ws-a', {first: 'read', second: 'read'}, '2026-11-24T12:00:00Z')
        conn.commit()
        turns = []

        def after_turn(key, action):
            turns.append((key, action))
            if key == first:
                work.write(second, edited)

        due_files.drain(conn, work.rules(), WorkspaceIgnore(work.root, ()), Reading(work.config, _embed, _T0),
                        on_turn=after_turn)
        assert turns == [(first, 'indexed'), (second, 'indexed')]
        work.write(control, edited)
        assert file_ingest.ingest_file(work.config, work.sources()['docs'], work.root / control,
                                       conn=conn, embed=_embed, now=_T0).action == 'indexed'
        dates = {key: (date, basis) for key, date, basis in conn.execute(
            "SELECT source_path, corpus_date, json_extract(metadata, '$.corpus_date_basis') FROM chunks")}
    assert dates[first] == ('2026-10-01T00:00:00Z', 'last_committed')
    assert dates[second] == dates[control] == (None, None)


def test_an_ordinary_build_reads_a_file_already_waiting_that_its_own_survey_finds_unchanged(tmp_path):
    archive = {f'archive/{number}.md': _NOTE for number in range(33)}
    workspace = _Workspace(tmp_path, {**archive, 'docs/a.md': _NOTE})
    for key in archive:
        (workspace.root / key).unlink()
    edited = _NOTE.replace(b'decision', b'DECISION')
    workspace.write('docs/a.md', edited, mtime_ns=(workspace.root / 'docs' / 'a.md').stat().st_mtime_ns)
    # Only a full check sees the same-size edit. A page of losses held by the guard precedes its runnable key.
    found = workspace.sweep(_T0, fingerprint_all=True)
    assert set(found.held) == set(archive)
    assert found.due == {'docs/a.md': 'changed'}
    assert workspace.row('docs/a.md').pending == 'read'

    with _candidate(workspace) as (_target, conn):
        settling.settle_candidate(conn, workspace.rules(), Reading(workspace.config, _embed, _T0),
                                  survey_for=workspace.survey,
                                  ignore_rules_for=lambda: WorkspaceIgnore(workspace.root, workspace.policy().ignore_patterns))
        row = file_ledger.read_file(conn, 'ws-a', 'docs/a.md')

    assert (row.pending, row.verdict_fingerprint) == (None, hashlib.sha256(edited).hexdigest())


@pytest.mark.parametrize('interrupted', ['before the switch', 'after the switch'])
def test_an_ordinary_build_publishes_what_settled_and_owes_the_rest(tmp_path, monkeypatch, interrupted):
    from daecore.retrieval import file_ingest, file_turns
    from daecore.server.lifecycle import ServingContext
    from daecore.storage.index import generations
    from daecore.storage.index.pointer import read_pointer
    from daecore.testing import crashpoints
    from tests.indexing.test_ledger_candidate import _texts

    workspace = _Workspace(tmp_path, _BUILT, stanza=_DECLARED.format(name='docs') + _DISCOVERY)
    config = load_config(repo_root=workspace.root)
    before = read_pointer(config.index_path)
    locked, hidden, restless = 'docs/locked.md', 'notes/private/hidden.md', 'docs/restless.md'
    old_texts = {key: _texts(before.path, key) for key in (locked, hidden)}
    hidden_row = workspace.row(hidden)
    changed = {locked, hidden, restless, 'docs/sibling.md', 'docs/new.md'}
    for key in changed:
        workspace.write(key, _NOTE + key.encode() + b' edited')
    (workspace.root / 'docs/gone.md').unlink()

    read = file_ingest.packed_files.read_file
    revisions = []
    looks = []
    check = sweep.sweep_workspace

    def save_during_parse(*args, **kwargs):
        if kwargs['source_path'] == restless:
            revisions.append((workspace.root / restless).read_bytes())
            workspace.write(restless, revisions[-1] + b' again')
        return read(*args, **kwargs)

    def record_look(*args, **kwargs):
        found = check(*args, **kwargs)
        looks.append(found)
        return found

    monkeypatch.setattr(sweep, 'sweep_workspace', record_look)

    after_switch = interrupted == 'after the switch'
    boundary = 'ledger-publication-switched' if after_switch else 'ledger-publication-handed-over'

    class Stopped(BaseException):
        pass

    def interrupt(point):
        if point == boundary:
            raise Stopped()

    with monkeypatch.context() as patch, _held_open(workspace.root / locked), _unlistable(workspace, 'notes/private'):
        patch.setattr(file_ingest.packed_files, 'read_file', save_during_parse)
        patch.setattr(embedders, 'make_embedder', lambda **kw: _Embedder())
        patch.setattr(crashpoints, 'crashpoint', interrupt)
        with pytest.raises(Stopped):
            rebuild.rebuild_index(config, load_registry())
    assert len(revisions) > 1
    assert looks[-1].due == {restless: 'changed'} and hidden in looks[-1].unexamined
    pointer = read_pointer(config.index_path)
    if after_switch:
        assert pointer.generation == before.generation + 1
        built = pointer.path
        assert rebuild.complete_interrupted_publication(config, load_registry()).complete
    else:
        assert pointer == before
        built = generations.next_generation_candidate(config.index_path)

    with closing(connections.open_db_readonly(built, allow_wal=True)) as conn:
        rows = file_ledger.read_files(conn, 'ws-a')
        record = file_ledger.read_workspace(conn, 'ws-a')
    assert record.sweep_owed_reason == 'files still due at publication'
    assert record.sweep_requested > record.sweep_covered and not record.walk_complete
    assert set(rows) == set(_BUILT) - {'docs/gone.md'} | {'docs/new.md'}
    assert {key: row.pending for key, row in rows.items() if row.pending} == {restless: 'read', locked: 'read'}
    assert rows[restless].stored_fingerprint == hashlib.sha256(revisions[-1]).hexdigest()
    assert {key: row.attempt_cause for key, row in rows.items() if row.attempt_cause} == {locked: 'input_unreadable'}
    assert rows[locked].verdict == 'indexed'
    assert rows[hidden] == hidden_row and rows[hidden].verdict == 'indexed'
    for key in (locked, hidden):
        assert _texts(built, key) == old_texts[key] and old_texts[key]
    for key in ('docs/sibling.md', 'docs/new.md'):
        assert rows[key].stored_fingerprint == hashlib.sha256((workspace.root / key).read_bytes()).hexdigest()

    # The pre-switch stop leaves the predecessor's whole change set outstanding. The post-switch
    # stop leaves only the locked, unlisted and continually edited files behind.
    expected = {locked: 'retry', hidden: 'changed', restless: 'changed'} if after_switch else {
        **dict.fromkeys(changed, 'changed'), 'docs/new.md': 'new', 'docs/gone.md': 'gone'}
    later = datetime.fromisoformat(rows[locked].next_attempt_at) + timedelta(seconds=1)

    looks.clear()
    monkeypatch.setattr(file_turns, 'utc_now', lambda: later)
    settled = {}
    with ServingContext(workspace.config) as serving:
        assert serving.file_turns.check_workspace(workspace.config, trigger='startup').end == 'complete'
        assert [look.due for look in looks] == [expected]
        result = serving.file_turns.drain_ready(workspace.config, embed=_embed, on_turn=settled.__setitem__)
        assert result.end == 'empty'
        assert serving.file_turns.check_workspace(workspace.config, trigger='timer').end == 'complete'
        assert looks[-1].due == {}
    assert settled == {key: 'withdrawn' if key == 'docs/gone.md' else 'indexed' for key in expected}
    assert workspace.workspace().sweep_owed_since is None
    with workspace.connect() as conn:
        rows = file_ledger.read_files(conn, 'ws-a')
    assert set(rows) == set(_BUILT) - {'docs/gone.md'} | {'docs/new.md'}
    for key, row in rows.items():
        assert row.pending is None and row.attempt_cause is None
        contents = (workspace.root / key).read_bytes()
        assert row.stored_fingerprint == hashlib.sha256(contents).hexdigest()
        assert contents.decode().split('\n\n')[-1].strip() in '\n'.join(_texts(pointer.path, key))



def test_an_approved_list_publishes_exactly_its_files_and_the_rest_arrives_afterwards(tmp_path):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE + b'a', 'docs/b.md': _NOTE + b'b'})
    added = {f'docs/approved-{number:02}.md': _NOTE for number in range(35)}
    _written_before(workspace.root, added)
    roster = set(workspace.survey().files)  # What the approval listed.
    (workspace.root / 'docs' / 'b.md').unlink()
    workspace.write('docs/later.md', _NOTE + b'later')

    with _candidate(workspace) as (target, conn):
        result = settling.settle_approved(conn, workspace.rules(),
                                          WorkspaceIgnore(workspace.root, workspace.policy().ignore_patterns),
                                          Reading(workspace.config, _embed, _T0), workspace.survey(), roster)
        rows = file_ledger.read_files(conn, 'ws-a')
    _switch(workspace, target)

    # The approved file that has gone is recorded as gone; the file added after the approval is not published.
    assert result is not None and set(rows) == {'docs/a.md', *added}
    assert all(row.verdict == 'indexed' and row.pending is None for row in rows.values())
    assert workspace.workspace().sweep_owed_reason == 'files the approval did not list'
    result = workspace.sweep(_T0 + timedelta(minutes=1))
    assert result.due == {'docs/later.md': 'new'} and workspace.workspace().sweep_owed_since is None


def test_a_restore_publishes_its_sealed_candidate_and_reads_later_changes_afterwards(tmp_path):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE + b'a'})
    with _candidate(workspace) as (target, conn):
        # The candidate's document evidence is sealed for the proof; an edit after the seal is not read into it.
        sealed = file_ledger.read_files(conn, 'ws-a')
        workspace.write('docs/a.md', _NOTE + b'a edited after the seal')
        sweep.owe_sweep(conn, 'ws-a', 'changes after the restore seal', _T0)
        assert file_ledger.read_files(conn, 'ws-a') == sealed
    _switch(workspace, target)

    assert workspace.workspace().sweep_owed_reason == 'changes after the restore seal'
    assert workspace.sweep(_T0 + timedelta(minutes=1)).due == {'docs/a.md': 'changed'}
