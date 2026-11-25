"""The sweep: what it marks due from metadata alone, what it holds back, and what it never opens."""
from __future__ import annotations

import json
import os
import shutil
import time
from contextlib import closing, contextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from daecore import source_capture
from daecore.config import load_authority_document, load_config, resolve_workspace_policy
from daecore.eligibility import survey_workspace
from daecore.ignore_policy import WorkspaceIgnore
from daecore.retrieval import embedders, file_ingest, sweep, workspace_resolution
from daecore.retrieval.build import global_build
from daecore.storage.index import chunk_projection, connections, file_ledger, vector_encoding
from daecore.workspace.registry import WorkspaceEntry, load_registry, register_workspace

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')

_NOTE = b'# Note\n\nA decision and the reason for it, written for a person to read.\n'
_BLANK = b'   \n\n   \n'
# Content a cloud provider keeps elsewhere, told apart by its size alone.
_CLOUD = _NOTE + b'kept in the cloud until it is opened'
_T0 = datetime(2026, 11, 24, 12, 0, tzinfo=UTC)
_VECTOR = np.ones(768, dtype=np.float32)
_DECLARED = '[[workspace."ws-a".sources]]\nname = "{name}"\npath = "{name}"\nfiles = ["*"]\n'


class _Embedder:
    def embed(self, texts, batch_size=None, parallel=None):
        return [_VECTOR for _ in texts]

    def close(self):
        """No native model allocation to release."""


def _embed(chunks: list[dict]) -> dict[str, bytes]:
    return {chunk_projection.resolve_chunk_id(chunk, workspace_id='ws-a'): vector_encoding.pack_embedding(_VECTOR)
            for chunk in chunks}


class _Workspace:
    """One workspace of declared folders, built once and then brought onto the ledger by the ingestion step."""

    def __init__(self, tmp_path: Path, files: dict[str, bytes]):
        from tests._authority_fixtures import sync_authority_with_registry

        self.root = tmp_path / 'ws-a'
        # Written well before any read, so no read lands close enough to a file's time to need a recheck.
        old = time.time_ns() - 3_600_000_000_000
        for key, data in files.items():
            self.write(key, data, mtime_ns=old)
        folders = sorted({key.split('/')[0] for key in files})
        register_workspace(WorkspaceEntry('ws-a', 'ws-a', str(self.root), added_at='2026-11-24T00:00:00Z'))
        sync_authority_with_registry({'ws-a': ''.join(_DECLARED.format(name=name) for name in folders)})
        with mock.patch.object(embedders, 'make_embedder', return_value=_Embedder()):
            global_build.build_global_index(load_config(repo_root=self.root), load_registry())
        self.declared = {source.name: source for source in self.config().sources if source.origin == 'declared'}
        self.settle(_T0)

    def write(self, key: str, data: bytes, *, mtime_ns: int | None = None) -> Path:
        path = self.root / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        if mtime_ns is not None:
            os.utime(path, ns=(mtime_ns, mtime_ns))
        return path

    def config(self):
        config = load_config(repo_root=self.root)
        served = workspace_resolution.resolve_workspace_config(
            load_registry().get('ws-a'), embedder_model=config.embedder_model,
            manifest_index_path=config.index_path, manifest_only=True)
        return replace(served, index_path=config.index_path, is_global=True)

    def survey(self):
        policy = resolve_workspace_policy(load_authority_document(), 'ws-a')
        return survey_workspace(self.root, declarations=policy.sources, discovers=False,
                                ignore_rules=WorkspaceIgnore(self.root, policy.ignore_patterns))

    def connect(self):
        return closing(connections.open_db(load_config(repo_root=self.root).index_path))

    def sweep(self, now: datetime, **kwargs) -> sweep.SweepResult:
        with self.connect() as conn:
            return sweep.sweep_workspace(conn, 'ws-a', self.root, self.survey(), sources=self.declared, now=now,
                                         **kwargs)

    def drain(self, result: sweep.SweepResult, now: datetime) -> dict[str, str]:
        with self.connect() as conn:
            done = sweep.drain(self.config(), conn, 'ws-a', self.root, result,
                               source_for=lambda _key, _lane, owner: self.declared[owner], embed=_embed, now=now)
        return {key: outcome.action for key, outcome in done.items()}

    def settle(self, now: datetime, **kwargs) -> dict[str, str]:
        return self.drain(self.sweep(now, **kwargs), now)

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


def test_ordinary_changes_are_marked_due_and_settle(tmp_path):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE, 'docs/b.md': _NOTE + b'b'})
    workspace.write('docs/a.md', _NOTE + b'\n## Later\n\nAn added section.\n')
    workspace.write('docs/new.md', _NOTE + b'new')
    (workspace.root / 'docs' / 'b.md').unlink()

    result = workspace.sweep(_T0)

    assert result.due == {'docs/a.md': 'changed', 'docs/new.md': 'new', 'docs/b.md': 'gone'}
    assert workspace.drain(result, _T0) == {'docs/a.md': 'indexed', 'docs/new.md': 'indexed',
                                            'docs/b.md': 'withdrawn'}
    assert workspace.sweep(_T0).due == {}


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

    assert workspace.sweep(_T0 + timedelta(minutes=10)).due == {}
    assert workspace.sweep(_T0 + timedelta(minutes=16)).due == {'docs/a.md': 'retry'}
    workspace.write('docs/a.md', _NOTE + b'edited again')
    assert workspace.sweep(_T0 + timedelta(minutes=10)).due == {'docs/a.md': 'changed'}


def test_a_new_file_stays_due_until_it_is_read_even_across_a_restart(tmp_path):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE})
    workspace.write('docs/new.md', _NOTE + b'new')
    assert workspace.sweep(_T0).due == {'docs/new.md': 'new'}

    # The process stops before the file is read; the next sweep, as after a restart, finds it due again.
    later = workspace.sweep(_T0 + timedelta(minutes=1))
    assert later.due == {'docs/new.md': 'new'}
    assert workspace.drain(later, _T0) == {'docs/new.md': 'indexed'}
    assert workspace.sweep(_T0 + timedelta(minutes=2)).due == {}


def test_a_file_recreated_after_a_sweep_found_it_gone_is_read_again_not_withdrawn(tmp_path):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE, 'docs/b.md': _NOTE + b'b'})
    (workspace.root / 'docs' / 'b.md').unlink()
    result = workspace.sweep(_T0)
    assert result.due == {'docs/b.md': 'gone'}
    workspace.write('docs/b.md', _NOTE + b'b written again')

    assert workspace.drain(result, _T0) == {}
    assert workspace.row('docs/b.md').verdict == 'indexed'
    later = workspace.sweep(_T0 + timedelta(minutes=1))
    assert later.due == {'docs/b.md': 'changed'}
    assert workspace.drain(later, _T0) == {'docs/b.md': 'indexed'}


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
        if os.fspath(path).rstrip('\\/').endswith('records'):
            raise PermissionError(13, 'denied', os.fspath(path))
        return real(path)

    monkeypatch.setattr(filesystem_walk.os, 'scandir', scandir)
    # Every file the workspace held is gone, and the folder that held them cannot be listed: that proves nothing,
    # however many files it was.
    result = workspace.sweep(_T0, release_held=True)

    assert (set(result.held), result.due) == (set(files), {})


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
    shutil.rmtree(workspace.root)

    result = workspace.sweep(_T0, release_held=True)

    assert (result.due, result.held, result.complete) == ({}, {}, False)
    assert set(result.unexamined) == {'docs/a.md'}
    unlisted = json.loads(workspace.workspace().unlisted_folders)
    assert list(unlisted) == ['.'] and datetime.fromisoformat(unlisted['.']) == _T0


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
    from daecore.parsers import auto as auto_parser

    workspace = _Workspace(tmp_path, {'docs/blank.md': _BLANK, 'docs/later.md': _BLANK + b' ', 'docs/a.md': _NOTE,
                                      'docs/cloud.md': _CLOUD})
    # A record file over its limit is refused before any read; a placeholder is never opened.
    monkeypatch.setattr(auto_parser, 'JSON_MAX_INPUT_BYTES', 8)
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

    expected = {'docs/blank.md': ('left_out', 'empty', None), 'docs/big.json': ('left_out', 'unsupported', None),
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
    assert workspace.drain(result, _T0 + timedelta(hours=26)) == {'docs/cloud.md': 'indexed',
                                                                  'docs/later.md': 'indexed'}


def test_sweeps_run_every_fifteen_minutes_or_a_hundred_times_a_sweep():
    assert sweep.next_sweep_after(timedelta(seconds=2)) == timedelta(minutes=15)
    assert sweep.next_sweep_after(timedelta(seconds=30)) == timedelta(minutes=50)


def test_a_row_the_ingestion_step_writes_while_the_sweep_compares_keeps_what_it_wrote(tmp_path):
    import hashlib

    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE, 'docs/b.md': _NOTE + b'b'})
    workspace.write('docs/a.md', _NOTE + b'edited')
    edited = sweep.SweepResult({'docs/a.md': 'changed'}, {'docs/a.md': ('declared', 'docs')}, {}, {}, True)

    class IngestDuringComparison(dict):
        """The sources mapping, which reads docs/a.md the first time the comparison consults it."""

        fired = False

        def __getitem__(self, name):
            if not self.fired:
                self.fired = True
                assert workspace.drain(edited, _T0) == {'docs/a.md': 'indexed'}
            return super().__getitem__(name)

    with workspace.connect() as conn:
        result = sweep.sweep_workspace(conn, 'ws-a', workspace.root, workspace.survey(),
                                       sources=IngestDuringComparison(workspace.declared), now=_T0)

    # The sweep marked the file it compared as changed; the newer row keeps its own verdict and adds the mark.
    assert result.due == {'docs/a.md': 'changed'}
    row = workspace.row('docs/a.md')
    assert row.verdict_fingerprint == hashlib.sha256(_NOTE + b'edited').hexdigest()
    assert row.queued_at is not None
