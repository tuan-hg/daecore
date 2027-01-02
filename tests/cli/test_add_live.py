"""A folder added to an index that exists goes straight into it, without a copy of the whole index."""
from __future__ import annotations

import os
import subprocess
import sys
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore import exit_codes
from daecore.cli.commands.add import cmd_add
from daecore.config import load_config
from daecore.retrieval.build import live_add
from daecore.server.lifecycle import ServingContext
from daecore.storage.database import DB_ERRORS
from daecore.storage.index import (
    chunk_projection,
    connections,
    file_ledger,
    index_copy,
    metadata,
    vector_encoding,
)
from daecore.storage.index.errors import PassageGeometryMismatchError
from daecore.storage.index.generations import publication
from daecore.storage.index.pointer import generation_path, read_pointer
from daecore.testing import crashpoints
from daecore.workspace import intake
from daecore.workspace.registry import load_registry
from tests._helpers.git import run_git
from tests._helpers.model_stubs import model_free_release_stack

pytestmark = pytest.mark.usefixtures('isolated_daecore_home', 'absorb_authority')

REPOSITORY = Path(__file__).resolve().parents[2]


def _folder(root: Path, *names: str) -> Path:
    root.mkdir(parents=True)
    for name in names:
        (root / name).write_text(f'# {Path(name).stem}\n\nThe {Path(name).stem} page names the cobalt orchard lease.\n',
                                 encoding='utf-8')
    return root


def _add(root: Path, **options) -> int:
    with model_free_release_stack():
        return cmd_add(SimpleNamespace(path=str(root), yes=True, **options))


@pytest.fixture
def other(tmp_path, capsys) -> str:
    """A workspace already in the index, which every add here must leave as it is."""
    assert _add(_folder(tmp_path / 'other', 'existing.md')) == exit_codes.OK
    capsys.readouterr()
    return _workspace('other').workspace_id


def _workspace(name: str):
    entry, = (entry for entry in load_registry().workspaces if entry.display_name == name)
    return entry


def _reader():
    return closing(connections.open_db_readonly(load_config().index_path, allow_wal=True))


def _rows(table: str, workspace_id: str, *, without: tuple[str, ...] = ()) -> list[dict]:
    with _reader() as conn:
        cursor = conn.execute(f'SELECT * FROM {table} WHERE workspace_id=?', (workspace_id,))
        names = [column[0] for column in cursor.description]
        rows = [{name: value for name, value in zip(names, row, strict=True) if name not in without} for row in cursor]
    return sorted(rows, key=repr)


def _everything_of(workspace_id: str) -> dict:
    return {table: _rows(table, workspace_id) for table in ('chunks', 'documents', 'ledger_files', 'ledger_workspaces')}


def _files(name: str) -> tuple[set[str], set[str]]:
    """The workspace's searchable files, and those that wait to be read."""
    key = _workspace(name).workspace_id
    with _reader() as conn:
        searchable = {row[0] for row in conn.execute('SELECT source_path FROM chunks WHERE workspace_id=?', (key,))}
        waiting = {path for path, row in file_ledger.read_files(conn, key).items() if row.pending}
        assert conn.execute('PRAGMA quick_check').fetchone()[0] == 'ok'
    return searchable, waiting


def _generation() -> int:
    return read_pointer(load_config().index_path).generation


@pytest.fixture
def no_copy(monkeypatch) -> None:
    monkeypatch.setattr(index_copy, 'copy_index', lambda *_a, **_k: pytest.fail('the index was copied'))
    monkeypatch.setattr(publication, 'commit_generation', lambda *_a, **_k: pytest.fail('another index was switched to'))


_CHILD = """
import sys
from daecore.cli import entry
from tests._helpers.model_stubs import model_free_release_stack
sys.argv = ['daecore', *sys.argv[1:]]
with model_free_release_stack():
    sys.exit(entry.main())
"""


def _child(*command: str, **env: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, '-c', _CHILD, *command], cwd=REPOSITORY, capture_output=True, text=True, encoding='utf-8',
        errors='replace', timeout=120, env={**os.environ, **env})


def _killed_at(boundary: str, *command: str) -> None:
    """Run the command in a process that dies at ``boundary`` with no chance to clean up."""
    child = _child(*command, DAECORE_CRASHPOINT=f'drill:{boundary}')
    assert child.returncode == crashpoints.CRASH_EXIT_CODE, child.stdout + child.stderr


def test_a_new_folder_goes_into_the_index_in_use(tmp_path, other, no_copy, capsys):
    before = _everything_of(other)
    assert _add(_folder(tmp_path / 'project', 'README.md', 'guide.md', 'notes.md')) == exit_codes.OK
    assert _files('project') == ({'README.md', 'guide.md', 'notes.md'}, set())
    assert _everything_of(other) == before
    assert _generation() == 1
    with _reader() as conn:
        assert metadata.get_meta(conn, 'config_hash') == load_config().registry_signature
    shown = capsys.readouterr()
    assert 'Search available' in shown.out and '3 files indexed' in shown.err


def test_it_holds_what_a_copy_would_hold(tmp_path, other, monkeypatch):
    names = ('README.md', 'guide.md', 'notes.txt')
    assert _add(_folder(tmp_path / 'a' / 'live', *names)) == exit_codes.OK
    assert _generation() == 1
    monkeypatch.setattr(live_add, 'index_in_use_takes', lambda *_args: False)
    assert _add(_folder(tmp_path / 'b' / 'copied', *names)) == exit_codes.OK
    assert _generation() == 2
    live, copied = (_workspace(name).workspace_id for name in ('live', 'copied'))
    passage = ('source_path', 'position', 'section_path', 'content_ref_bytes', 'passage_content_hash_bytes', 'header_length',
               'source_map', 'type', 'title', 'source', 'origin', 'origin_subtype', 'corpus_state')
    file = ('source_path', 'lane', 'source_name', 'verdict', 'pending', 'queued_at', 'stored_fingerprint', 'stored_reader',
            'passage_count', 'attempt_cause', 'mark_count')
    record = ('policy_sha256', 'ignore_files', 'walk_complete', 'policy_owed', 'sweep_requested', 'sweep_covered',
              'sweep_owed_reason', 'membership_epoch', 'unlisted_folders')
    for table, columns in (('chunks', passage), ('ledger_files', file), ('ledger_workspaces', record)):
        here, there = ([tuple(row[name] for name in columns) for row in _rows(table, key)] for key in (live, copied))
        assert sorted(here, key=repr) == sorted(there, key=repr), table


def _refuse(error):
    def refused(*_args, **_kwargs):
        raise error
    return lambda monkeypatch: monkeypatch.setattr(live_add, 'check_index_contracts', refused)


def test_a_stopped_refresh_keeps_the_work_it_has_done(tmp_path, other, capsys):
    """A folder added now would change the index that the stopped build started from, and it could not go on."""
    _killed_at('build-pre-manifest', 'refresh', '--all')
    waiting = generation_path(Path(load_config().index_path), 2)
    assert waiting.exists()
    assert _add(_folder(tmp_path / 'project', 'README.md')) == exit_codes.PARTIAL
    assert 'daecore refresh --all' in capsys.readouterr().out
    assert waiting.exists() and _generation() == 1
    assert _files('project') == (set(), set())


@pytest.mark.parametrize('doubt', [
    _refuse(PassageGeometryMismatchError('cut by other rules')), _refuse(DB_ERRORS[0]('malformed')),
], ids=['an index the service may not write to', 'an index that cannot be read'])
def test_any_doubt_about_the_index_in_use_is_left_to_a_copy(tmp_path, other, monkeypatch, doubt):
    before = _rows('chunks', other)
    doubt(monkeypatch)
    assert _add(_folder(tmp_path / 'project', 'README.md', 'guide.md')) == exit_codes.OK
    assert _generation() == 2
    assert _files('project') == ({'README.md', 'guide.md'}, set())
    assert _rows('chunks', other) == before


def test_files_that_can_be_searched_are_replaced_in_a_copy(tmp_path, other, monkeypatch, capsys):
    """A repeated add checks what the first one indexed. Until that has succeeded, searches keep the old results."""
    root = _folder(tmp_path / 'project', 'README.md', 'guide.md', 'notes.md')
    original = crashpoints.crashpoint

    def stop(name):
        original(name)
        if name == 'ledger-file-committed':
            raise OSError('stopped after one file')

    with monkeypatch.context() as patch:
        patch.setattr(crashpoints, 'crashpoint', stop)
        assert _add(root) == exit_codes.PARTIAL
    assert 'Completed files are searchable' in capsys.readouterr().out
    assert _files('project') == ({'README.md'}, {'guide.md', 'notes.md'})
    assert _add(root) == exit_codes.OK
    assert 'some files are already searchable' in capsys.readouterr().out
    assert _files('project') == ({'README.md', 'guide.md', 'notes.md'}, set())
    assert _generation() == 2


_BOUNDARIES = {
    'live-add-requested': (set(), set()),
    'live-add-enrolled': (set(), {'README.md', 'guide.md'}),
    'ledger-file-before-commit': (set(), {'README.md', 'guide.md'}),
    'ledger-file-committed': ({'README.md'}, {'guide.md'}),
}


@pytest.mark.parametrize('boundary', _BOUNDARIES)
@pytest.mark.parametrize('finisher', ['add', 'service'])
def test_a_killed_add_harms_nothing_and_is_finished_by_the_next_add_or_the_service(tmp_path, other, boundary, finisher):
    before = _everything_of(other)
    root = _folder(tmp_path / 'project', 'README.md', 'guide.md')
    _killed_at(boundary, 'add', str(root), '--yes')
    assert _files('project') == _BOUNDARIES[boundary]
    assert _everything_of(other) == before

    if finisher == 'add':
        assert _add(root) == exit_codes.OK
    else:
        _let_the_service_catch_up(_workspace('project'))
    assert _files('project') == ({'README.md', 'guide.md'}, set())
    assert _rows('chunks', other) == before['chunks']


def _let_the_service_catch_up(entry) -> None:
    config = replace(load_config(), repo_root=Path(entry.root_path), workspace_id=entry.workspace_id)

    def embed(passages):
        return {chunk_projection.resolve_chunk_id(passage, workspace_id=entry.workspace_id):
                vector_encoding.pack_embedding([1.0] + [0.0] * 767) for passage in passages}

    with model_free_release_stack(), ServingContext(config) as serving:
        serving.file_turns.check_workspace(config, trigger='startup')
        serving.file_turns.drain(config, embed=embed)


def test_before_its_first_file_an_add_that_stops_does_not_call_files_searchable(tmp_path, other, monkeypatch, capsys):
    root = _folder(tmp_path / 'project', 'README.md', 'guide.md')

    def stop(name):
        if name == 'ledger-file-before-commit':
            raise OSError('stopped before the first file')

    with monkeypatch.context() as patch:
        patch.setattr(crashpoints, 'crashpoint', stop)
        assert _add(root) == exit_codes.PARTIAL
    assert 'its files are not searchable yet' in capsys.readouterr().out
    assert intake.workspace_publication(_workspace('project')) == 'queued'
    assert _add(root) == exit_codes.OK
    shown = capsys.readouterr()
    assert 'its files are not indexed yet' in shown.out and '2 files indexed' in shown.err
    assert _generation() == 1  # Nothing of it could be searched, so nothing had to be protected by a copy.


def test_a_service_that_has_the_index_open_finds_each_file_as_it_finishes(tmp_path, other, monkeypatch, no_copy):
    root = _folder(tmp_path / 'project', 'README.md', 'guide.md')
    with model_free_release_stack(), ServingContext(load_config()) as serving:
        reader, found = serving.searcher(allow_build=False), []

        def search(name='ledger-file-committed'):
            if name == 'ledger-file-committed':
                found.append({hit['source_path'] for hit in reader.hybrid_search('cobalt orchard lease', None, rerank=False)})

        search()
        monkeypatch.setattr(crashpoints, 'crashpoint', search)
        assert cmd_add(SimpleNamespace(path=str(root), yes=True)) == exit_codes.OK
        assert serving.searcher(allow_build=False) is reader
    assert found == [{'existing.md'}, {'existing.md', 'README.md'}, {'existing.md', 'README.md', 'guide.md'}]


def test_a_running_service_finds_what_another_process_added(tmp_path, other):
    root = _folder(tmp_path / 'project', 'README.md', 'guide.md')
    with model_free_release_stack(), ServingContext(load_config()) as serving:
        reader = serving.searcher(allow_build=False)

        def found():
            return {hit['source_path'] for hit in reader.hybrid_search('cobalt orchard lease', None, rerank=False)}

        assert found() == {'existing.md'}
        child = _child('add', str(root), '--yes')
        assert child.returncode == exit_codes.OK, child.stdout + child.stderr
        assert found() == {'existing.md', 'README.md', 'guide.md'}
        assert serving.searcher(allow_build=False) is reader


def test_rules_that_change_after_the_approval_leave_the_folder_out_of_the_index(tmp_path, other, monkeypatch, capsys):
    root = _folder(tmp_path / 'project', 'README.md', 'guide.md')
    run_git(root, 'init', '-q')
    takes = live_add.index_in_use_takes

    def change_first(*args):
        (root / '.gitignore').write_text('guide.md\n', encoding='utf-8')
        return takes(*args)

    monkeypatch.setattr(live_add, 'index_in_use_takes', change_first)
    assert _add(root) == exit_codes.PARTIAL
    assert 'ignore file changed' in capsys.readouterr().out
    with _reader() as conn:
        assert file_ledger.read_workspace(conn, _workspace('project').workspace_id) is None


def test_a_folder_with_nothing_to_index_is_recorded_in_the_index_in_use(tmp_path, other, no_copy):
    root = tmp_path / 'project'
    root.mkdir()
    assert _add(root) == exit_codes.OK
    record, = _rows('ledger_workspaces', _workspace('project').workspace_id)
    assert (record['policy_owed'], record['sweep_owed_reason']) == (None, 'files the approval did not list')
    assert _files('project') == (set(), set())
