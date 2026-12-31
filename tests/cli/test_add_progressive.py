"""Read an approved workspace as each complete file becomes searchable."""
import json
import re
from contextlib import ExitStack, closing
from types import SimpleNamespace

import pytest

from daecore import exit_codes
from daecore.cli.commands.add import cmd_add
from daecore.config import load_config
from daecore.retrieval import embedders
from daecore.retrieval.build.residency import INGEST_PERF_META
from daecore.storage.index import connections, file_ledger, metadata
from daecore.storage.index.generations import publication
from daecore.storage.index.pointer import read_pointer
from daecore.testing import crashpoints
from daecore.workspace.registry import load_registry
from tests._authority_fixtures import sync_authority_with_registry
from tests._helpers.git import run_git
from tests._helpers.model_stubs import model_free_release_stack

pytestmark = pytest.mark.usefixtures('isolated_daecore_home', 'absorb_authority')


def _new_workspace(root, files=96):
    root.mkdir()
    for n in range(files):
        name = 'README.md' if n == files - 1 else f'guide-{n:03d}.md'
        (root / name).write_bytes(f'# Guide {n}\n\nThis document explains the scheduled migration for tenant {n}.'.encode())


def _add(root, *, json=True):
    with model_free_release_stack():
        return cmd_add(SimpleNamespace(path=str(root), yes=True, json=json))


def _published():
    with closing(connections.open_db_readonly(load_config().index_path, allow_wal=True)) as reader:
        return _view(reader)


def _view(reader):
    ws, = load_registry().workspaces
    rows = file_ledger.read_files(reader, ws.workspace_id)
    visible = {path for path, in reader.execute('SELECT DISTINCT source_path FROM chunks WHERE memory_id IS NULL')}
    pending = {path for path, row in rows.items() if row.pending == 'read'}
    assert file_ledger.initial_indexing(reader, [ws.workspace_id]) == bool(pending)
    assert not file_ledger.initial_indexing(reader, ['other'])
    return visible, pending


@pytest.mark.parametrize('many_files', [True, False], ids=['many-files', 'large-files'])
def test_first_search_precedes_completion_with_the_same_approval(tmp_path, monkeypatch, capsys, many_files):
    root = tmp_path / 'project'
    if many_files:
        _new_workspace(root)
    else:
        root.mkdir()
        (root / 'README.md').write_bytes(b'# Start here\n\nThe deployment overview for the application.')
        for name in ('build', 'deploy'):
            paragraph = f'The {name} step reads the configuration and records which files it used.\n\n'.encode()
            (root / f'{name}.md').write_bytes(paragraph * (512 * 1024 // len(paragraph) + 1))
    approved = {p.name for p in root.iterdir()}
    publish = publication.commit_generation
    views = []

    def observe(*args, **kwargs):
        result = publish(*args, **kwargs)
        views.append(_published())
        if len(views) == 1:
            (root / 'unapproved.md').write_bytes(b'# Later\n\nThis file arrived after approval.')
        return result

    monkeypatch.setattr(publication, 'commit_generation', observe)
    assert _add(root) == exit_codes.OK
    reply = json.loads(capsys.readouterr().out)
    early, = views
    visible, pending = early
    assert visible == {'README.md'}
    assert pending == approved - visible
    assert _published() == (approved, set())
    assert reply['complete'] and reply['publication_complete']
    assert reply['document_count'] == len(approved)
    with closing(connections.open_db_readonly(load_config().index_path, allow_wal=True)) as reader:
        assert reader.execute('SELECT COUNT(*) FROM chunks').fetchone()[0] == reply['workspace_chunk_count']


def test_each_committed_file_extends_search_without_exposing_a_partial_write(tmp_path, monkeypatch):
    root = tmp_path / 'project'
    _new_workspace(root)
    visible = []
    original = crashpoints.crashpoint
    reader = None

    def observe(name, *args, **kwargs):
        nonlocal reader
        original(name, *args, **kwargs)
        if name not in ('ledger-file-before-commit', 'ledger-file-committed'):
            return
        index = load_config().index_path
        pointer = read_pointer(index)
        if pointer is None:
            return
        if reader is None:
            reader = stack.enter_context(closing(connections.open_db_readonly(index, allow_wal=True)))
        if name == 'ledger-file-before-commit':
            reader.execute('BEGIN')
        else:
            # A request that started before the write keeps its old view.
            old, waiting = _view(reader)
            assert (len(old), len(waiting)) == visible[-1][2:]
            reader.rollback()
        files, pending = _view(reader)
        visible.append((name, pointer.generation, len(files), len(pending)))

    monkeypatch.setattr(crashpoints, 'crashpoint', observe)
    with ExitStack() as stack:
        assert _add(root) == exit_codes.OK
    assert visible == [event for count in range(1, 96) for event in (
        ('ledger-file-before-commit', 1, count, 96 - count),
        ('ledger-file-committed', 1, count + 1, 95 - count),
    )]


def _result_lines(shown):
    """What the build says it did to the workspace's files."""
    return re.findall(r'^ +project .*?(\d+ files.*)$', shown.err, re.MULTILINE)


def test_the_result_line_counts_every_file_and_not_only_the_first(tmp_path, capsys):
    root = tmp_path / 'project'
    _new_workspace(root, files=4)
    assert _add(root, json=False) == exit_codes.OK
    shown = capsys.readouterr()
    assert _result_lines(shown) == ['4 files indexed']
    assert shown.out.index('Workspace added') < shown.out.index('Search available') < shown.out.index('Workspace ready')


def test_an_interrupted_add_gives_no_result_until_a_later_one_reads_the_rest(tmp_path, monkeypatch, capsys):
    root = tmp_path / 'project'
    _new_workspace(root, files=4)
    original, writes = crashpoints.crashpoint, []

    def interrupt(name, *args, **kwargs):
        original(name, *args, **kwargs)
        if name == 'ledger-file-before-commit':
            writes.append(name)
            if len(writes) == 3:
                raise OSError('interrupted file publication')

    with monkeypatch.context() as patch:
        patch.setattr(crashpoints, 'crashpoint', interrupt)
        assert _add(root, json=False) == exit_codes.PARTIAL
    assert _result_lines(capsys.readouterr()) == []
    assert _add(root, json=False) == exit_codes.OK
    line, = _result_lines(capsys.readouterr())
    assert re.fullmatch(r'4 files \W+ 2 new', line)


@pytest.mark.parametrize('replace_existing', [False, True])
def test_interrupted_add_keeps_first_results_and_repeating_add_finishes(tmp_path, monkeypatch, capsys, replace_existing):
    root = tmp_path / 'project'
    _new_workspace(root)
    original = crashpoints.crashpoint
    writes = []

    def interrupt(name, *args, **kwargs):
        original(name, *args, **kwargs)
        if name == 'ledger-file-before-commit':
            writes.append(name)
            if len(writes) == 11:
                raise OSError('interrupted file publication')

    with monkeypatch.context() as patch:
        patch.setattr(crashpoints, 'crashpoint', interrupt)
        assert _add(root) == exit_codes.PARTIAL
    failure = json.loads(capsys.readouterr().out)
    assert not failure['complete'] and failure['registered']
    assert not failure['publication_complete'] and 'searchable' in failure['error']
    visible, pending = _published()
    assert 'README.md' in visible and len(visible) == 10 and len(pending) == 86
    retried = []
    if replace_existing:
        (root / 'README.md').write_bytes(b'# Replacement\n\nThe project now has a different purpose.')

    def resume(name, *args, **kwargs):
        original(name, *args, **kwargs)
        if name == 'ledger-file-committed' and not retried:
            retried.append(_published())

    monkeypatch.setattr(crashpoints, 'crashpoint', resume)
    assert _add(root) == exit_codes.OK
    assert json.loads(capsys.readouterr().out)['publication_complete']
    more, remaining = retried[0]
    if replace_existing:
        assert more == visible and remaining == pending
    else:
        assert visible < more and len(more) == 11 and len(remaining) == 85
    assert _published() == (visible | pending, set())


def test_a_small_add_skips_an_empty_readme_and_serves_the_first_useful_file(tmp_path, monkeypatch):
    root = tmp_path / 'project'
    root.mkdir()
    (root / 'README.md').write_bytes(b'   \n')
    (root / 'a.md').write_bytes(b'# Start\n\nThe first available document.')
    (root / 'b.md').write_bytes(b'# Later\n\nThe second available document.')
    publish = publication.commit_generation
    views = []

    def observe(*args, **kwargs):
        result = publish(*args, **kwargs)
        views.append(_published())
        return result

    monkeypatch.setattr(publication, 'commit_generation', observe)
    assert _add(root) == exit_codes.OK
    assert views == [({'a.md'}, {'b.md'})]
    assert _published() == ({'a.md', 'b.md'}, set())


@pytest.mark.parametrize('empty_first', [False, True])
def test_add_skips_extra_switch_for_short_work_or_an_empty_first_group(tmp_path, capsys, empty_first):
    root = tmp_path / 'project'
    root.mkdir()
    (root / 'notes.md').write_bytes(b'# Notes\n\nThe cobalt orchard lease renews in September.')
    if empty_first:
        for i in range(64):
            (root / f'early-{i}.md').write_bytes(b'   \n')
    assert _add(root) == exit_codes.OK
    assert json.loads(capsys.readouterr().out)['workspace_chunk_count'] == 1
    assert read_pointer(load_config().index_path).generation == 1
    assert _published() == ({'notes.md'}, set())


def test_early_search_preserves_an_existing_workspace_and_skips_duplicate_embedding(tmp_path, monkeypatch):
    other, new = tmp_path / 'other', tmp_path / 'project'
    other.mkdir()
    (other / 'existing.md').write_bytes(b'# Existing\n\nThe existing workspace must remain searchable.')
    assert _add(other) == exit_codes.OK
    _new_workspace(new)
    (new / 'same.md').write_bytes((new / 'README.md').read_bytes())
    publish = publication.commit_generation
    previous = []
    embedded = []
    embed = embedders.embed_passages

    def record(passages, *args, **kwargs):
        embedded.extend(p['content'] for p in passages)
        return embed(passages, *args, **kwargs)

    def observe(*args, **kwargs):
        result = publish(*args, **kwargs)
        with closing(connections.open_db_readonly(load_config().index_path, allow_wal=True)) as reader:
            previous.append(reader.execute("SELECT id FROM chunks WHERE source_path='existing.md'").fetchone())
        return result

    monkeypatch.setattr(publication, 'commit_generation', observe)
    monkeypatch.setattr(embedders, 'embed_passages', record)
    assert _add(new) == exit_codes.OK
    with closing(connections.open_db_readonly(load_config().index_path, allow_wal=True)) as reader:
        kept = reader.execute("SELECT id FROM chunks WHERE source_path='existing.md'").fetchone()
        # The next build estimates its cost from the whole add, including work after the switch.
        perf = json.loads(metadata.get_meta(reader, INGEST_PERF_META) or '{}')
    assert previous == [kept] and kept
    assert len(embedded) == len(set(embedded)) == 96
    assert perf['last']['embed_n'] == len(embedded)


@pytest.mark.parametrize('changed_input', ['ignore', 'configuration'])
def test_changed_approval_during_embedding_withholds_this_file_and_later_files(
        tmp_path, monkeypatch, capsys, changed_input):
    root = tmp_path / 'project'
    _new_workspace(root)
    run_git(root, 'init', '-q')
    ignore = root / '.gitignore'
    ignore.write_bytes(b'# approved\n')
    embed = embedders.embed_passages
    changed = []

    def edit(passages, *args, **kwargs):
        result = embed(passages, *args, **kwargs)
        if not changed and read_pointer(load_config().index_path) is not None:
            changed.append(True)
            if changed_input == 'ignore':
                ignore.write_bytes(b'guide-*.md\n')
            else:
                sync_authority_with_registry(global_ignore=('guide-*.md',))
        return result

    monkeypatch.setattr(embedders, 'embed_passages', edit)
    assert _add(root) == exit_codes.PARTIAL
    expected = 'ignore' if changed_input == 'ignore' else 'config-revision-advanced'
    assert expected in json.loads(capsys.readouterr().out)['reason']
    visible, pending = _published()
    assert changed and visible == {'README.md'} and len(pending) == 95


def test_failure_after_the_last_file_does_not_deny_already_visible_results(tmp_path, monkeypatch, capsys):
    root = tmp_path / 'project'
    root.mkdir()
    (root / 'README.md').write_bytes(b'# Start here\n\nMigration instructions.')
    (root / 'schedule.md').write_bytes(b'# Later\n\nThe migration schedule.')
    original = crashpoints.crashpoint

    def interrupt(name, *args, **kwargs):
        original(name, *args, **kwargs)
        if name == 'ledger-file-committed' and read_pointer(load_config().index_path) is not None:
            raise OSError('failed after publication')

    monkeypatch.setattr(crashpoints, 'crashpoint', interrupt)
    assert _add(root) == exit_codes.PARTIAL
    failure = json.loads(capsys.readouterr().out)
    assert not failure['complete'] and failure['registered'] and not failure['publication_complete']
    assert 'failed after publication' in failure['reason'] and 'final checks' in failure['error']
    assert _published() == ({'README.md', 'schedule.md'}, set())


def test_add_does_not_reclaim_the_model_while_the_first_search_starts(tmp_path, monkeypatch):
    from daecore.inference import passage_geometry

    root = tmp_path / 'project'
    root.mkdir()
    (root / 'README.md').write_bytes(b'# Start here\n\nMigration instructions.')
    (root / 'schedule.md').write_bytes(b'# Later\n\nThe migration schedule.')
    publish = publication.commit_generation
    with model_free_release_stack():
        stage = passage_geometry.stage_embedder_bundle
        ready = passage_geometry.resolve_staged_embedder_bundle

        def observe(*args, **kwargs):
            result = publish(*args, **kwargs)
            assert stage.called
            stage.reset_mock()
            ready.reset_mock()
            return result

        monkeypatch.setattr(publication, 'commit_generation', observe)
        assert cmd_add(SimpleNamespace(path=str(root), yes=True, json=True)) == exit_codes.OK
        assert ready.called
        stage.assert_not_called()
    assert _published() == ({'README.md', 'schedule.md'}, set())


def test_declared_files_remain_searchable_when_discovery_is_off(tmp_path):
    from daecore.paths import home
    from daecore.workspace.filesystem import root_identity
    from daecore.workspace.registry import Registry, WorkspaceEntry
    from tests._authority_fixtures import docs_source_stanza, write_authority
    from tests._helpers.workspace_registry import save_registry

    root = tmp_path / 'declared'
    docs = root / 'docs'
    docs.mkdir(parents=True)
    run_git(root, 'init', '-q')
    (docs / '.gitignore').write_bytes(b'*.md\n')
    (docs / 'README.md').write_bytes(b'# Overview\n\nThe first declared document.')
    (docs / 'details.md').write_bytes(b'# Details\n\nThe second declared document.')
    entry = WorkspaceEntry('ws-' + 'a' * 26, 'Declared', str(root), root_identity=root_identity(root))
    save_registry(Registry(workspaces=(entry,)))
    stanza = docs_source_stanza(entry.workspace_id) + f'\n[workspace."{entry.workspace_id}".discovery]\nenabled = false\n'
    write_authority(home(), workspace_ids=(entry.workspace_id,), stanza_bodies={entry.workspace_id: stanza})
    assert _add(root) == exit_codes.OK
    assert _published() == ({'docs/README.md', 'docs/details.md'}, set())


def test_an_ignore_exception_removed_during_embedding_withholds_the_file(tmp_path, monkeypatch):
    root = tmp_path / 'project'
    nested = root / 'docs'
    nested.mkdir(parents=True)
    run_git(root, 'init', '-q')
    (root / 'README.md').write_bytes(b'# Start here\n\nMigration instructions.')
    (root / '.gitignore').write_bytes(b'docs/*.md\n')
    exception = nested / '.gitignore'
    exception.write_bytes(b'!details.md\n')
    (nested / 'details.md').write_bytes(b'# Details\n\nThe now private migration schedule.')
    embed = embedders.embed_passages

    def edit(passages, *args, **kwargs):
        result = embed(passages, *args, **kwargs)
        if read_pointer(load_config().index_path) is not None:
            exception.unlink()
        return result

    monkeypatch.setattr(embedders, 'embed_passages', edit)
    assert _add(root) == exit_codes.PARTIAL
    assert _published() == ({'README.md'}, {'docs/details.md'})


def test_add_refuses_changed_ignore_rules_after_first_publication(tmp_path, monkeypatch, capsys):
    root = tmp_path / 'project'
    _new_workspace(root)
    publish = publication.commit_generation

    def change_rules(*args, **kwargs):
        result = publish(*args, **kwargs)
        (root / '.gitignore').write_bytes(b'guide-0*.md\n')
        return result

    run_git(root, 'init', '-q')
    (root / '.gitignore').write_bytes(b'# initial\n')
    monkeypatch.setattr(publication, 'commit_generation', change_rules)
    assert _add(root) == exit_codes.PARTIAL
    packet = json.loads(capsys.readouterr().out)
    assert not packet['publication_complete'] and 'ignore' in packet['reason']
    visible, pending = _published()
    assert 'README.md' in visible and pending

    # All files are now excluded. The earlier publication must still be
    # reconciled, rather than reporting an empty folder over searchable rows.
    (root / '.gitignore').write_bytes(b'*.md\n')
    monkeypatch.setattr(publication, 'commit_generation', publish)
    assert _add(root) == exit_codes.PARTIAL
    packet = json.loads(capsys.readouterr().out)
    assert not packet['complete'] and not packet['publication_complete']
    assert 'DAECORE_ALLOW_EMPTY_REBUILD' in packet['reason']
    assert _published() == (visible, pending)

    monkeypatch.setenv('DAECORE_ALLOW_EMPTY_REBUILD', '1')
    assert _add(root) == exit_codes.OK
    assert _published() == (set(), set())
