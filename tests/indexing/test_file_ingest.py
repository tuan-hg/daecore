"""The ingestion step over the existing readers: what it stores, confirms, keeps, leaves out and withdraws."""
from __future__ import annotations

import hashlib
import os
import re
from contextlib import closing, contextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
from daecore_core.sqlcipher import dbapi2

from daecore import source_capture
from daecore.config import load_config
from daecore.inference.failures import AcceleratorError
from daecore.retrieval import embedders, file_ingest, rebuild
from daecore.storage.index import (
    chunk_projection,
    connections,
    document_writers,
    file_ledger,
    pointer,
    vector_encoding,
)
from daecore.storage.index.generations import candidates
from daecore.workspace.registry import WorkspaceEntry, load_registry
from tests._helpers import extracted_documents
from tests._helpers.workspace_registry import register_workspace

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')

_NOTE = b'# Guide\n\nThis note records a decision and the reason for it, written for a person to read.\n'
_LATER = _NOTE + b'\n## Later\n\nA later section with reasoning of its own, added after the first build.\n'
_VECTOR = np.ones(768, dtype=np.float32)
_NOW = datetime(2026, 11, 24, 12, 0, tzinfo=UTC)
_DOCS = '[[workspace."{id}".sources]]\nname = "docs"\npath = "docs"\nfiles = ["*"]\n'


class _Embedder:
    def embed(self, texts, batch_size=None):
        return [_VECTOR for _ in texts]

    def close(self):
        """No native model allocation to release."""


def _workspaces(tmp_path, **files: dict[str, bytes]) -> dict[str, Path]:
    """Workspaces whose declared source takes every file under docs/, built once."""
    from tests._authority_fixtures import sync_authority_with_registry

    roots = {}
    for workspace_id, contents in files.items():
        root = roots[workspace_id] = tmp_path / workspace_id
        (root / 'docs').mkdir(parents=True, exist_ok=True)
        for name, data in contents.items():
            (root / 'docs' / name).write_bytes(data)
        register_workspace(WorkspaceEntry(workspace_id, workspace_id, str(root), added_at='2026-11-24T00:00:00Z'))
    sync_authority_with_registry({workspace_id: _DOCS.format(id=workspace_id) for workspace_id in files})
    _build(next(iter(roots.values())))
    return roots


def _build(root: Path) -> None:
    with mock.patch.object(embedders, 'make_embedder', return_value=_Embedder()):
        rebuild.build_global_index(load_config(repo_root=root), load_registry())


def _served(root: Path, workspace_id: str = 'ws-a'):
    """The workspace's configuration as the watcher resolves it from the published index."""
    config = load_config(repo_root=root)
    from daecore.config import load_authority_document, resolve_workspace_policy
    from daecore.retrieval.build.workspaces import CandidateWorkspace

    entry = load_registry().get(workspace_id)
    return CandidateWorkspace.from_policy(config, entry, resolve_workspace_policy(load_authority_document(), workspace_id)).config


def _embed(chunks: list[dict]) -> dict[str, bytes]:
    return {chunk_projection.resolve_chunk_id(chunk, workspace_id='ws-a'): vector_encoding.pack_embedding(_VECTOR)
            for chunk in chunks}


def _ingest(root: Path, name: str, *, db=None, now=_NOW, **kwargs) -> file_ingest.IngestResult:
    """Run the step for docs/<name> against the served index, or against the index at ``db``."""
    config = _served(root)
    source = next(source for source in config.sources if source.name == 'docs')
    with closing(connections.open_db(db or config.index_path)) as conn:
        return file_ingest.ingest_file(config, source, root / 'docs' / name, conn=conn, embed=_embed, now=now,
                                       **kwargs)


def _stored(root: Path, name: str, *, db=None) -> dict:
    """Everything the index holds for docs/<name>: passages, document and ledger row."""
    def rows(conn, table: str) -> list[tuple]:
        columns = [row[1] for row in conn.execute(f'PRAGMA table_xinfo({table})') if not row[1].endswith('_at')]
        return sorted(tuple(row) for row in conn.execute(
            f"SELECT {', '.join(columns)} FROM {table} WHERE workspace_id = 'ws-a' AND source_path = ?",
            (f'docs/{name}',)))

    with closing(connections.open_db(db or load_config(repo_root=root).index_path)) as conn:
        row = file_ledger.read_file(conn, 'ws-a', f'docs/{name}')
        return {'chunks': rows(conn, 'chunks'), 'documents': rows(conn, 'documents'), 'ledger': row}


@pytest.mark.usefixtures('held_decoder')
def test_unreadable_discovery_withdraws_and_the_reported_operator_line_restores_same_bytes(tmp_path, monkeypatch, capsys):
    import json
    import subprocess
    from argparse import Namespace

    from daecore.cli.commands.sources import cmd_sources
    from daecore.cli.commands.sync import cmd_sync
    from daecore.documents.identity import document_id
    from daecore.memory import native_import
    from daecore.retrieval.build.source_selection import live_sources
    from daecore.status.sources import build_sources_snapshot
    from tests._authority_fixtures import sync_authority_with_registry

    opaque = b'0123456789abcdef\n' * 5
    root = _workspaces(tmp_path, **{'ws-a': {'declared.md': opaque}})['ws-a']
    path = root / 'keep[1].md'
    path.write_bytes(_NOTE)
    other = root / 'keep1.md'
    other.write_bytes(opaque)
    subprocess.run(['git', 'init', '-q', str(root)], check=True)
    (root / '.gitignore').write_text('*.md\n!*.md\n')
    extracted_documents.pdf(root / 'native.pdf', texts=['0123456789abcdef'] * 5)
    _build(root)
    monkeypatch.setattr(native_import, 'discover_native_memory_sources', lambda *args, **kwargs: [])
    monkeypatch.setattr(embedders, 'make_embedder', lambda **kwargs: _Embedder())

    def report():
        result = build_sources_snapshot(workspace='ws-a', include_all=True)
        return {r['source_path']: r for r in result['sources'][0]['decisions']['entries']}

    def pattern(lines):
        stanza = _DOCS.format(id='ws-a') + '[workspace."ws-a".ignore]\npatterns = ' + json.dumps(lines) + '\n'
        sync_authority_with_registry({'ws-a': stanza})
        assert cmd_sync(Namespace(sync_mode='manual')) == 0

    def proof_contains_file():
        proof = live_sources(load_config(repo_root=root), load_registry())
        return any(doc == document_id('ws-a', path.name) for _, doc, *_ in proof.dependency_texts())

    rows = report()
    assert rows[path.name]['state'] == rows['native.pdf']['state'] == rows['docs/declared.md']['state'] == 'indexed'
    assert rows[other.name]['reason'] == 'unreadable_tokens'
    path.write_bytes(opaque)
    assert cmd_sync(Namespace(sync_mode='manual')) == 0
    entry = report()[path.name]
    assert entry['state'] == 'left_out' and entry['reason'] == 'unreadable_tokens'
    assert not entry['needs_attention'] and entry['attempt_cause'] is None and not proof_contains_file()
    config = _served(root)
    with closing(connections.open_db_readonly(config.index_path, allow_wal=True)) as conn:
        for table in ('chunks', 'documents'):
            assert not conn.execute(f'SELECT 1 FROM {table} WHERE source_path=?', (path.name,)).fetchall()
        refused = file_ledger.read_file(conn, 'ws-a', path.name)
        assert json.loads(refused.verdict_reader)['unreadable_rule']
        for exempt in ('docs/declared.md', 'native.pdf'):
            row = file_ledger.read_file(conn, 'ws-a', exempt)
            assert 'unreadable_rule' not in json.loads(row.verdict_reader)
    by_path = build_sources_snapshot(workspace='ws-a', source_path=path.name)
    assert by_path['sources'][0]['decisions']['entries'][0]['fix'] == entry['fix']
    line = entry['fix'][entry['fix'].index('!'):]
    assert line == r'!/keep\[1\].md'
    for selection in ({'path': path.name}, {'all': True}):
        capsys.readouterr()
        assert cmd_sources(Namespace(workspace='ws-a', **selection)) == 0
        shown = capsys.readouterr().out
        assert 'almost entirely unreadable tokens' in shown and line in shown
    pattern([line])
    rows = report()
    assert rows[path.name]['state'] == 'indexed' and rows[other.name]['state'] == 'left_out'
    assert proof_contains_file()
    with closing(connections.open_db_readonly(config.index_path, allow_wal=True)) as conn:
        kept = file_ledger.read_file(conn, 'ws-a', path.name)
        assert kept.verdict_fingerprint == refused.verdict_fingerprint and kept.verdict_reader != refused.verdict_reader
    pattern([])
    assert report()[path.name]['reason'] == 'unreadable_tokens'


def _private_candidate(root: Path) -> Path:
    """A copy of the served index as a candidate generation that is never published."""
    index_path = load_config(repo_root=root).index_path
    target = candidates.begin_generation(index_path)
    with closing(connections.open_db(index_path)) as served, closing(connections.open_db(target)) as copy:
        served.backup(copy)
    return target


@contextmanager
def _locked(path: Path):
    """Every open of ``path`` fails as a file another program holds does."""
    real = source_capture.open_checked_regular

    def refuse(target, *args, **kwargs):
        if Path(target).name == path.name:
            raise PermissionError(13, 'The process cannot access the file', str(target))
        return real(target, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(source_capture, 'open_checked_regular', refuse)
        yield


def _time(text: str) -> datetime:
    return datetime.fromisoformat(text)


@pytest.mark.parametrize('change', ['edit', 'delete'])
def test_the_step_stores_what_the_per_file_update_stores(tmp_path, monkeypatch, change):
    root = _workspaces(tmp_path, **{'ws-a': {'guide.md': _NOTE, 'other.md': _NOTE + b'\nAnother file.\n'}})['ws-a']
    candidate = _private_candidate(root)
    before = _stored(root, 'guide.md')
    path = root / 'docs' / 'guide.md'
    if change == 'edit':
        path.write_bytes(_LATER)
    else:
        path.unlink()
    # A new revision is identified with the moment it was first seen, so both routes see it at one moment.
    moment = datetime.now(UTC)
    from daecore.server.lifecycle import ServingContext

    served_config = _served(root)
    with ServingContext(served_config) as serving:
        serving.file_turns.observe(served_config, path.relative_to(root).as_posix(), embed=_embed, now=moment)
    result = _ingest(root, 'guide.md', db=candidate, now=moment)

    served, stepped = _stored(root, 'guide.md'), _stored(root, 'guide.md', db=candidate)
    # The same passages and document from the same bytes, whichever route wrote them.
    assert {table: stepped[table] for table in ('chunks', 'documents')} == {
        table: served[table] for table in ('chunks', 'documents')}
    if change == 'edit':
        assert result.action == 'indexed' and stepped['chunks'] != before['chunks']
        settled = {'verdict_at': None, 'observed_at': None, 'recheck': False}
        # Accepting a watch hint adds exactly one durable mark before the shared turn.
        assert served['ledger'].mark_count == stepped['ledger'].mark_count + 1
        assert replace(stepped['ledger'], mark_count=served['ledger'].mark_count, **settled) == replace(served['ledger'], **settled)
    else:
        assert (result.action, stepped['chunks'], stepped['documents'], stepped['ledger']) == (
            'withdrawn', [], [], None)
        assert served['ledger'] is None


@pytest.mark.parametrize('persistent', [False, True])
def test_a_declared_file_saved_during_capture_is_retried_once(tmp_path, monkeypatch, persistent):
    from daecore.file_read import FileChangedError

    root = _workspaces(tmp_path, **{'ws-a': {'changing.md': _NOTE, 'stable.md': _NOTE}})['ws-a']
    path = root / 'docs' / 'changing.md'
    stable = _stored(root, 'stable.md')
    old = _stored(root, path.name)
    path.write_bytes(_LATER)
    capture = file_ingest.capture_source
    reads = []

    def changing(target, **kwargs):
        reads.append(target)
        if persistent or len(reads) == 1:
            raise FileChangedError('input changed while it was read')
        return capture(target, **kwargs)

    monkeypatch.setattr(file_ingest, 'capture_source', changing)
    result = _ingest(root, path.name)
    assert reads == [path, path]
    stored = _stored(root, path.name)
    if persistent:
        assert (result.action, stored['ledger'].attempt_cause) == ('attempt', 'input_changed')
        assert stored['chunks'] == old['chunks']
        assert stored['ledger'].stored_fingerprint == old['ledger'].stored_fingerprint
        assert stored['ledger'].next_attempt_at is not None
    else:
        assert result.action == 'indexed' and stored['chunks'] != old['chunks']
        assert stored['ledger'].stored_fingerprint == hashlib.sha256(_LATER).hexdigest()
    assert _stored(root, 'stable.md') == stable


def test_a_marked_over_limit_file_that_disappears_is_withdrawn_without_a_read(tmp_path, monkeypatch, capsys):
    from argparse import Namespace

    from daecore import exit_codes, input_budget
    from daecore.cli.commands.sources import cmd_sources
    from daecore.server.lifecycle import ServingContext

    root = _workspaces(tmp_path, **{'ws-a': {'large.json': b'{"title":"Guide","body":"Evidence."}',
                                             'stable.md': _NOTE}})['ws-a']
    key = 'docs/large.json'
    config = _served(root)
    monkeypatch.setattr(input_budget, 'JSON_MAX_INPUT_BYTES', 8)
    with ServingContext(config) as serving:
        (root / key).write_bytes(b'{"title":"Expanded guide","body":"More evidence."}')
        assert serving.file_turns.observe(config, key, embed=_embed) == 'left_out'
        refusal = _stored(root, 'large.json')['ledger']
        assert refusal.reason == 'file_limit' and 'input byte limit exceeded' in refusal.detail
        for selected in (None, key):
            assert cmd_sources(Namespace(workspace='ws-a', path=selected)) == exit_codes.DRIFT
            assert 'Split the file into smaller files.' in capsys.readouterr().out
        turn = _ingest(root, 'large.json')
        assert (turn.action, turn.cause, turn.row.verdict_fingerprint) == ('left_out', 'file_limit', None)
        serving.file_turns.mark_edit(config, key)
        assert _stored(root, 'large.json')['ledger'].pending == 'read'
        (root / key).unlink()
        with mock.patch.object(file_ingest, 'capture_source', side_effect=AssertionError('read deleted file')):
            assert serving.file_turns.foreground(config, key, embed=_embed) == 'withdrawn'
    assert _stored(root, 'large.json')['ledger'] is None
    assert _stored(root, 'stable.md')['chunks']


@pytest.mark.parametrize(('content', 'verdict'), [(_NOTE, 'indexed'), (b'   \n\n', 'left_out')], ids=['indexed', 'empty'])
def test_equal_bytes_are_confirmed_without_a_parse(tmp_path, monkeypatch, content, verdict):
    root = _workspaces(tmp_path, **{'ws-a': {'guide.md': content, 'other.md': _NOTE}})['ws-a']
    path = root / 'docs' / 'guide.md'
    with _locked(path):
        assert _ingest(root, 'guide.md').action == 'attempt'
    before = _stored(root, 'guide.md')
    touched = path.stat().st_mtime_ns + 5_000_000_000
    os.utime(path, ns=(touched, touched))
    monkeypatch.setattr(file_ingest.packed_files, 'read_file', mock.Mock(side_effect=AssertionError('parsed')))

    result = _ingest(root, 'guide.md')

    # A new time on the same bytes: the read is noted and the earlier failure cleared; nothing is parsed.
    assert result.action == 'reused'
    assert (result.row.verdict, result.row.attempt_cause, result.row.queued_at) == (verdict, None, None)
    assert result.row.reason == before['ledger'].reason
    assert (result.row.verdict_mtime_ns, result.row.observed_mtime_ns) == (touched, touched)
    assert _stored(root, 'guide.md')['chunks'] == before['chunks']


def test_sync_finds_new_bytes_under_a_parser_limit_verdict_with_the_same_stamp(tmp_path, monkeypatch):
    from argparse import Namespace

    from daecore import exit_codes, input_budget
    from daecore.cli.commands.sync import cmd_sync
    from daecore.memory import native_import

    root = _workspaces(tmp_path, **{'ws-a': {'guide.md': _LATER}})['ws-a']
    path = root / 'docs' / 'guide.md'
    refused = b'x' * len(_NOTE)
    path.write_bytes(refused)
    old_time = 1_700_000_000_000_000_000
    os.utime(path, ns=(old_time, old_time))
    # The original fits and is copied. Retaining the parser's private copy exceeds its allocation limit.
    with monkeypatch.context() as limited:
        limited.setattr(input_budget, 'PARSE_ALLOCATION_BYTES', 64)
        turn = _ingest(root, path.name)
    before = _stored(root, path.name)
    assert (turn.action, turn.cause, before['chunks']) == ('left_out', 'file_limit', [])

    path.write_bytes(_NOTE)
    os.utime(path, ns=(old_time, old_time))
    info = path.stat()
    row = before['ledger']
    assert (row.verdict_size, row.verdict_mtime_ns, row.verdict_identity) == (
        info.st_size, info.st_mtime_ns, source_capture.file_identity(info))
    assert not row.recheck
    monkeypatch.setattr(native_import, 'discover_native_memory_sources', lambda *a, **kw: [])
    monkeypatch.setattr(embedders, 'make_embedder', lambda **kw: _Embedder())
    assert cmd_sync(Namespace(sync_mode='manual')) == exit_codes.OK
    after = _stored(root, path.name)
    assert (after['ledger'].verdict, after['ledger'].verdict_fingerprint) == (
        'indexed', hashlib.sha256(_NOTE).hexdigest())
    assert after['chunks']
    assert (row.reason, row.verdict_fingerprint) == ('file_limit', hashlib.sha256(refused).hexdigest())
    assert 'parser allocation limit exceeded' in row.detail


@pytest.mark.parametrize('replace_after_attempt', [True, False])
def test_sync_compares_the_failed_capture_before_its_retry_is_due(tmp_path, monkeypatch, replace_after_attempt):
    from argparse import Namespace

    from daecore import exit_codes
    from daecore.cli.commands.sync import cmd_sync
    from daecore.input_budget import TimeLimitExceeded
    from daecore.memory import native_import

    files = {'seed.md': _LATER} if replace_after_attempt else {'seed.md': _LATER, 'guide.md': _LATER}
    root = _workspaces(tmp_path, **{'ws-a': files})['ws-a']
    path = root / 'docs' / 'guide.md'
    path.write_bytes(_NOTE)
    stamp = path.stat().st_mtime_ns
    with mock.patch.object(file_ingest.packed_files, 'read_file', side_effect=TimeLimitExceeded(path, 'time limit')):
        failed = _ingest(root, path.name, now=datetime.now(UTC))
    assert failed.action == 'attempt'
    if replace_after_attempt:
        path.write_bytes(_NOTE.replace(b'Guide', b'Notes'))
        os.utime(path, ns=(stamp, stamp))
    monkeypatch.setattr(native_import, 'discover_native_memory_sources', lambda *a, **kw: [])
    monkeypatch.setattr(embedders, 'make_embedder', lambda **kw: _Embedder())
    code = cmd_sync(Namespace(sync_mode='manual'))
    row = _stored(root, path.name)['ledger']
    if replace_after_attempt:
        assert code == exit_codes.OK
        assert (row.verdict, row.attempt_cause, row.verdict_fingerprint) == (
            'indexed', None, hashlib.sha256(path.read_bytes()).hexdigest())
    else:
        assert row.attempted_at == failed.row.attempted_at
        assert (row.attempt_count, row.next_attempt_at) == (1, failed.row.next_attempt_at)
        # A later attempt that cannot open the file supplies no newer byte evidence.
        with _locked(path):
            locked = _ingest(root, path.name, now=datetime.now(UTC))
        assert locked.row.attempt_count == 2
        assert cmd_sync(Namespace(sync_mode='manual')) == code
        after = _stored(root, path.name)['ledger']
        assert (after.attempt_fingerprint, after.next_attempt_at) == (
            hashlib.sha256(_NOTE).hexdigest(), locked.row.next_attempt_at)
    assert failed.row.attempt_fingerprint == hashlib.sha256(_NOTE).hexdigest()


def test_a_failed_capture_of_other_bytes_clears_a_same_stamp_refusal(tmp_path):
    from daecore.input_budget import TimeLimitExceeded

    root = _workspaces(tmp_path, **{'ws-a': {'empty.md': b' ' * len(_NOTE), 'seed.md': _LATER}})['ws-a']
    path = root / 'docs' / 'empty.md'
    old = _stored(root, path.name)['ledger']
    assert old.verdict == 'left_out'
    path.write_bytes(_NOTE)
    os.utime(path, ns=(old.verdict_mtime_ns, old.verdict_mtime_ns))
    with mock.patch.object(file_ingest.packed_files, 'read_file', side_effect=TimeLimitExceeded(path, 'time limit')):
        result = _ingest(root, path.name)
    row = _stored(root, path.name)['ledger']
    assert (result.action, row.verdict, row.reason, row.verdict_fingerprint) == ('attempt', None, None, None)
    assert row.attempt_fingerprint == hashlib.sha256(_NOTE).hexdigest()


def test_a_confirmed_refusal_takes_its_new_owner_before_the_walk_supplies_its_selection(tmp_path):
    from tests.indexing.test_sweep import _DISCOVERY, _Workspace

    key = 'notes/blank.md'
    work = _Workspace(tmp_path, {key: b'   \n', 'other.md': _NOTE}, stanza=_DISCOVERY)
    original = work.row(key)
    assert (original.verdict, original.lane, original.source_name) == ('left_out', 'discovered', None)
    # Discovery's reader applies the content rule. The first declaration must
    # reread those bytes; moving between like declarations can confirm them.
    for owner, expected in [('first', 'left_out'), ('replacement', 'reused')]:
        work.declare(_DISCOVERY + f'[[workspace."ws-a".sources]]\nname="{owner}"\npath="notes"\nfiles=["*"]\n')
        with work.connect() as conn:
            result = file_ingest.ingest_file(work.config, work.sources()[owner], work.root / key, conn=conn, embed=_embed)
        row = work.row(key)
        assert (result.action, row.verdict, row.verdict_fingerprint) == (expected, 'left_out', original.verdict_fingerprint)
        assert (row.lane, row.source_name, row.selected_as, row.selectors) == ('declared', owner, None, '[]')
        # Only the policy walk knows which spelling and declarations reached it.
        assert work.apply_policy(_NOW).applied
        row = work.row(key)
        assert (row.source_name, row.selected_as, row.selectors) == (owner, 'blank.md', f'["{owner}"]')


def test_a_locked_file_keeps_its_last_good_passages_and_waits_longer_each_time(tmp_path):
    root = _workspaces(tmp_path, **{'ws-a': {'guide.md': _NOTE}})['ws-a']
    path = root / 'docs' / 'guide.md'
    before = _stored(root, 'guide.md')
    path.write_bytes(_LATER)
    later = _NOW + timedelta(minutes=15)

    with _locked(path):
        first, second = _ingest(root, 'guide.md'), _ingest(root, 'guide.md', now=later)

    # Out of date: the verdict and the passages of the last good read stay while the attempts are recorded.
    assert [(result.action, result.cause, result.row.attempt_count) for result in (first, second)] == [
        ('attempt', 'input_unreadable', 1), ('attempt', 'input_unreadable', 2)]
    assert [_time(first.row.next_attempt_at), _time(second.row.next_attempt_at)] == [
        _NOW + timedelta(minutes=15), later + timedelta(minutes=30)]
    assert second.row.queued_at == first.row.queued_at and _time(first.row.queued_at) == _NOW
    assert second.row.verdict == 'indexed' and _stored(root, 'guide.md')['chunks'] == before['chunks']

    settled = _ingest(root, 'guide.md', now=later + timedelta(minutes=30))
    assert (settled.action, settled.row.attempt_cause, settled.row.queued_at) == ('indexed', None, None)
    assert settled.row.verdict_fingerprint != before['ledger'].verdict_fingerprint


def test_a_background_turn_can_take_the_quick_retry_of_a_watched_edit(tmp_path):
    root = _workspaces(tmp_path, **{'ws-a': {'guide.md': _NOTE}})['ws-a']
    path = root / 'docs' / 'guide.md'
    path.write_bytes(_LATER)
    retry = _NOW + timedelta(seconds=2)
    scheduled = retry + timedelta(minutes=15)
    with _locked(path):
        first = _ingest(root, 'guide.md', watched_edit=True)
        second = _ingest(root, 'guide.md', now=retry)
        third = _ingest(root, 'guide.md', now=scheduled)

    assert [_time(result.row.next_attempt_at) for result in (first, second, third)] == [
        _NOW, scheduled, scheduled + timedelta(minutes=30)]


def test_a_watched_edit_that_fails_unexpectedly_waits_the_full_schedule(tmp_path, monkeypatch):
    # Only a failure of the moment is read again at once; an unexpected error would fail the same way again.
    root = _workspaces(tmp_path, **{'ws-a': {'guide.md': _NOTE}})['ws-a']
    (root / 'docs' / 'guide.md').write_bytes(_LATER)

    def broken(*_args, **_kwargs):
        raise RuntimeError('the passages could not be projected')

    monkeypatch.setattr(file_ingest.packed_files, 'stored_file', broken)
    result = _ingest(root, 'guide.md', watched_edit=True)

    assert (result.action, result.row.attempt_cause) == ('attempt', 'unknown:RuntimeError')
    assert _time(result.row.next_attempt_at) == _NOW + timedelta(minutes=15)


def test_a_left_out_file_that_changes_and_is_then_locked_waits_its_turn(tmp_path):
    root = _workspaces(tmp_path, **{'ws-a': {'blank.md': b'   \n\n   \n', 'guide.md': _NOTE}})['ws-a']
    path = root / 'docs' / 'blank.md'
    assert (_stored(root, 'blank.md')['ledger'].verdict, _stored(root, 'blank.md')['ledger'].reason) == (
        'left_out', 'empty')
    path.write_bytes(_NOTE)

    with _locked(path):
        waiting = _ingest(root, 'blank.md')

    # The verdict described other bytes, so the file reads as not indexed yet, with the attempt's cause.
    assert (waiting.row.verdict, waiting.row.reason, waiting.row.attempt_cause) == (None, None, 'input_unreadable')
    assert (waiting.row.observed_size, _time(waiting.row.queued_at)) == (len(_NOTE), _NOW)
    assert _ingest(root, 'blank.md').row.verdict == 'indexed'


@pytest.mark.usefixtures('held_decoder')
def test_a_run_copies_its_text_files_into_one_file_and_gives_a_document_its_own(tmp_path, monkeypatch):
    from daecore.operation_files.work_area import WorkArea

    root = tmp_path / 'ws-a'
    (root / 'docs').mkdir(parents=True)
    extracted_documents.pdf(root / 'docs' / 'guide.pdf')
    _workspaces(tmp_path, **{'ws-a': {'a.md': _NOTE, 'b.md': _NOTE}})
    extracted_documents.pdf(root / 'docs' / 'guide.pdf', ('The replacement keeps the previous deployment.',))
    for name in ('a.md', 'b.md'):
        (root / 'docs' / name).write_bytes(_LATER + name.encode())
    copies = []
    allocate = WorkArea.allocate

    def allocated(self, kind, **kwargs):
        if kind == 'parser-input':
            copies.append(kind)
        return allocate(self, kind, **kwargs)

    monkeypatch.setattr(WorkArea, 'allocate', allocated)
    with file_ingest.FileRun('ws-a') as run:
        actions = [_ingest(root, name, run=run).action for name in ('a.md', 'guide.pdf', 'b.md')]

    # The decoder reads the document's own copy; the two text files take the run's one copy in turn.
    assert (actions, len(copies)) == (['indexed', 'indexed', 'indexed'], 2)
    assert [_stored(root, name)['ledger'].stored_fingerprint for name in ('a.md', 'b.md')] == [
        hashlib.sha256(_LATER + name.encode()).hexdigest() for name in ('a.md', 'b.md')]


def test_a_file_run_reuses_only_the_verified_model_and_still_checks_each_write(tmp_path):
    from daecore.inference import passage_geometry
    from daecore.storage.index.errors import PassageGeometryMismatchError
    from tests._helpers.chunk_geometry import character_geometry

    root = _workspaces(tmp_path, **{'ws-a': {'a.md': _NOTE, 'b.md': _NOTE}})['ws-a']
    stage = passage_geometry.stage_embedder_bundle
    ready = passage_geometry.resolve_staged_embedder_bundle
    stage.reset_mock()
    ready.reset_mock()
    with file_ingest.FileRun('ws-a') as run:
        assert _ingest(root, 'a.md', run=run).action == 'reused'
        assert _ingest(root, 'b.md', run=run).action == 'reused'
        assert stage.call_count == 1 and ready.call_count == 1

        (root / 'docs' / 'b.md').write_bytes(_LATER)
        with mock.patch.object(passage_geometry, 'passage_geometry_for_config', return_value=character_geometry(limit=512)):
            with pytest.raises(PassageGeometryMismatchError):
                _ingest(root, 'b.md', run=run)
        with (mock.patch.object(passage_geometry, 'resolve_staged_embedder_bundle', return_value=None),
              mock.patch.object(passage_geometry, 'stage_embedder_bundle', side_effect=RuntimeError('missing model')),
              pytest.raises(RuntimeError, match='missing model')):
            _ingest(root, 'b.md', run=run)
        assert _stored(root, 'b.md')['ledger'].stored_fingerprint == hashlib.sha256(_NOTE).hexdigest()
        run.next_pass()
        assert _ingest(root, 'b.md', run=run).action == 'indexed'
        assert stage.call_count == 2


@pytest.mark.parametrize('large', [False, True])
def test_file_payload_batches_commit_before_the_single_index_publication(tmp_path, monkeypatch, large):
    from daecore.storage.index import lexical, payloads
    from daecore.testing import crashpoints

    root = _workspaces(tmp_path, **{'ws-a': {'a.md': _NOTE}})['ws-a']
    config = _served(root)
    path = root / 'docs' / 'added.md'
    path.write_bytes(b''.join(f'## Part {i}\n\n'.encode() + b'Explanation for a migration. ' * 30 + b'\n\n'
                              for i in range(payloads.TEXT_BATCH + 1 if large else 4)))
    events = []
    original = crashpoints.crashpoint

    def observe(name, *args, **kwargs):
        original(name, *args, **kwargs)
        if name == 'search-text-catalog-committed':
            assert not catalog.in_transaction and conn.in_transaction
            events.append('texts durable')

    monkeypatch.setattr(crashpoints, 'crashpoint', observe)
    with closing(connections.open_db(config.index_path)) as conn:
        catalog = conn.payloads.catalog._conn
        assert catalog.execute('PRAGMA synchronous').fetchone()[0] == 2
        catalog.set_trace_callback(lambda sql: events.append('catalog') if sql == 'COMMIT' else None)
        conn.set_trace_callback(lambda sql: events.append('index') if sql == 'COMMIT' else None)
        result = file_ingest.ingest_file(config, config.sources[0], path, conn=conn, embed=_embed, now=_NOW)
        assert result.action == 'indexed'
        if large:
            assert events.count('texts durable') >= 2
            assert events.count('index') == 1 and events[-1] == 'index'
            # Removing many old passages still takes work, even when only one new passage replaces them.
            events.clear()
            path.write_bytes(b'# A short replacement\n\nThis file replaces every earlier part.')
            result = file_ingest.ingest_file(config, config.sources[0], path, conn=conn, embed=_embed, now=_NOW)
            assert result.action == 'indexed'
            assert events[:2] == ['catalog', 'texts durable'] and events.count('catalog') >= 2
            assert events.count('index') == 1 and events[-1] == 'index'
        else:
            assert events == ['catalog', 'texts durable', 'index']
    with closing(connections.open_db_readonly(config.index_path, allow_wal=True)) as reader:
        assert file_ledger.read_file(reader, 'ws-a', 'docs/added.md').verdict == 'indexed'
        payloads.verify_payloads(reader)
        lexical.verify_integrity(reader)


@pytest.mark.parametrize('stop', ['catalog commit', 'after catalog', 'keyword write'])
def test_failed_file_write_retries_on_the_same_writer_without_stale_references(tmp_path, monkeypatch, stop):
    from daecore.storage.index import lexical, payloads
    from daecore.testing import crashpoints

    root = _workspaces(tmp_path, **{'ws-a': {'a.md': _NOTE}})['ws-a']
    before = _stored(root, 'a.md')
    config = _served(root)
    path = root / 'docs' / 'a.md'
    path.write_bytes(b'# Replacement\n\nOnly the replacement should have this particular text.')
    with closing(connections.open_db(config.index_path)) as conn:
        catalog = conn.payloads.catalog._conn
        initial = catalog.execute('SELECT count(*) FROM text_atoms').fetchone()[0]

        def write():
            return file_ingest.ingest_file(config, config.sources[0], path, conn=conn, embed=_embed, now=_NOW)

        def fail(*_args, **_kwargs):
            raise OSError('interrupted document write')

        def interrupt(name):
            if name == 'search-text-catalog-committed':
                fail()

        with monkeypatch.context() as patch:
            if stop == 'catalog commit':
                # A deferred violation reaches the real COMMIT after all INSERTs have succeeded.
                catalog.execute('CREATE TEMP TABLE parent (id INTEGER PRIMARY KEY)')
                catalog.execute('CREATE TEMP TABLE child (id INTEGER REFERENCES parent DEFERRABLE INITIALLY DEFERRED)')
                catalog.execute('CREATE TEMP TRIGGER reject AFTER INSERT ON main.text_atoms BEGIN '
                                'INSERT INTO child VALUES(1); END')
                with pytest.raises(dbapi2.IntegrityError, match='FOREIGN KEY'):
                    write()
                catalog.execute('DROP TRIGGER reject')
            else:
                if stop == 'keyword write':
                    patch.setattr(lexical.Directory, 'write', fail)
                else:
                    patch.setattr(crashpoints, 'crashpoint', interrupt)
                with pytest.raises(OSError, match='interrupted document write'):
                    write()
        assert not catalog.in_transaction and not conn.in_transaction
        assert _stored(root, 'a.md') == before
        # A committed catalog may retain safe extras. Failed catalog transactions must not.
        assert catalog.execute('SELECT count(*) FROM text_atoms').fetchone()[0] == initial + (stop == 'after catalog')
        assert write().action == 'indexed'
    with closing(connections.open_db_readonly(config.index_path, allow_wal=True)) as reader:
        payloads.verify_payloads(reader)
        lexical.verify_integrity(reader)
        assert file_ledger.read_file(reader, 'ws-a', 'docs/a.md').stored_fingerprint == hashlib.sha256(path.read_bytes()).hexdigest()


def test_a_file_stores_its_passage_texts_in_batches_however_many_it_has(tmp_path, monkeypatch):
    from daecore.storage.index.payloads import IndexPayloads

    root = _workspaces(tmp_path, **{'ws-a': {'short.md': _NOTE, 'long.md': _NOTE}})['ws-a']
    batches = []
    prepare = IndexPayloads.prepare_texts

    def counted(self, texts):
        texts = list(texts)
        batches.append(len(texts))
        return prepare(self, texts)

    monkeypatch.setattr(IndexPayloads, 'prepare_texts', counted)

    def batches_to_store(name: str, parts: int) -> list[int]:
        batches.clear()
        (root / 'docs' / name).write_bytes(_NOTE + b''.join(
            b'\n## Part %d\n\nPart %d gives a reason of its own, worded for this part alone. %s\n'
            % (number, number, b'It explains the decision once more. ' * 40) for number in range(parts)))
        result = _ingest(root, name)
        assert result.action == 'indexed'
        return list(batches)

    few, many = batches_to_store('short.md', 3), batches_to_store('long.md', 12)
    # The shared identities of a file's new texts are allocated together, not one transaction per passage.
    assert len(many) == len(few) and sum(many) > sum(few)


@pytest.mark.usefixtures('held_decoder')
def test_two_fresh_decoder_crashes_on_the_same_bytes_leave_a_document_out(tmp_path, monkeypatch):
    from daecore.document_extraction import identity
    from daecore.server.lifecycle import ServingContext

    root = tmp_path / 'ws-a'
    (root / 'docs').mkdir(parents=True)
    extracted_documents.pdf(root / 'docs' / 'guide.pdf')
    _workspaces(tmp_path, **{'ws-a': {}})
    assert _stored(root, 'guide.pdf')['ledger'].verdict == 'indexed'
    extracted_documents.pdf(root / 'docs' / 'guide.pdf', ('The replacement keeps the previous deployment.',))

    results = []
    calls = tmp_path / 'decoder-calls'
    for moment, mode in enumerate(['crash', 'memory', 'crash']):
        extracted_documents.answer_with(monkeypatch, mode, calls=calls)
        results.append(_ingest(root, 'guide.pdf', now=_NOW + timedelta(hours=moment)))

    # A memory limit neither counts as a crash nor clears one; the second fresh crash on the bytes leaves it out.
    assert [(result.action, result.cause) for result in results] == [
        ('attempt', 'decoder_crash'), ('attempt', 'memory_limit'), ('left_out', 'decoder_crash')]
    assert [result.row.attempt_crashes for result in results[:2]] == [1, 1]
    assert results[0].row.verdict == results[1].row.verdict == 'indexed'
    left_out = results[2].row
    assert left_out.verdict_fingerprint == results[0].row.attempt_fingerprint is not None
    assert (left_out.passage_count, left_out.attempt_cause) == (None, None)
    assert _stored(root, 'guide.pdf')['chunks'] == []
    modes = ['crash', 'memory', 'crash']
    assert calls.read_text().splitlines() == modes

    extracted_documents.answer_with(monkeypatch, 'ok', calls=calls)
    key = 'docs/guide.pdf'
    config = _served(root)
    with ServingContext(config) as serving:
        action = serving.file_turns.observe(config, key, embed=_embed)
        assert calls.read_text().splitlines() == modes
        assert action == 'reused'
        held = _stored(root, 'guide.pdf')['ledger']
        assert (held.verdict, held.reason, held.verdict_reader, held.verdict_fingerprint, held.pending) == (
            'left_out', 'decoder_crash', left_out.verdict_reader, left_out.verdict_fingerprint, None)

        reader = identity.package_identity('pdf')
        changed_reader = {**reader, 'contract': reader['contract'] + 1}
        monkeypatch.setattr(identity, 'package_identity', lambda format: changed_reader)
        assert serving.file_turns.observe(config, key, embed=_embed) == 'indexed'
    assert calls.read_text().splitlines() == [*modes, 'ok']
    after = _stored(root, 'guide.pdf')
    assert after['chunks'] and after['ledger'].verdict_reader != held.verdict_reader
    assert after['ledger'].verdict_fingerprint == held.verdict_fingerprint


@pytest.mark.parametrize('limit', ['objects', 'time_limit', 'memory_limit'])
def test_a_limit_while_fitting_one_file_does_not_stop_the_drain(tmp_path, monkeypatch, limit):
    from daecore import input_budget
    from tests.indexing.test_sweep import _T0, _Workspace

    first, next_file = 'docs/a.md', 'docs/b.md'
    work = _Workspace(tmp_path, {first: _NOTE})
    changed = b'# Changed\n\n' + b'A sentence with enough detail to index. ' * 80
    work.write(first, changed)
    work.write(next_file, _NOTE)
    work.sweep(_T0)
    pack = file_ingest.packed_files.pack_text

    def limited(result, **kwargs):
        if kwargs['source_path'] != first:
            return pack(result, **kwargs)
        if limit == 'objects':
            # More objects than the file's parse budget holds.
            input_budget.charge(objects=input_budget.PARSE_OBJECTS + 1)
        error = input_budget.TimeLimitExceeded if limit == 'time_limit' else input_budget.MemoryLimitExceeded
        raise error(first, limit)

    monkeypatch.setattr(file_ingest.packed_files, 'pack_text', limited)
    actions = work.drain(_T0)
    row = work.row(first)
    digest = hashlib.sha256(changed).hexdigest()
    if limit == 'objects':
        assert (actions[first], row.reason, row.verdict_fingerprint) == ('left_out', 'file_limit', digest)
        assert row.passage_count is None and 'object limit' in row.detail
    else:
        assert (actions[first], row.attempt_cause, row.attempt_fingerprint) == ('attempt', limit, digest)
        assert row.passage_count > 0
    assert actions[next_file] == 'indexed' and work.row(next_file).passage_count > 0


@pytest.mark.usefixtures('held_decoder')
def test_a_build_publishes_every_other_file_past_a_locked_file_and_a_crashing_decoder(tmp_path, monkeypatch):
    root = tmp_path / 'ws-a'
    (root / 'docs').mkdir(parents=True)
    extracted_documents.pdf(root / 'docs' / 'guide.pdf')
    _workspaces(tmp_path, **{'ws-a': {'locked.md': _NOTE, 'sibling.md': _NOTE}})
    before = {name: _stored(root, name) for name in ('guide.pdf', 'locked.md')}
    assert all(stored['ledger'].verdict == 'indexed' and stored['chunks'] for stored in before.values())
    extracted_documents.pdf(root / 'docs' / 'guide.pdf', ('The replacement keeps the previous deployment.',))
    for name in ('locked.md', 'sibling.md', 'new.md'):
        (root / 'docs' / name).write_bytes(_LATER)
    extracted_documents.answer_with(monkeypatch, 'crash')

    with _locked(root / 'docs' / 'locked.md'), mock.patch.object(embedders, 'make_embedder', return_value=_Embedder()):
        result = rebuild.build_global_index(load_config(repo_root=root), load_registry())

    assert 'publication_incomplete' not in result
    # Each failed read keeps the passages of its last good read and waits for another attempt.
    for name, cause in (('guide.pdf', 'decoder_crash'), ('locked.md', 'input_unreadable')):
        stored = _stored(root, name)
        assert (stored['ledger'].verdict, stored['ledger'].attempt_cause, stored['ledger'].pending) == (
            'indexed', cause, 'read')
        assert stored['chunks'] == before[name]['chunks']
    for name in ('sibling.md', 'new.md'):
        row = _stored(root, name)['ledger']
        assert (row.verdict, row.verdict_fingerprint, row.pending) == (
            'indexed', hashlib.sha256(_LATER).hexdigest(), None)


@contextmanager
def _original_opens(root: Path):
    """Count each open of a file under the workspace, by its path below it, through every way Python and the
    readers open a file on Windows."""
    import builtins
    import io

    import win32file

    base = os.path.normcase(os.path.abspath(root)) + os.sep
    opened: list[str] = []

    def counted(real):
        def call(path, *args, **kwargs):
            if isinstance(path, (str, bytes, os.PathLike)):
                text = os.path.normcase(os.path.abspath(os.fsdecode(path).removeprefix('\\\\?\\')))
                if text.startswith(base):
                    opened.append(text[len(base):].replace('\\', '/'))
            return real(path, *args, **kwargs)
        return call

    with pytest.MonkeyPatch.context() as patch:
        for owner, name in ((builtins, 'open'), (io, 'open'), (os, 'open'), (win32file, 'CreateFile')):
            patch.setattr(owner, name, counted(getattr(owner, name)))
        yield opened


@pytest.mark.skipif(os.name != 'nt', reason='counts every open through the Windows file API')
@pytest.mark.usefixtures('held_decoder')
def test_the_step_opens_a_file_once_whether_it_reuses_or_reads_it(tmp_path):
    root = tmp_path / 'ws-a'
    (root / 'docs').mkdir(parents=True)
    extracted_documents.pdf(root / 'docs' / 'guide.pdf')
    _workspaces(tmp_path, **{'ws-a': {'notes.md': _NOTE, 'table.csv': b'name,value\nalpha,1\nbeta,2\n'}})
    changes = {'notes.md': lambda path: path.write_bytes(_LATER),
               'table.csv': lambda path: path.write_bytes(path.read_bytes() + b'gamma,3\n'),
               'guide.pdf': lambda path: extracted_documents.pdf(path, ('The replacement keeps the deployment.',))}

    seen = {}
    for name, change in changes.items():
        with _original_opens(root) as unchanged:
            reused = _ingest(root, name)
        change(root / 'docs' / name)
        with _original_opens(root) as changed:
            read = _ingest(root, name, now=_NOW + timedelta(minutes=1))
        seen[name] = (reused.action, unchanged.count(f'docs/{name}'), read.action, changed.count(f'docs/{name}'))

    # The reader, the decoder and the document's dates read the step's one copy, never the file again.
    assert seen == {name: ('reused', 1, 'indexed', 1) for name in changes}


def test_a_file_saved_again_after_its_read_is_stored_as_it_was_read(tmp_path, monkeypatch):
    read_version = b'---\ndate: 2026-01-05\n---\n' + _LATER
    later_version = b'---\ndate: 2020-02-02\n---\n' + _NOTE + b'\n## Meanwhile\n\nSaved while the file was read.\n'
    root = _workspaces(tmp_path, **{'ws-a': {'guide.md': _NOTE}})['ws-a']
    path = root / 'docs' / 'guide.md'
    path.write_bytes(read_version)
    read = file_ingest.packed_files.read_file

    def saved_meanwhile(*args, **kwargs):
        # Saved again after the step read the file and before the reader parses what it read.
        path.write_bytes(later_version)
        return read(*args, **kwargs)

    monkeypatch.setattr(file_ingest.packed_files, 'read_file', saved_meanwhile)
    result = _ingest(root, 'guide.md')

    with closing(connections.open_db(load_config(repo_root=root).index_path)) as conn:
        (recorded_at,), = conn.execute("SELECT recorded_at FROM documents WHERE workspace_id = 'ws-a' "
                                       "AND source_path = 'docs/guide.md'")
    # The passages rest on the bytes the reader hashed, and the document's date on the same read.
    assert (result.action, result.row.stored_fingerprint, result.row.verdict_size) == (
        'indexed', hashlib.sha256(read_version).hexdigest(), len(read_version))
    assert recorded_at.startswith('2026-01-05')


def test_every_passage_stores_its_files_front_matter_timestamp_as_its_utc_instant(tmp_path):
    late = (b'---\ndate: 2026-09-22T23:30:00-07:00\n---\n\n## Anchor\n\nWritten late in the evening west of UTC.\n\n'
            b'## Later\n\nA second section, so the file has more than one passage.\n')
    root = _workspaces(tmp_path, **{'ws-a': {'late.md': late}})['ws-a']

    with closing(connections.open_db(load_config(repo_root=root).index_path)) as conn:
        dates = conn.execute("SELECT corpus_date FROM chunks WHERE memory_id IS NULL AND source_path = 'docs/late.md'"
                             ).fetchall()
    # The written day is the 22nd; the instant falls on the 23rd in UTC, and the build stores that instant.
    assert len(dates) > 1 and {date for (date,) in dates} == {'2026-09-23T06:30:00Z'}


def test_content_not_on_this_device_is_left_out_without_being_opened(tmp_path, monkeypatch):
    root = _workspaces(tmp_path, **{'ws-a': {'guide.md': _NOTE}})['ws-a']
    info = (root / 'docs' / 'guide.md').stat()
    opened = []
    monkeypatch.setattr(file_ingest, 'content_locality', lambda _info: 'nonlocal')
    monkeypatch.setattr(source_capture, 'open_checked_regular', lambda *args, **_kwargs: opened.append(args))

    result = _ingest(root, 'guide.md')

    # Refused before any read: no fingerprint, and the verdict rests on what was observed.
    assert (result.action, result.row.reason, result.row.verdict_fingerprint) == ('left_out', 'not_local', None)
    assert (result.row.verdict_size, result.row.verdict_mtime_ns, result.row.observed_locality) == (
        info.st_size, info.st_mtime_ns, 'nonlocal')
    assert opened == [] and _stored(root, 'guide.md')['chunks'] == []


def test_a_failed_ledger_write_leaves_the_passages_and_the_row_as_they_were(tmp_path, monkeypatch):
    root = _workspaces(tmp_path, **{'ws-a': {'guide.md': _NOTE}})['ws-a']
    before = _stored(root, 'guide.md')
    (root / 'docs' / 'guide.md').write_bytes(_LATER)
    monkeypatch.setattr(file_ledger, 'write_files', mock.Mock(side_effect=RuntimeError('index write failed')))

    with pytest.raises(RuntimeError, match='index write failed'):
        _ingest(root, 'guide.md')

    assert _stored(root, 'guide.md') == before


def test_an_index_that_cannot_be_read_stops_the_step_instead_of_failing_the_file(tmp_path, monkeypatch):
    from daecore_core.sqlcipher import dbapi2

    root = _workspaces(tmp_path, **{'ws-a': {'guide.md': _NOTE}})['ws-a']
    before = _stored(root, 'guide.md')
    (root / 'docs' / 'guide.md').write_bytes(_LATER)

    def unreadable(*_args, **_kwargs):
        raise dbapi2.OperationalError('database disk image is malformed')

    monkeypatch.setattr(file_ingest.CorpusPass, 'for_file', classmethod(unreadable))
    with pytest.raises(dbapi2.OperationalError):
        _ingest(root, 'guide.md')

    # Nothing is recorded against the file: the failure was the index's, not the document's.
    assert _stored(root, 'guide.md') == before


_PLANTED = 'A sentence only the failing file holds.'
_FILE_FAULTS = {'identity': 'unknown:RuntimeError', 'embedding_input': 'embedding_input'}


def _plant(monkeypatch, fault: str):
    """Make the step's work after the read fail on docs/a.md alone, as ``fault`` names; return what the routes embed
    with: a build's embedder and a turn's embedding call."""
    from daecore.inference import failures

    model_failure = {
        'embedding_input': (ValueError('the input tensor has the wrong shape'), failures.INPUT),
        'embedding_capacity': (RuntimeError('CUDA out of memory'), failures.CAPACITY),
    }.get(fault)
    if model_failure is not None:
        error = failures.native_failure(model_failure[0], provider='CPUExecutionProvider', operation='run_session')
        assert error.fault_kind == model_failure[1]

    def model(texts):
        if model_failure is not None and any(_PLANTED in text for text in texts):
            raise error

    if fault == 'identity':
        resolve = chunk_projection.resolve_chunk_id

        def failing(chunk, **kwargs):
            if chunk.get('source_path') == 'docs/a.md':
                raise RuntimeError('a planted error in the step')
            return resolve(chunk, **kwargs)

        monkeypatch.setattr(chunk_projection, 'resolve_chunk_id', failing)
    elif fault in ('index_write', 'index_generation'):
        # Only the passage write fails, so recording an attempt instead would succeed and show.
        write_document = document_writers.write_document
        error = (dbapi2.OperationalError('disk I/O error') if fault == 'index_write'
                 else pointer.GenerationSnapshotChangedError('the generation changed during the write'))

        def failing_write(conn, document, passages):
            if document.source_path == 'docs/a.md':
                raise error
            return write_document(conn, document, passages)

        monkeypatch.setattr(document_writers, 'write_document', failing_write)

    class Embedder(_Embedder):
        def embed(self, texts, batch_size=None):
            model(texts)
            return super().embed(texts, batch_size)

    def embed(chunks):
        model([chunk['content'] for chunk in chunks])
        return _embed(chunks)

    return Embedder(), embed


def _run(route: str, root: Path, embedder, embed) -> None:
    """Bring both changed files in through ``route``: a build, ``daecore sync``'s check and drain, or a turn for each."""
    from daecore.server.lifecycle import ServingContext

    if route == 'build':
        with mock.patch.object(embedders, 'make_embedder', return_value=embedder):
            result = rebuild.build_global_index(load_config(repo_root=root), load_registry())
        assert 'publication_incomplete' not in result
        return
    config = _served(root)
    with ServingContext(config) as serving:
        if route == 'sync':
            assert serving.file_turns.check_workspace(config, trigger='sync').end == 'complete'
            serving.file_turns.drain_ready(config, embed=embed)
        else:
            for key in ('docs/a.md', 'docs/b.md'):
                serving.file_turns.observe(config, key, embed=embed)


@pytest.mark.parametrize('route', ['build', 'sync', 'turn'])
@pytest.mark.parametrize('fault', ['identity', 'embedding_input', 'embedding_capacity', 'index_write',
                                   'index_generation'])
def test_a_failure_after_the_read_is_the_files_only_when_the_file_owns_it(tmp_path, monkeypatch, route, fault):
    root = _workspaces(tmp_path, **{'ws-a': {'a.md': _NOTE, 'b.md': _NOTE}})['ws-a']
    before = _stored(root, 'a.md')
    (root / 'docs' / 'a.md').write_bytes(_LATER + f'\n{_PLANTED}\n'.encode())
    (root / 'docs' / 'b.md').write_bytes(_LATER)
    embedder, embed = _plant(monkeypatch, fault)

    if fault in _FILE_FAULTS:
        _run(route, root, embedder, embed)
        failed, other = _stored(root, 'a.md'), _stored(root, 'b.md')['ledger']
        # The failing file keeps its last good passages and waits the whole schedule; the other file is read.
        assert failed['chunks'] == before['chunks']
        row = failed['ledger']
        assert (row.verdict, row.verdict_fingerprint, row.attempt_cause) == (
            'indexed', before['ledger'].verdict_fingerprint, _FILE_FAULTS[fault])
        assert _time(row.next_attempt_at) - _time(row.attempted_at) == file_ingest.FIRST_RETRY
        assert (other.verdict, other.verdict_fingerprint) == ('indexed', hashlib.sha256(_LATER).hexdigest())
    else:
        expected = {'embedding_capacity': AcceleratorError, 'index_write': dbapi2.OperationalError,
                    'index_generation': pointer.GenerationSnapshotChangedError}[fault]
        with pytest.raises(expected):
            _run(route, root, embedder, embed)
        # A failure of the model or of the index stops the operation and is recorded against no file.
        failed = _stored(root, 'a.md')
        assert failed['chunks'] == before['chunks']
        assert (failed['ledger'].verdict_fingerprint, failed['ledger'].attempt_cause) == (
            before['ledger'].verdict_fingerprint, None)
        assert _stored(root, 'b.md')['ledger'].attempt_cause is None


def test_a_left_out_file_whose_withdrawal_fails_for_its_own_reason_records_an_attempt(tmp_path, monkeypatch):
    root = _workspaces(tmp_path, **{'ws-a': {'guide.md': _NOTE}})['ws-a']
    before = _stored(root, 'guide.md')
    delete_document = document_writers.delete_document

    def failing_withdrawal(conn, workspace_id, source_path):
        if source_path == 'docs/guide.md':
            raise ValueError('a planted error withdrawing the passages')
        return delete_document(conn, workspace_id, source_path)

    monkeypatch.setattr(file_ingest, 'content_locality', lambda _info: 'nonlocal')
    monkeypatch.setattr(document_writers, 'delete_document', failing_withdrawal)
    result = _ingest(root, 'guide.md')

    # Leaving the file out failed for a reason of its own: it keeps its passages and is tried again later.
    assert (result.action, result.cause) == ('attempt', 'unknown:ValueError')
    assert _stored(root, 'guide.md')['chunks'] == before['chunks']


_NAMED = re.compile(r'\b(?:FROM|JOIN|INTO|UPDATE)\s+(\w+)(?:\s+(?:AS\s+)?(\w+))?', re.IGNORECASE)
_CLAUSES = {'on', 'where', 'left', 'inner', 'cross', 'join', 'order', 'group', 'limit', 'set', 'values', 'select',
            'default', 'using'}


def _walks(conn, sql: str) -> list[str]:
    """The tables a statement's plan reads row by row, or across a whole workspace, instead of by key."""
    names = {}
    for table, alias in _NAMED.findall(sql):
        names[table] = table
        if alias and alias.lower() not in _CLAUSES:
            names[alias] = table
    walks = []
    for detail in (row[3] for row in conn.execute('EXPLAIN QUERY PLAN ' + sql)):
        scanned = re.match(r'SCAN (\w+)', detail)
        if scanned and scanned.group(1) != 'CONSTANT':
            walks.append(names.get(scanned.group(1), scanned.group(1)))
        elif detail.startswith('SEARCH') and detail.endswith('(workspace_id=?)'):
            walks.append(names.get(detail.split()[1], detail.split()[1]))
    return walks


def test_one_files_update_finds_every_row_by_key(tmp_path):
    """Replaying one changed file costs the same however large the rest of the index grows."""
    notes = {f'note-{number}.md': _NOTE + f'\nNote {number}.\n'.encode() for number in range(3)}
    roots = _workspaces(tmp_path, **{'ws-a': {'guide.md': _NOTE}, 'ws-b': notes})
    guide = roots['ws-a'] / 'docs' / 'guide.md'
    guide.write_bytes(_LATER)
    config = _served(roots['ws-a'])
    source = next(source for source in config.sources if source.name == 'docs')
    statements = []
    with closing(connections.open_db(config.index_path)) as conn:
        conn.set_trace_callback(statements.append)
        assert file_ingest.ingest_file(config, source, guide, conn=conn, embed=_embed, now=_NOW).action == 'indexed'

    queries = [sql for sql in statements if re.match(r'\s*(SELECT|INSERT|UPDATE|DELETE|WITH|REPLACE)\b', sql, re.I)]
    with closing(connections.open_db(config.index_path)) as conn:
        walks = {(table, ' '.join(sql.split())[:100]) for sql in queries for table in _walks(conn, sql)}
    # Only the schema and the keyword index's queue, which holds just this transaction's changes, are walked.
    assert len(queries) > 50 and {table for table, _sql in walks} <= {'sqlite_master', 'lexical_pending'}, walks


def _passage_texts(root: Path, name: str) -> dict[str, tuple[str, int | None]]:
    """Each passage of docs/<name>: the digest of its exact text, and the vector that text has."""
    with closing(connections.open_db(load_config(repo_root=root).index_path)) as conn:
        return {str(row[0]): (str(row[1]), row[2]) for row in conn.execute(
            'SELECT c.id, c.content_ref, v.rowid FROM chunks c JOIN chunk_search_atoms r ON r.chunk_id = c.id '
            'LEFT JOIN vec_chunks v ON v.rowid = r.atom_id WHERE c.source_path = ?', (f'docs/{name}',))}


def _ingest_counting(root: Path, name: str) -> tuple[file_ingest.IngestResult, list[str]]:
    """Run the step for docs/<name>, returning what it embedded."""
    embedded = []

    def counted(chunks: list[dict]) -> dict[str, bytes]:
        embedded.extend(chunk['content'] for chunk in chunks)
        return _embed(chunks)

    config = _served(root)
    source = next(source for source in config.sources if source.name == 'docs')
    with closing(connections.open_db(config.index_path)) as conn:
        return file_ingest.ingest_file(config, source, root / 'docs' / name, conn=conn, embed=counted,
                                       now=_NOW), embedded


def test_a_packed_passage_keeps_its_identity_only_while_its_exact_text_stays(tmp_path):
    notes = b'## Notes\n\nA note that stays.\n'
    root = _workspaces(tmp_path, **{'ws-a': {'guide.md': _NOTE + b'\n' + notes}})['ws-a']
    before = _passage_texts(root, 'guide.md')
    # A space at the end of one line changes one passage's exact text and no other's.
    (root / 'docs' / 'guide.md').write_bytes(_NOTE + b'\n' + notes.replace(b'stays.', b'stays. '))

    result, embedded = _ingest_counting(root, 'guide.md')

    assert result.action == 'indexed'
    after = _passage_texts(root, 'guide.md')
    kept, replaced = before.keys() & after.keys(), before.keys() - after.keys()
    # The other passage keeps its identifier and text; the changed one takes a new identifier, the only text embedded.
    assert kept and replaced and len(after) == len(before)
    assert all(before[chunk_id][0] == after[chunk_id][0] for chunk_id in kept)
    assert len(embedded) == len(after.keys() - before.keys()) == len(replaced)
    assert all(vector is not None for _text, vector in after.values())


def test_a_passage_whose_exact_text_the_index_holds_is_not_embedded_again(tmp_path):
    root = _workspaces(tmp_path, **{'ws-a': {'guide.md': _NOTE}})['ws-a']
    (root / 'docs' / 'copy.md').write_bytes(_NOTE)
    config = _served(root)
    source = next(source for source in config.sources if source.name == 'docs')
    embedded = []

    def counted(chunks: list[dict]) -> dict[str, bytes]:
        embedded.extend(chunk['content'] for chunk in chunks)
        return _embed(chunks)

    with closing(connections.open_db(config.index_path)) as conn:
        result = file_ingest.ingest_file(config, source, root / 'docs' / 'copy.md', conn=conn, embed=counted,
                                         now=_NOW)

    assert (result.action, embedded) == ('indexed', [])
    assert len(_stored(root, 'copy.md')['chunks']) == len(_stored(root, 'guide.md')['chunks'])


def test_an_edit_that_drops_several_passages_journals_each_of_them(tmp_path):
    from tests._helpers.query_withdrawal import pending_query_withdrawal_ids

    sections = b''.join(b'\n## Part %d\n\nPart %d gives a reason of its own, in words no other part uses.\n'
                        % (number, number) for number in range(1, 8))
    root = _workspaces(tmp_path, **{'ws-a': {'guide.md': _NOTE + sections}})['ws-a']
    before = {row[0] for row in _stored(root, 'guide.md')['chunks']}
    (root / 'docs' / 'guide.md').write_bytes(_NOTE)

    assert _ingest(root, 'guide.md').action == 'indexed'

    withdrawn = before - {row[0] for row in _stored(root, 'guide.md')['chunks']}
    assert len(withdrawn) >= 5
    assert pending_query_withdrawal_ids(_served(root)) == withdrawn


def test_retry_waits_double_up_to_a_day():
    assert [file_ingest.retry_wait(count) for count in (1, 2, 3, 7, 8, 10_000)] == [
        timedelta(minutes=15), timedelta(minutes=30), timedelta(hours=1), timedelta(hours=16), timedelta(days=1),
        timedelta(days=1)]
