"""The ingestion step over the existing readers: what it stores, confirms, keeps, leaves out and withdraws."""
from __future__ import annotations

import hashlib
import os
import re
from contextlib import closing, contextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from daecore import source_capture
from daecore.config import load_config
from daecore.retrieval import delta, embedders, file_ingest, workspace_resolution
from daecore.retrieval.build import global_build
from daecore.retrieval.build import source as build_source
from daecore.storage.index import (
    chunk_projection,
    connections,
    file_ledger,
    generations,
    vector_encoding,
)
from daecore.workspace.registry import WorkspaceEntry, load_registry, register_workspace
from tests._helpers import extracted_documents

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')

_NOTE = b'# Guide\n\nThis note records a decision and the reason for it, written for a person to read.\n'
_LATER = _NOTE + b'\n## Later\n\nA later section with reasoning of its own, added after the first build.\n'
_VECTOR = np.ones(768, dtype=np.float32)
_NOW = datetime(2026, 11, 24, 12, 0, tzinfo=UTC)
_DOCS = '[[workspace."{id}".sources]]\nname = "docs"\npath = "docs"\nfiles = ["*"]\n'


class _Embedder:
    def embed(self, texts, batch_size=None, parallel=None):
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
        global_build.build_global_index(load_config(repo_root=root), load_registry())


def _served(root: Path, workspace_id: str = 'ws-a'):
    """The workspace's configuration as the watcher resolves it from the published index."""
    config = load_config(repo_root=root)
    served = workspace_resolution.resolve_workspace_config(
        load_registry().get(workspace_id), embedder_model=config.embedder_model,
        manifest_index_path=config.index_path, manifest_only=True)
    return replace(served, index_path=config.index_path, is_global=True)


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
    """Everything the index holds for docs/<name>: passages, overflow parents, document and ledger row."""
    def rows(conn, table: str) -> list[tuple]:
        columns = [row[1] for row in conn.execute(f'PRAGMA table_xinfo({table})') if not row[1].endswith('_at')]
        return sorted(tuple(row) for row in conn.execute(
            f"SELECT {', '.join(columns)} FROM {table} WHERE workspace_id = 'ws-a' AND source_path = ?",
            (f'docs/{name}',)))

    with closing(connections.open_db(db or load_config(repo_root=root).index_path)) as conn:
        row = file_ledger.read_file(conn, 'ws-a', f'docs/{name}')
        return {'chunks': rows(conn, 'chunks'), 'chunk_parents': rows(conn, 'chunk_parents'),
                'documents': rows(conn, 'documents'), 'ledger': row}


def _private_candidate(root: Path) -> Path:
    """A copy of the served index as a candidate generation that is never published."""
    index_path = load_config(repo_root=root).index_path
    target = generations.begin_generation(index_path)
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
    monkeypatch.setattr(delta, 'time', SimpleNamespace(time=moment.timestamp))

    delta.delta_update_for_file(_served(root), path, document_embedder=_Embedder())
    result = _ingest(root, 'guide.md', db=candidate, now=moment)

    served, stepped = _stored(root, 'guide.md'), _stored(root, 'guide.md', db=candidate)
    # The same passages, overflow parents and document from the same bytes, whichever route wrote them.
    assert {table: stepped[table] for table in ('chunks', 'chunk_parents', 'documents')} == {
        table: served[table] for table in ('chunks', 'chunk_parents', 'documents')}
    if change == 'edit':
        assert result.action == 'indexed' and stepped['chunks'] != before['chunks']
        settled = {'verdict_at': None, 'observed_at': None, 'recheck': False}
        assert replace(stepped['ledger'], **settled) == replace(served['ledger'], **settled)
    else:
        assert (result.action, stepped['chunks'], stepped['documents'], stepped['ledger']) == (
            'withdrawn', [], [], None)
        assert served['ledger'] is None


@pytest.mark.parametrize(('content', 'verdict'), [(_NOTE, 'indexed'), (b'   \n\n', 'left_out')], ids=['indexed', 'empty'])
def test_equal_bytes_are_confirmed_without_a_parse(tmp_path, monkeypatch, content, verdict):
    root = _workspaces(tmp_path, **{'ws-a': {'guide.md': content, 'other.md': _NOTE}})['ws-a']
    path = root / 'docs' / 'guide.md'
    # The step records the reader its outcome rests on; the build's own route does not yet.
    _ingest(root, 'guide.md')
    with _locked(path):
        assert _ingest(root, 'guide.md').action == 'attempt'
    before = _stored(root, 'guide.md')
    touched = path.stat().st_mtime_ns + 5_000_000_000
    os.utime(path, ns=(touched, touched))
    monkeypatch.setattr(build_source, 'parse_source_path', mock.Mock(side_effect=AssertionError('parsed')))

    result = _ingest(root, 'guide.md')

    # A new time on the same bytes: the read is noted and the earlier failure cleared; nothing is parsed.
    assert result.action == 'reused'
    assert (result.row.verdict, result.row.attempt_cause, result.row.queued_at) == (verdict, None, None)
    assert result.row.reason == before['ledger'].reason
    assert (result.row.verdict_mtime_ns, result.row.observed_mtime_ns) == (touched, touched)
    assert _stored(root, 'guide.md')['chunks'] == before['chunks']


def test_a_confirmed_refusal_takes_its_new_owner(tmp_path):
    root = _workspaces(tmp_path, **{'ws-a': {'blank.md': b'   \n', 'other.md': _NOTE}})['ws-a']
    original = _ingest(root, 'blank.md').row
    assert (original.verdict, original.lane, original.source_name) == ('left_out', 'declared', 'docs')
    config = _served(root)
    docs = next(source for source in config.sources if source.name == 'docs')
    for owner in ('first', 'replacement'):
        with closing(connections.open_db(config.index_path)) as conn:
            result = file_ingest.ingest_file(config, replace(docs, name=owner), root / 'docs' / 'blank.md', conn=conn,
                                             embed=_embed, now=_NOW)
        row = _stored(root, 'blank.md')['ledger']
        assert (result.action, row.verdict, row.verdict_fingerprint) == ('reused', 'left_out', original.verdict_fingerprint)
        assert (row.lane, row.source_name, row.selected_as) == ('declared', owner, None)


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


def test_two_fresh_decoder_crashes_on_the_same_bytes_leave_a_document_out(tmp_path, monkeypatch):
    from daecore.document_extraction import providers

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
    reused = _ingest(root, 'guide.pdf', now=_NOW + timedelta(hours=3))
    assert calls.read_text().splitlines() == modes
    assert reused.action == 'reused'
    held = _stored(root, 'guide.pdf')['ledger']
    assert (held.verdict, held.reason, held.verdict_reader, held.verdict_fingerprint) == (
        'left_out', 'decoder_crash', left_out.verdict_reader, left_out.verdict_fingerprint)

    reader = providers.decoder_identity('pdf')
    changed_reader = {**reader, 'contract': reader['contract'] + 1}
    monkeypatch.setattr(providers, 'decoder_identity', lambda format: changed_reader)
    assert _ingest(root, 'guide.pdf', now=_NOW + timedelta(hours=4)).action == 'indexed'
    assert calls.read_text().splitlines() == [*modes, 'ok']
    after = _stored(root, 'guide.pdf')
    assert after['chunks'] and after['ledger'].verdict_reader != held.verdict_reader
    assert after['ledger'].verdict_fingerprint == held.verdict_fingerprint


@pytest.mark.parametrize('limit', ['file_limit', 'time_limit', 'memory_limit'])
def test_a_limit_while_projecting_one_file_is_classified_by_its_cause(tmp_path, monkeypatch, limit):
    import hashlib

    from daecore import input_budget

    root = _workspaces(tmp_path, **{'ws-a': {'guide.md': _NOTE}})['ws-a']
    (root / 'docs' / 'guide.md').write_bytes(_LATER)
    error = {'file_limit': input_budget.DocumentLimitExceeded, 'time_limit': input_budget.TimeLimitExceeded,
             'memory_limit': input_budget.MemoryLimitExceeded}[limit]

    def limited(*_args, **_kwargs):
        raise error('docs/guide.md', f'{limit} reached')

    monkeypatch.setattr(file_ingest.file_passages, 'project_file', limited)
    result = _ingest(root, 'guide.md')
    digest = hashlib.sha256(_LATER).hexdigest()
    if limit == 'file_limit':
        # A file over its own ceiling is left out on these bytes; a limit of the moment is tried again.
        assert (result.action, result.row.reason, result.row.verdict_fingerprint) == ('left_out', 'file_limit', digest)
    else:
        assert (result.action, result.row.attempt_cause, result.row.attempt_fingerprint) == ('attempt', limit, digest)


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
    parse = build_source.parse_source_path

    def saved_meanwhile(*args, **kwargs):
        # Saved again after the step read the file and before the reader parses what it read.
        path.write_bytes(later_version)
        return parse(*args, **kwargs)

    monkeypatch.setattr(build_source, 'parse_source_path', saved_meanwhile)
    result = _ingest(root, 'guide.md')

    with closing(connections.open_db(load_config(repo_root=root).index_path)) as conn:
        (recorded_at,), = conn.execute("SELECT recorded_at FROM documents WHERE workspace_id = 'ws-a' "
                                       "AND source_path = 'docs/guide.md'")
    # The passages rest on the bytes the reader hashed, and the document's date on the same read.
    assert (result.action, result.row.stored_fingerprint, result.row.verdict_size) == (
        'indexed', hashlib.sha256(read_version).hexdigest(), len(read_version))
    assert recorded_at.startswith('2026-01-05')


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


def test_a_kept_passage_whose_text_an_edit_changed_is_searchable_by_its_new_text(tmp_path):
    root = _workspaces(tmp_path, **{'ws-a': {'guide.md': _NOTE}})['ws-a']

    def texts() -> dict[str, tuple[str, int | None]]:
        """Each passage of the file: the digest of its exact text, and the vector that text has."""
        with closing(connections.open_db(load_config(repo_root=root).index_path)) as conn:
            return {str(row[0]): (str(row[1]), row[2]) for row in conn.execute(
                'SELECT c.id, c.content_ref, v.rowid FROM chunks c JOIN chunk_search_atoms r ON r.chunk_id = c.id '
                "LEFT JOIN vec_chunks v ON v.rowid = r.atom_id WHERE c.source_path = 'docs/guide.md'")}

    before = texts()
    (root / 'docs' / 'guide.md').write_bytes(_LATER)
    embedded = []

    def counted(chunks: list[dict]) -> dict[str, bytes]:
        embedded.extend(chunk['content'] for chunk in chunks)
        return _embed(chunks)

    config = _served(root)
    source = next(source for source in config.sources if source.name == 'docs')
    with closing(connections.open_db(config.index_path)) as conn:
        result = file_ingest.ingest_file(config, source, root / 'docs' / 'guide.md', conn=conn, embed=counted,
                                         now=_NOW)

    assert result.action == 'indexed'
    after = texts()
    # The added section cuts the file differently: the first passage keeps its identity but not its exact text.
    kept = [chunk_id for chunk_id in before if chunk_id in after and before[chunk_id][0] != after[chunk_id][0]]
    assert kept
    assert all(vector is not None for _text, vector in after.values())
    assert len(embedded) == len(after)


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
