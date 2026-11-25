"""Builds write the file ledger with the passages it describes, and the tables it will replace explain it."""
from __future__ import annotations

from contextlib import closing
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from daecore.config import load_config
from daecore.retrieval import embedders
from daecore.retrieval.build import global_build, pipeline, workspace_build
from daecore.storage.index import connections, file_ledger
from daecore.workspace.registry import WorkspaceEntry, load_registry, register_workspace
from tests._helpers import extracted_documents
from tests._helpers.file_ledger_check import assert_ledger_agrees, refusal_without_fingerprint

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')

_NOTE = '# {title}\n\nThis note records a decision and the reason for it, written for a person to read.\n'
# The receipt names an oversized document by its size, so no refusal row takes the receipt's fingerprint.
_REFUSAL = refusal_without_fingerprint('notes/scan.pdf')


class _FakeEmbedder:
    def embed(self, texts, batch_size=None, parallel=None):
        return [np.ones(768, dtype=np.float32) for _ in texts]

    def close(self):
        """No native model allocation to release."""


def _workspace(root: Path, stanza: str) -> None:
    from tests._authority_fixtures import sync_authority_with_registry

    register_workspace(WorkspaceEntry('ws-a', 'repo-a', str(root), added_at='2026-11-24T00:00:00Z'))
    sync_authority_with_registry({'ws-a': stanza})


def _build(root: Path) -> None:
    with mock.patch.object(embedders, 'make_embedder', return_value=_FakeEmbedder()):
        global_build.build_global_index(load_config(repo_root=root), load_registry())


def _served(root: Path):
    return closing(connections.open_db(load_config(repo_root=root).index_path))


@pytest.mark.parametrize('candidate', ['fresh', 'copied'])
def test_a_file_earns_its_indexed_verdict_only_with_its_last_window(tmp_path, monkeypatch, candidate):
    root = tmp_path / 'repo-a'
    (root / 'docs').mkdir(parents=True)
    guide = root / 'docs' / 'long.md'
    sections = ''.join(f'\n## Part {n}\n\nPart {n} of the long guide, in words of its own.\n' for n in range(4))
    # One section longer than a passage, so the file stores more passages than its parser produced chunks.
    sections += '\n## Part long\n\n' + ' '.join(f'term{n}' for n in range(2500)) + '\n'
    guide.write_text('# Long guide\n' + sections, encoding='utf-8')
    _workspace(root, '[[workspace."ws-a".sources]]\nname = "docs"\npath = "docs"\nfiles = ["*"]\n')
    if candidate == 'copied':
        # The next build's candidate starts as a copy of this generation, verdict included.
        _build(root)
        guide.write_text('# Long guide\n' + sections + '\n## Part 4\n\nA fifth part, added later.\n', encoding='utf-8')
    monkeypatch.setattr(pipeline, 'ROW_WINDOW_GROUPS', 1)
    real, seen = pipeline.stage_chunk_batch, []

    def staged(conn, chunks, **kwargs):
        result = real(conn, chunks, **kwargs)
        if any(chunk.get('source_path') == 'docs/long.md' for chunk in chunks):
            row = file_ledger.read_files(conn, 'ws-a').get('docs/long.md')
            seen.append(None if row is None else (row.verdict, row.passage_count))
        return result

    monkeypatch.setattr(pipeline, 'stage_chunk_batch', staged)
    _build(root)

    with _served(root) as conn:
        stored = conn.execute("SELECT COUNT(DISTINCT id) FROM chunks WHERE source_path = 'docs/long.md'").fetchone()[0]
        parsed = conn.execute("SELECT chunk_count FROM ingestion_report_entries WHERE entry_kind = 'parser' "
                              "AND source_path = 'docs/long.md'").fetchone()[0]
        assert_ledger_agrees(conn, 'ws-a', file_bytes={'docs/long.md': guide.read_bytes()})
    assert stored > parsed
    # Each window commits on its own; the verdict lands with the last one and never before.
    assert len(seen) > 1 and seen[:-1] == [None] * (len(seen) - 1) and seen[-1] == ('indexed', stored)


def _mixed_workspace(tmp_path) -> tuple[Path, dict[str, bytes]]:
    """A declared file two declarations select, discovered notes, a note of only spaces and a scan without text,
    built once."""
    root = tmp_path / 'repo-a'
    (root / 'docs').mkdir(parents=True)
    (root / 'notes').mkdir()
    files = {
        'docs/declared.md': _NOTE.format(title='declared').encode(),
        'notes/guide.md': _NOTE.format(title='guide').encode(),
        # Only spaces: read, and left out with nothing to index.
        'notes/blank.md': b'   \n\n   \n',
    }
    for path, data in files.items():
        (root / path).write_bytes(data)
    extracted_documents.pdf(root / 'notes' / 'scan.pdf', ('',))
    files['notes/scan.pdf'] = (root / 'notes' / 'scan.pdf').read_bytes()
    # Two declarations select one file; the first in the stanza owns its row.
    _workspace(root, '[[workspace."ws-a".sources]]\nname = "docs"\npath = "docs"\nfiles = ["*"]\n'
                     '[[workspace."ws-a".sources]]\nname = "again"\npath = "docs"\nfiles = ["declared.md"]\n'
                     '[workspace."ws-a".discovery]\ncascade = true\n')
    _build(root)
    return root, files


def test_full_and_workspace_builds_leave_a_ledger_the_report_tables_explain(tmp_path):
    root, files = _mixed_workspace(tmp_path)
    with _served(root) as conn:
        assert_ledger_agrees(conn, 'ws-a', file_bytes=files, intended=_REFUSAL)
        rows = file_ledger.read_files(conn, 'ws-a')
    assert {path: (row.lane, row.source_name, row.verdict, row.reason) for path, row in rows.items()} == {
        'docs/declared.md': ('declared', 'docs', 'indexed', 'parsed'),
        'notes/guide.md': ('discovered', None, 'indexed', 'parsed'),
        'notes/blank.md': ('discovered', None, 'left_out', 'empty'),
        'notes/scan.pdf': ('discovered', None, 'left_out', 'refused'),
    }

    (root / 'notes' / 'guide.md').write_bytes(files['notes/guide.md'] + b'\n## Later\n\nA later section.\n')
    files['notes/guide.md'] = (root / 'notes' / 'guide.md').read_bytes()
    with mock.patch.object(embedders, 'make_embedder', return_value=_FakeEmbedder()):
        result = workspace_build.build_workspace_index(load_config(repo_root=root), load_registry(), 'ws-a')
    assert result.get('scoped') is True
    with _served(root) as conn:
        assert_ledger_agrees(conn, 'ws-a', file_bytes=files, intended=_REFUSAL)


def _update(root: Path, path: Path) -> str:
    """Apply one file's update as the watcher routes it, with the configuration the index published."""
    from dataclasses import replace

    from daecore.retrieval import delta, workspace_resolution
    from daecore.server import watch_routing

    config = load_config(repo_root=root)
    served = workspace_resolution.resolve_workspace_config(
        load_registry().get('ws-a'), embedder_model=config.embedder_model, manifest_index_path=config.index_path,
        manifest_only=True)
    served = replace(served, index_path=config.index_path, is_global=True)
    if watch_routing.corpus_event_route(served, path) == 'discovered':
        result, _updated = delta.delta_update_discovered_file(served, path, document_embedder=_FakeEmbedder())
    else:
        result = delta.delta_update_for_file(served, path, document_embedder=_FakeEmbedder())
    return result['action']


def test_a_declared_files_edit_and_deletion_keep_the_ledger_with_its_passages(tmp_path):
    """The per-file update of a declared file, as the watcher calls it, rewrites and then removes its row."""
    root, files = _mixed_workspace(tmp_path)
    declared = root / 'docs' / 'declared.md'
    declared.write_bytes(files['docs/declared.md'] + b'\n## Later\n\nA later section, in words of its own.\n')
    files['docs/declared.md'] = declared.read_bytes()
    assert _update(root, declared) == 'modified'
    with _served(root) as conn:
        assert_ledger_agrees(conn, 'ws-a', file_bytes=files, intended=_REFUSAL)
        assert file_ledger.read_files(conn, 'ws-a')['docs/declared.md'].passage_count == conn.execute(
            "SELECT COUNT(DISTINCT id) FROM chunks WHERE source_path = 'docs/declared.md'").fetchone()[0]

    declared.unlink()
    del files['docs/declared.md']
    assert _update(root, declared) == 'deleted'
    with _served(root) as conn:
        assert_ledger_agrees(conn, 'ws-a', file_bytes=files, intended=_REFUSAL)
        assert 'docs/declared.md' not in file_ledger.read_files(conn, 'ws-a')


def test_a_per_file_update_records_the_stamp_its_verdict_rests_on(tmp_path):
    import os
    import time

    from daecore.source_capture import file_identity

    root, files = _mixed_workspace(tmp_path)
    guide = root / 'notes' / 'guide.md'
    guide.write_bytes(files['notes/guide.md'] + b'\n## Later\n\nA later section, in words of its own.\n')
    hour_ago = time.time_ns() - 3_600_000_000_000
    os.utime(guide, ns=(hour_ago, hour_ago))
    assert _update(root, guide) == 'modified'
    info = guide.stat()
    with _served(root) as conn:
        row = file_ledger.read_files(conn, 'ws-a')['notes/guide.md']
    assert (row.verdict_size, row.verdict_mtime_ns, row.verdict_identity) == (info.st_size, hour_ago,
                                                                              file_identity(info))
    assert (row.observed_size, row.observed_mtime_ns, row.observed_locality) == (info.st_size, hour_ago, 'local')
    assert row.verdict_at == row.observed_at and not row.recheck

    # Read moments after it was written: a coarse clock could hide a same-size edit, so the row is marked.
    guide.write_bytes(guide.read_bytes() + b'\nOne more line, written just now.\n')
    assert _update(root, guide) == 'modified'
    with _served(root) as conn:
        assert file_ledger.read_files(conn, 'ws-a')['notes/guide.md'].recheck


def test_a_document_over_its_size_limit_gets_no_fingerprint(tmp_path, monkeypatch):
    import hashlib

    from daecore import input_budget

    root = tmp_path / 'repo-a'
    (root / 'notes').mkdir(parents=True)
    big = extracted_documents.pdf(root / 'notes' / 'big.pdf', ('A page of text. ' * 400,) * 4)
    monkeypatch.setattr(input_budget, 'DOCUMENT_INPUT_BYTES', big.stat().st_size - 1)
    _workspace(root, '[workspace."ws-a".discovery]\ncascade = true\n')
    _build(root)
    with _served(root) as conn:
        receipt = conn.execute("SELECT input_content_sha256 FROM ingestion_report_entries "
                               "WHERE entry_kind = 'admission' AND source_path = 'notes/big.pdf'").fetchone()[0]
        assert_ledger_agrees(conn, 'ws-a', file_bytes={'notes/big.pdf': big.read_bytes()},
                             intended=refusal_without_fingerprint('notes/big.pdf'))
        row = file_ledger.read_files(conn, 'ws-a')['notes/big.pdf']
    # The report keeps a hash of the size, not of the bytes; the ledger keeps nothing rather than that.
    assert receipt != hashlib.sha256(big.read_bytes()).hexdigest()
    assert (row.verdict, row.reason, row.verdict_fingerprint) == ('left_out', 'refused', None)


def test_a_native_documents_reader_names_its_decoder_whether_or_not_the_read_succeeds(tmp_path):
    """A refused read names the reader a successful one does, so a new decoder reads both again."""
    import json

    from daecore.document_extraction import providers

    root = tmp_path / 'repo-a'
    (root / 'docs').mkdir(parents=True)
    extracted_documents.pdf(root / 'docs' / 'guide.pdf')
    extracted_documents.pdf(root / 'docs' / 'scan.pdf', ('',))
    (root / 'docs' / 'guide.md').write_text(_NOTE.format(title='guide'), encoding='utf-8')
    _workspace(root, '[[workspace."ws-a".sources]]\nname = "docs"\npath = "docs"\nfiles = ["*"]\n')
    _build(root)
    with _served(root) as conn:
        rows = file_ledger.read_files(conn, 'ws-a')

    guide, scan, note = rows['docs/guide.pdf'], rows['docs/scan.pdf'], rows['docs/guide.md']
    assert (guide.verdict, scan.verdict, scan.reason) == ('indexed', 'left_out', 'unsupported')
    assert scan.verdict_reader == guide.stored_reader
    decoded = providers.Projection('pdf').finish()['extraction']
    assert json.loads(scan.verdict_reader)['decoder'] == {key: decoded[key] for key in ('class', 'contract', 'provider')}
    assert 'decoder' not in json.loads(note.stored_reader)


def test_a_decoder_package_that_is_not_installed_has_no_version(monkeypatch):
    """Installing the package then changes the decoder's identity, so its documents are read again."""
    from daecore.document_extraction import providers

    providers.decoder_identity.cache_clear()
    monkeypatch.setattr(providers, 'version', mock.Mock(side_effect=providers.PackageNotFoundError))
    try:
        assert providers.decoder_identity('docx')['provider'] == {'python-docx': None, 'lxml': None}
    finally:
        providers.decoder_identity.cache_clear()


_ROWS = 'name,value\nalpha,the first row of the table\nbeta,the second row of the table\n'
# One file two declarations select and cut differently: a row a passage, then two rows a passage.
_TWO_CUTS = ('[[workspace."ws-a".sources]]\nname = "one"\npath = "data"\nfiles = ["rows.csv"]\n'
             '[workspace."ws-a".sources.parser_options]\ncsv_rows_per_chunk = 1\n\n'
             '[[workspace."ws-a".sources]]\nname = "two"\npath = "data"\nfiles = ["*.csv"]\n'
             '[workspace."ws-a".sources.parser_options]\ncsv_rows_per_chunk = 2\n')


def test_a_file_two_declarations_cut_differently_gets_its_row_after_both(tmp_path, monkeypatch):
    """The full build stores both cuts; the row waits for the second and counts all three passages."""
    root = tmp_path / 'repo-a'
    (root / 'data').mkdir(parents=True)
    rows = root / 'data' / 'rows.csv'
    rows.write_text(_ROWS, encoding='utf-8')
    _workspace(root, _TWO_CUTS)
    monkeypatch.setattr(pipeline, 'ROW_WINDOW_GROUPS', 1)
    real, seen = pipeline.stage_chunk_batch, []

    def staged(conn, chunks, **kwargs):
        result = real(conn, chunks, **kwargs)
        row = file_ledger.read_files(conn, 'ws-a').get('data/rows.csv')
        seen.append(None if row is None else (row.source_name, row.verdict, row.passage_count))
        return result

    monkeypatch.setattr(pipeline, 'stage_chunk_batch', staged)
    _build(root)

    with _served(root) as conn:
        assert_ledger_agrees(conn, 'ws-a', file_bytes={'data/rows.csv': rows.read_bytes()})
        sources = dict(conn.execute('SELECT source, COUNT(DISTINCT id) FROM chunks WHERE memory_id IS NULL '
                                    'GROUP BY source'))
    assert sources == {'one': 2, 'two': 1}
    # A window for each passage; the row lands with the second declaration's, never before.
    assert seen == [None, None, ('one', 'indexed', 3)]


def test_a_workspace_build_counts_both_cuts_of_a_file_under_its_first_declaration(tmp_path):
    root = tmp_path / 'repo-a'
    (root / 'data').mkdir(parents=True)
    (root / 'data' / 'notes.csv').write_text('name,value\nfirst,a row that stays\n', encoding='utf-8')
    _workspace(root, _TWO_CUTS)
    # A predecessor without the overlapping file, which a later full build of both cuts would refuse.
    _build(root)
    rows = root / 'data' / 'rows.csv'
    rows.write_text(_ROWS, encoding='utf-8')
    with mock.patch.object(embedders, 'make_embedder', return_value=_FakeEmbedder()):
        result = workspace_build.build_workspace_index(load_config(repo_root=root), load_registry(), 'ws-a')
    assert result.get('scoped') is True
    with _served(root) as conn:
        assert_ledger_agrees(conn, 'ws-a', file_bytes={'data/rows.csv': rows.read_bytes()})
        row = file_ledger.read_files(conn, 'ws-a')['data/rows.csv']
    assert (row.source_name, row.verdict, row.passage_count) == ('one', 'indexed', 3)


def test_a_build_stopped_after_a_files_first_window_resumes_to_a_clean_builds_ledger(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from dataclasses import replace

    from daecore.retrieval.build.vectors import BuildCancelled
    from daecore.storage.index.pointer import generation_path

    root = tmp_path / 'repo-a'
    (root / 'docs').mkdir(parents=True)
    guide = root / 'docs' / 'long.md'
    guide.write_text('# Long guide\n' + ''.join(
        f'\n## Part {n}\n\nPart {n} of the long guide, in words of its own.\n' for n in range(4)), encoding='utf-8')
    _workspace(root, '[[workspace."ws-a".sources]]\nname = "docs"\npath = "docs"\nfiles = ["*"]\n')
    monkeypatch.setattr(pipeline, 'ROW_WINDOW_GROUPS', 1)
    real, committed = pipeline.stage_chunk_batch, []

    def stage_then_note(*args, **kwargs):
        result = real(*args, **kwargs)
        committed.append(True)
        return result

    @contextmanager
    def stop_after_first_window():
        yield lambda: bool(committed)

    with monkeypatch.context() as stopping:
        stopping.setattr(pipeline, 'stage_chunk_batch', stage_then_note)
        stopping.setattr(pipeline, 'defer_first_sigint', stop_after_first_window)
        with pytest.raises(BuildCancelled, match='durable source batch'):
            _build(root)

    config = load_config(repo_root=root)
    with closing(connections.open_db(generation_path(config.index_path, 1))) as conn:
        stored = conn.execute("SELECT COUNT(*) FROM chunks WHERE source_path = 'docs/long.md'").fetchone()[0]
        assert stored >= 1 and file_ledger.read_files(conn, 'ws-a') == {}

    _build(root)
    clean = replace(config, index_path=tmp_path / 'clean' / 'index.db')
    with mock.patch.object(embedders, 'make_embedder', return_value=_FakeEmbedder()):
        global_build.build_global_index(clean, load_registry())
    ledgers = []
    for path in (config.index_path, clean.index_path):
        with closing(connections.open_db(path)) as conn:
            assert_ledger_agrees(conn, 'ws-a', file_bytes={'docs/long.md': guide.read_bytes()})
            ledgers.append((file_ledger.read_files(conn, 'ws-a'), file_ledger.read_workspace(conn, 'ws-a')))
    assert ledgers[0] == ledgers[1] and ledgers[0][0]['docs/long.md'].verdict == 'indexed'


@pytest.mark.parametrize('damage', [
    'the parser and ledger rows of a file', 'the workspace row', 'a refusal reason', 'a refusal fingerprint',
    'parser options',
])
def test_the_check_notices_each_kind_of_damage(tmp_path, damage):
    """The check reads each record it relies on: every change below must make it fail."""
    root, files = _mixed_workspace(tmp_path)
    with _served(root) as conn:
        assert_ledger_agrees(conn, 'ws-a', file_bytes=files, intended=_REFUSAL)
        if damage == 'the parser and ledger rows of a file':
            # Its passages and discovery's record of it stay.
            conn.execute("DELETE FROM ingestion_report_entries WHERE entry_kind = 'parser' "
                         "AND source_path = 'notes/guide.md'")
            file_ledger.delete_file(conn, 'ws-a', 'notes/guide.md')
        elif damage == 'the workspace row':
            conn.execute('DELETE FROM ledger_workspaces')
        elif damage == 'a refusal reason':
            conn.execute("UPDATE ledger_files SET detail = 'another reason' WHERE source_path = 'notes/scan.pdf'")
        elif damage == 'a refusal fingerprint':
            # Another digest where the listed difference says there is none.
            conn.execute("UPDATE ledger_files SET verdict_fingerprint = ? WHERE source_path = 'notes/scan.pdf'",
                         ('e' * 64,))
        else:
            conn.execute("UPDATE ledger_files SET stored_parser_options = '{\"extra\":1}' "
                         "WHERE source_path = 'docs/declared.md'")
        with pytest.raises(AssertionError):
            assert_ledger_agrees(conn, 'ws-a', intended=_REFUSAL)


def test_the_check_needs_a_workspace_row_when_nothing_is_discovered(tmp_path):
    root = tmp_path / 'repo-a'
    (root / 'docs').mkdir(parents=True)
    (root / 'docs' / 'guide.md').write_text(_NOTE.format(title='guide'), encoding='utf-8')
    _workspace(root, '[[workspace."ws-a".sources]]\nname = "docs"\npath = "docs"\nfiles = ["*"]\n')
    _build(root)
    with _served(root) as conn:
        assert_ledger_agrees(conn, 'ws-a')
        conn.execute('DELETE FROM ledger_workspaces')
        with pytest.raises(AssertionError, match='workspace'):
            assert_ledger_agrees(conn, 'ws-a')


def test_rows_only_the_ledger_holds_change_no_answer(tmp_path):
    """Nothing reads the ledger yet: emptying it, or filling it with rows that contradict the report, changes no
    answer from `sources`, sync, watcher routing or the retrieval checks."""
    from daecore.retrieval import freshness, workspace_resolution
    from daecore.retrieval.assurance_provider import inspect_retrieval_generation_full
    from daecore.security.key_material import resolve_master
    from daecore.server import watch_routing
    from daecore.status.sources import build_sources_snapshot
    from daecore.sync.catchup import catch_up_all

    root, files = _mixed_workspace(tmp_path)
    config = load_config(repo_root=root)

    def answers() -> dict:
        served = workspace_resolution.resolve_workspace_config(
            load_registry().get('ws-a'), embedder_model=config.embedder_model,
            manifest_index_path=config.index_path, manifest_only=True)
        asked = []
        catch_up_all(refresh=lambda entry: asked.append(entry) or 0)
        return {
            'sources': [build_sources_snapshot(workspace='repo-a', source_path=path)['sources'] for path in files],
            'routes': [watch_routing.corpus_event_route(served, root / path) for path in files],
            'behind': freshness.files_changed_since_indexed(served).paths,
            'sync asks': asked,
            'inspection': inspect_retrieval_generation_full(config, resolve_master().key),
        }

    before = answers()
    with _served(root) as conn:
        file_ledger.clear_all(conn)
        conn.commit()
    assert answers() == before
    with _served(root) as conn:
        file_ledger.write_files(conn, [file_ledger.LedgerFile(
            'ws-a', path, 'discovered', stored_fingerprint='f' * 64, stored_reader='made up',
            stored_lane='discovered', passage_count=99, verdict='indexed', reason='parsed',
            verdict_fingerprint='f' * 64, verdict_reader='made up') for path in [*files, 'notes/absent.md']])
        conn.commit()
    assert answers() == before
