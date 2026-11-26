"""A file decision and its searchable passages describe the same checked input."""
from __future__ import annotations

from contextlib import closing
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from daecore.config import load_config
from daecore.retrieval import embedders, rebuild
from daecore.storage.index import connections, file_ledger
from daecore.workspace.registry import WorkspaceEntry, load_registry, register_workspace
from tests._helpers import extracted_documents

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')

_NOTE = '# {title}\n\nThis note records a decision and the reason for it, written for a person to read.\n'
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
        rebuild.build_global_index(load_config(repo_root=root), load_registry())


def _served(root: Path):
    return closing(connections.open_db(load_config(repo_root=root).index_path))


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
                     '[workspace."ws-a".discovery]\nenabled = true\n')
    _build(root)
    return root, files


def test_full_and_workspace_builds_bind_files_to_the_bytes_and_passages_they_store(tmp_path):
    root, files = _mixed_workspace(tmp_path)
    with _served(root) as conn:
        _check_files(conn, files)
        rows = file_ledger.read_files(conn, 'ws-a')
    assert {path: (row.lane, row.source_name, row.verdict, row.reason) for path, row in rows.items()} == {
        'docs/declared.md': ('declared', 'docs', 'indexed', 'parsed'),
        'notes/guide.md': ('discovered', None, 'indexed', 'parsed'),
        'notes/blank.md': ('discovered', None, 'left_out', 'empty'),
        'notes/scan.pdf': ('discovered', None, 'left_out', 'unsupported'),
    }

    (root / 'notes' / 'guide.md').write_bytes(files['notes/guide.md'] + b'\n## Later\n\nA later section.\n')
    files['notes/guide.md'] = (root / 'notes' / 'guide.md').read_bytes()
    with mock.patch.object(embedders, 'make_embedder', return_value=_FakeEmbedder()):
        result = rebuild.build_workspace_index(load_config(repo_root=root), load_registry(), 'ws-a')
    assert result.get('scoped') is True
    with _served(root) as conn:
        _check_files(conn, files)


def _update(root: Path, path: Path):
    from dataclasses import replace

    from tests._helpers.watching import apply_file_turn
    return apply_file_turn(replace(load_config(repo_root=root), workspace_id='ws-a'), path)


def _check_files(conn, files):
    from hashlib import sha256
    rows = file_ledger.read_files(conn, 'ws-a')
    assert rows.keys() == files.keys()
    for key, content in files.items():
        row = rows[key]
        passages = list(conn.execute("SELECT id, source, origin FROM chunks WHERE workspace_id='ws-a' "
                                     "AND source_path=? AND memory_id IS NULL", (key,)))
        assert row.verdict_fingerprint == sha256(content).hexdigest()
        if row.verdict == 'indexed':
            assert row.stored_fingerprint == row.verdict_fingerprint
            assert passages and row.passage_count == len({entry[0] for entry in passages})
            assert {(entry[1], entry[2]) for entry in passages} == {(row.stored_source_name or 'discovered', row.stored_lane)}
        else:
            assert not passages and row.passage_count is None


def test_a_declared_files_edit_and_deletion_keep_the_ledger_with_its_passages(tmp_path):
    """The per-file update of a declared file, as the watcher calls it, rewrites and then removes its row."""
    root, files = _mixed_workspace(tmp_path)
    declared = root / 'docs' / 'declared.md'
    declared.write_bytes(files['docs/declared.md'] + b'\n## Later\n\nA later section, in words of its own.\n')
    files['docs/declared.md'] = declared.read_bytes()
    _update(root, declared)
    with _served(root) as conn:
        _check_files(conn, files)
        assert file_ledger.read_files(conn, 'ws-a')['docs/declared.md'].passage_count == conn.execute(
            "SELECT COUNT(DISTINCT id) FROM chunks WHERE source_path = 'docs/declared.md'").fetchone()[0]

    declared.unlink()
    del files['docs/declared.md']
    _update(root, declared)
    with _served(root) as conn:
        _check_files(conn, files)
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
    _update(root, guide)
    info = guide.stat()
    with _served(root) as conn:
        row = file_ledger.read_files(conn, 'ws-a')['notes/guide.md']
    assert (row.verdict_size, row.verdict_mtime_ns, row.verdict_identity) == (info.st_size, hour_ago,
                                                                              file_identity(info))
    assert (row.observed_size, row.observed_mtime_ns, row.observed_locality) == (info.st_size, hour_ago, 'local')
    assert row.verdict_at == row.observed_at and not row.recheck

    # Read moments after it was written: a coarse clock could hide a same-size edit, so the row is marked.
    guide.write_bytes(guide.read_bytes() + b'\nOne more line, written just now.\n')
    _update(root, guide)
    with _served(root) as conn:
        assert file_ledger.read_files(conn, 'ws-a')['notes/guide.md'].recheck


def test_a_document_over_its_size_limit_gets_no_fingerprint(tmp_path, monkeypatch):
    from daecore import input_budget

    root = tmp_path / 'repo-a'
    (root / 'notes').mkdir(parents=True)
    big = extracted_documents.pdf(root / 'notes' / 'big.pdf', ('A page of text. ' * 400,) * 4)
    monkeypatch.setattr(input_budget, 'DOCUMENT_INPUT_BYTES', big.stat().st_size - 1)
    _workspace(root, '[workspace."ws-a".discovery]\nenabled = true\n')
    _build(root)
    with _served(root) as conn:
        row = file_ledger.read_files(conn, 'ws-a')['notes/big.pdf']
    assert row.verdict == 'left_out' and row.reason
    assert row.verdict_fingerprint is None
    assert row.passage_count is None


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
