import hashlib
from pathlib import Path

import pytest

from daecore.parsers import auto, resolve_source_path, source_text_overrides


def test_frozen_lookup_never_resolves_the_mutable_source_again(tmp_path, monkeypatch):
    source = tmp_path / 'note.html'
    snapshot = tmp_path / 'approved.snapshot'
    raw = b'<p>Approved evidence remains exact.</p>\n'
    snapshot.write_bytes(raw)
    source.write_bytes(b'<p>Unapproved replacement.</p>')
    original = Path.resolve

    def refuse_live_resolve(path, *args, **kwargs):
        if path == source:
            pytest.fail('frozen input resolved its live source')
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'resolve', refuse_live_resolve)
    with source_text_overrides({source: snapshot}):
        outcome = auto.parse_auto_outcome(source, 'docs', {}, tmp_path)
    assert 'Approved evidence remains exact.' in outcome.input_text and 'Unapproved' not in outcome.input_text
    assert outcome.input_content_hash == hashlib.sha256(raw).hexdigest()


def test_missing_frozen_membership_cannot_fall_back_to_live_bytes(tmp_path):
    path = tmp_path / 'note.html'
    path.write_text('<p>Unapproved evidence.</p>', encoding='utf-8')
    with source_text_overrides({}):
        with pytest.raises(OSError, match='absent'):
            resolve_source_path(path)
        outcome = auto.parse_auto_outcome(path, 'docs', {}, tmp_path)
    assert outcome.disposition == 'unreadable' and not outcome.chunks


def test_frontmatter_refuses_paths_outside_the_workspace(tmp_path):
    from types import SimpleNamespace

    from daecore.retrieval.build.source import doc_frontmatter
    from tests.core.test_rooted_file_read import _alias

    root = tmp_path / 'workspace'
    outside = tmp_path / 'outside'
    root.mkdir()
    outside.mkdir()
    note = outside / 'note.md'
    note.write_text('---\ndate: 2020-01-02\n---\nOutside.', encoding='utf-8')
    _alias(root / 'linked', outside)
    config = SimpleNamespace(repo_root=root)
    assert doc_frontmatter(config, 'linked/note.md', {}) == ({}, '')
    assert doc_frontmatter(config, str(note), {}) == ({}, '')


def test_frontmatter_comes_from_the_same_checked_copy_as_the_parser(tmp_path):
    from types import SimpleNamespace

    from daecore.retrieval.build.source import doc_frontmatter

    note = tmp_path / 'note.md'
    note.write_text('---\ndate: 2020-01-02\n---\nLive bytes.', encoding='utf-8')
    captured = tmp_path / 'capture'
    captured.write_text('---\ndate: 2025-03-04\n---\nChecked bytes.', encoding='utf-8')
    config = SimpleNamespace(repo_root=tmp_path)
    with source_text_overrides({note: captured}):
        assert doc_frontmatter(config, 'note.md', {})[0]['date'] == '2025-03-04'
    assert doc_frontmatter(config, 'note.md', {})[0]['date'] == '2020-01-02'


def test_frontmatter_keeps_a_character_bounded_prefix_of_a_large_unicode_file(tmp_path):
    from types import SimpleNamespace

    from daecore.retrieval.build.source import doc_frontmatter

    text = '---\ndate: 2020-01-02\n---\n' + '\U0001f30e' * 20000
    (tmp_path / 'note.md').write_text(text, encoding='utf-8')
    frontmatter, head = doc_frontmatter(SimpleNamespace(repo_root=tmp_path), 'note.md', {})
    assert frontmatter['date'] == '2020-01-02'
    assert head == text[:4096]


@pytest.mark.usefixtures('index_and_store_write_authority', 'model_free_release')
@pytest.mark.parametrize('scope', ['all workspaces', 'one workspace'])
def test_an_edit_undone_during_a_build_never_reaches_the_index(tmp_path, monkeypatch, scope):
    from contextlib import closing

    from daecore.config import load_config
    from daecore.retrieval import file_ingest, rebuild
    from daecore.storage.index import connections, file_ledger
    from daecore.workspace.registry import load_registry
    from tests.indexing.test_file_ingest import _workspaces

    root = _workspaces(tmp_path, **{'ws-a': {'decision.md': b'# Original\n\nFirst version.\n'}})['ws-a']
    config = load_config(repo_root=root)
    note = root / 'docs' / 'decision.md'
    revision = b'# Decision\n\nKeep the checked revision throughout the parse.\n'
    note.write_bytes(revision)
    read = file_ingest.packed_files.read_file
    parsed = []

    def read_during_edit(*args, **kwargs):
        assert kwargs['source_path'] == 'docs/decision.md'
        note.write_bytes(b'# Decision\n\nTransient revision.\n')
        try:
            result = read(*args, **kwargs)
            parsed.append(result.result.document.text)
            return result
        finally:
            note.write_bytes(revision)

    monkeypatch.setattr(file_ingest.packed_files, 'read_file', read_during_edit)
    result = rebuild.rebuild_index(config, load_registry(), workspace_id=None if scope == 'all workspaces' else 'ws-a')
    assert result['generation']
    assert parsed == [revision.decode()]
    with closing(connections.open_db(config.index_path)) as conn:
        row = file_ledger.read_file(conn, 'ws-a', 'docs/decision.md')
    assert row.verdict == 'indexed' and row.stored_fingerprint == hashlib.sha256(revision).hexdigest()
