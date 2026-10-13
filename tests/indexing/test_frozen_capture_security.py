import hashlib
from pathlib import Path

import pytest

from daecore.parsers import auto, resolve_source_path, source_text_overrides


def test_frozen_lookup_never_resolves_the_mutable_source_again(tmp_path, monkeypatch):
    source = tmp_path / 'note.txt'
    snapshot = tmp_path / 'approved.snapshot'
    raw = b'Approved evidence remains exact.\n'
    snapshot.write_bytes(raw)
    source.write_bytes(b'unapproved replacement')
    original = Path.resolve

    def refuse_live_resolve(path, *args, **kwargs):
        if path == source:
            pytest.fail('frozen input resolved its live source')
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'resolve', refuse_live_resolve)
    with source_text_overrides({source: snapshot}):
        outcome = auto.parse_auto_outcome(source, 'docs', {}, tmp_path)
    assert outcome.input_text == raw.decode()
    assert outcome.input_content_hash == hashlib.sha256(raw).hexdigest()


def test_missing_frozen_membership_cannot_fall_back_to_live_bytes(tmp_path):
    path = tmp_path / 'note.txt'
    path.write_text('unapproved evidence', encoding='utf-8')
    with source_text_overrides({}):
        with pytest.raises(OSError, match='absent'):
            resolve_source_path(path)
        outcome = auto.parse_auto_outcome(path, 'docs', {}, tmp_path)
    assert outcome.disposition == 'unreadable' and not outcome.chunks


def test_frontmatter_refuses_outside_alias_and_keeps_frozen_authority(tmp_path):
    from types import SimpleNamespace

    from daecore.retrieval.build.ingest import doc_frontmatter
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
    config.discovery_content_snapshot_store = SimpleNamespace(snapshot_for=lambda *_: note)
    assert doc_frontmatter(config, 'linked/note.md', {})[0]['date'] == '2020-01-02'
    config.discovery_content_snapshot_store = SimpleNamespace(snapshot_for=lambda *_: None)
    assert doc_frontmatter(config, 'linked/note.md', {}) == ({}, '')


def test_frontmatter_keeps_a_character_bounded_prefix_of_a_large_unicode_file(tmp_path):
    from types import SimpleNamespace

    from daecore.retrieval.build.ingest import doc_frontmatter

    text = '---\ndate: 2020-01-02\n---\n' + '\U0001f30e' * 20000
    (tmp_path / 'note.md').write_text(text, encoding='utf-8')
    frontmatter, head = doc_frontmatter(SimpleNamespace(repo_root=tmp_path), 'note.md', {})
    assert frontmatter['date'] == '2020-01-02'
    assert head == text[:4096]
