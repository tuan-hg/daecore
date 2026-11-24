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
    config.discovery_content_snapshot_store = SimpleNamespace(snapshot_for=lambda *_: note)
    assert doc_frontmatter(config, 'linked/note.md', {})[0]['date'] == '2020-01-02'
    config.discovery_content_snapshot_store = SimpleNamespace(snapshot_for=lambda *_: None)
    assert doc_frontmatter(config, 'linked/note.md', {}) == ({}, '')


def test_frontmatter_keeps_a_character_bounded_prefix_of_a_large_unicode_file(tmp_path):
    from types import SimpleNamespace

    from daecore.retrieval.build.source import doc_frontmatter

    text = '---\ndate: 2020-01-02\n---\n' + '\U0001f30e' * 20000
    (tmp_path / 'note.md').write_text(text, encoding='utf-8')
    frontmatter, head = doc_frontmatter(SimpleNamespace(repo_root=tmp_path), 'note.md', {})
    assert frontmatter['date'] == '2020-01-02'
    assert head == text[:4096]


_DECISION = b'# Decision\n\nEvery build reads the frozen copy of the file discovery fingerprinted.\n'


@pytest.mark.usefixtures('index_and_store_write_authority', 'model_free_release')
@pytest.mark.parametrize('scope', ['all workspaces', 'one workspace'])
def test_an_edit_undone_while_a_build_resolves_never_reaches_the_index(tmp_path, monkeypatch, scope):
    """A build parses the bytes discovery fingerprinted, never the file read again while its plan is frozen.

    An unfrozen build would copy the edit when it freezes its plan and then find the restored file
    differs from that plan.
    """
    from contextlib import closing

    import numpy as np

    from daecore.config import load_config
    from daecore.retrieval import embedders
    from daecore.retrieval.build import discovery, global_build
    from daecore.retrieval.rebuild import rebuild_index
    from daecore.storage.index import connections
    from daecore.workspace.registry import WorkspaceEntry, load_registry, register_workspace
    from tests._authority_fixtures import sync_authority_with_registry

    class _Embedder:
        def embed(self, texts, **_options):
            return [np.ones(768, dtype=np.float32) for _ in texts]

        def close(self):
            """No native model allocation to release."""

    monkeypatch.setattr(embedders, 'make_embedder', lambda *_args, **_kwargs: _Embedder())
    root = tmp_path / 'repo'
    note = root / 'notes' / 'decision.md'
    note.parent.mkdir(parents=True)
    note.write_bytes(_DECISION)
    register_workspace(WorkspaceEntry(workspace_id='ws-frozen', display_name='Frozen', root_path=str(root),
                                      added_at='2026-10-19T00:00:00Z'))
    sync_authority_with_registry({'ws-frozen': ''})
    config = load_config(repo_root=root)
    global_build.build_global_index(config, load_registry())
    freeze = discovery.freeze_build_source_plan
    frozen = []

    def freeze_while_edited(config):
        frozen.append(config.workspace_id)
        note.write_bytes(b'# Decision\n\nAn edit that was undone before the build finished.\n')
        try:
            return freeze(config)
        finally:
            note.write_bytes(_DECISION)

    monkeypatch.setattr(discovery, 'freeze_build_source_plan', freeze_while_edited)
    if scope == 'all workspaces':
        global_build.build_global_index(config, load_registry())
    else:
        rebuild_index(config, load_registry(), workspace_id='ws-frozen')

    with closing(connections.open_db(config.index_path)) as conn:
        parsed = [tuple(row) for row in conn.execute(
            "SELECT input_content_sha256 FROM ingestion_report_entries "
            "WHERE entry_kind = 'parser' AND source_path = 'notes/decision.md'")]
    assert frozen and parsed == [(hashlib.sha256(_DECISION).hexdigest(),)]
