"""Exact classifier inputs remain bound to their content across every route."""
from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import pytest

from daecore.classifier.inputs import input_digest, section_input
from daecore.config import Config, DiscoveryConfig, LiveReindexConfig, SourceConfig
from daecore.inference.roles import classifier as classifier_role
from daecore.memory.native_import import (
    discover_native_memory_sources,
    import_native_memory_sources,
)
from daecore.memory.store import MemoryStore
from daecore.retrieval import rebuild
from daecore.retrieval.build.source import group_logical_sections
from daecore.storage.index import connections, model_policy
from daecore.storage.index.payloads import hydrate_text_rows
from daecore.workspace.registry import WorkspaceEntry, load_registry, register_workspace
from tests._authority_fixtures import sync_authority_with_registry
from tests._helpers.classification import FakeClassifier, label_owed, use_classifier
from tests._helpers.memory_store import store_config
from tests._helpers.native_import import _config, _grant_consent, _wire_home

_WORKSPACE = 'ws-parity'
_GUIDE_PATH = 'docs/guide.html'

# One document covering every grouping rule: a short section, one that overflows
# the passage window into a parent, a record the parser splits into parts, and
# two sections under the same heading, which the reader numbers apart. A native
# document keeps the parser's groups; a text format is packed, each passage a
# unit of its own.
_PARAGRAPHS = [f'Paragraph {index} explains one step of the procedure. ' + 'detail ' * 120
               for index in range(16)]
_GUIDE = ''.join((
    '<html><body><h1>Guide</h1>',
    '<h2>Short note</h2><p>A short note about cache sizes, with ünïcödé text.</p>',
    '<h2>Overflow</h2><p>', 'The overflow section keeps going well past one passage. ' * 45, '</p>',
    '<h2>Split record</h2>', ''.join(f'<p>{paragraph}</p>' for paragraph in _PARAGRAPHS),
    '<h2>Repeated</h2><p>The same repeated section body, long enough to chunk.</p>',
    '<h2>Repeated</h2><p>The same repeated section body, long enough to chunk.</p>',
    '</body></html>',
))
# Only the record's first part and the short note change, so the edited part is
# stored after the unchanged parts that follow it.
_GUIDE_EDITED = (_GUIDE.replace(_PARAGRAPHS[0], _PARAGRAPHS[0].replace('detail', 'change'))
                 .replace('about cache sizes', 'about queue depths'))


def _workspace(tmp_path: Path, text: str) -> tuple[Config, Path]:
    repo = tmp_path / 'repo'
    document = repo / _GUIDE_PATH
    document.parent.mkdir(parents=True)
    document.write_bytes(text.replace('\n', '\r\n').encode('utf-8'))
    config = Config(
        repo_root=repo,
        config_path=None,
        index_path=repo / 'index.db',
        memory_root=repo / '.daecore' / 'memory',
        embedder_model=model_policy.DEFAULT_EMBED_MODEL,
        reranker_model=model_policy.DEFAULT_RERANKER_MODEL,
        sources=(SourceConfig(name='docs', path='docs', files=('*.html',), parser='auto'),),
        live_reindex=LiveReindexConfig(),
        discovery=DiscoveryConfig(enabled=False),
        workspace_id=_WORKSPACE,
    )
    register_workspace(WorkspaceEntry(workspace_id=_WORKSPACE, display_name=_WORKSPACE,
                                      root_path=str(repo), added_at='2026-10-22T00:00:00Z'))
    sync_authority_with_registry({_WORKSPACE: '[[workspace."ws-parity".sources]]\nname="docs"\npath="docs"\n'
                                              'files=["*.html"]\n[workspace."ws-parity".discovery]\nenabled=false\n'})
    return config, document


def _build(config: Config) -> None:
    rebuild.build_global_index(config, load_registry())


def _update(config: Config, document: Path, text: str) -> None:
    document.write_bytes(text.replace('\n', '\r\n').encode('utf-8'))
    from daecore.retrieval.embedders import BuildEmbedderLease, embed_passages
    from daecore.server.lifecycle import ServingContext

    model = BuildEmbedderLease(model_id=config.embedder_model)
    try:
        with ServingContext(config) as serving:
            action = serving.file_turns.observe(config, _GUIDE_PATH, embed=lambda chunks: embed_passages(chunks, model))
            assert action == 'indexed'
    finally:
        model.release()


def _stored_units(config: Config) -> list[dict]:
    """The classified units as the served index stores them, in storage order.

    They are overflow parents and passages that are their own parent; passages
    under a parent inherit its result and are not read.
    """
    conn = connections.open_db(config.index_path)
    try:
        rows = conn.execute(
            "SELECT 'parent' AS kind, id, source_path, section_path, metadata, content_ref, classifier_input_digest "
            'FROM chunk_parents WHERE source_path = ? UNION ALL '
            "SELECT 'passage', id, source_path, section_path, metadata, content_ref, classifier_input_digest FROM chunks "
            'WHERE source_path = ? AND memory_id IS NULL AND id = parent_id',
            (_GUIDE_PATH, _GUIDE_PATH),
        ).fetchall()
        units = hydrate_text_rows(conn, rows)
    finally:
        conn.close()
    for unit in units:
        unit['metadata'] = json.loads(unit['metadata']) if unit['metadata'] else None
    return units


def _assert_input_digests(config: Config) -> dict[str, bytes]:
    units = _stored_units(config)
    expected = {}
    for group in group_logical_sections(units):
        digest = input_digest(section_input(group))
        for unit in group:
            assert unit['classifier_input_digest'] == digest
            expected[unit['id']] = digest
    conn = connections.open_db(config.index_path)
    try:
        rows = conn.execute(
            'SELECT id, parent_id, classifier_input_digest FROM chunks WHERE memory_id IS NULL',
        ).fetchall()
        assert rows
        for row in rows:
            assert row['classifier_input_digest'] == expected[row['parent_id']]
        return {row['id']: row['classifier_input_digest'] for row in rows}
    finally:
        conn.close()


@pytest.mark.usefixtures('isolated_daecore_home', 'index_and_store_write_authority', 'model_free_release')
def test_full_build_and_partial_record_update_bind_every_row_without_loading_the_classifier(tmp_path):
    config, document = _workspace(tmp_path, _GUIDE)
    with mock.patch.object(classifier_role, 'load_default', side_effect=AssertionError('classifier loaded')) as loader:
        _build(config)
        before = _assert_input_digests(config)
        units = _stored_units(config)
        assert any(unit['kind'] == 'parent' for unit in units)
        assert sum('(part ' in (unit['section_path'] or '') for unit in units) >= 2

        _update(config, document, _GUIDE_EDITED)
        updated = _assert_input_digests(config)
        # An earlier part changed, so surviving rows of its group need a new key.
        assert any(before[key] != updated[key] for key in before.keys() & updated.keys())

        _build(config)
        rebuilt = _assert_input_digests(config)
        assert updated == rebuilt
        loader.assert_not_called()


@pytest.mark.usefixtures('isolated_daecore_home', 'index_and_store_write_authority', 'model_free_release')
def test_the_labeler_reads_each_section_exactly_as_the_build_bound_it(tmp_path, monkeypatch):
    config, document = _workspace(tmp_path, _GUIDE)
    _build(config)
    _update(config, document, _GUIDE_EDITED)
    expected = {section_input(group) for group in group_logical_sections(_stored_units(config))}
    classifier = FakeClassifier()
    use_classifier(monkeypatch, classifier)
    store = MemoryStore(config)
    try:
        labeled = label_owed(store, classifier=classifier, index_path=config.index_path)
    finally:
        store.close()

    # Rebuilt from stored rows after an earlier part changed, each section reads
    # as the build assembled it, so every passage's fingerprint finds its label.
    assert set(classifier.calls) == expected
    assert labeled == len(expected)


@pytest.mark.usefixtures('checked_daecore_home', 'canonical_store_authority')
def test_the_labeler_reads_a_saved_memory_as_its_stored_body(tmp_path, monkeypatch):
    classifier = FakeClassifier()
    use_classifier(monkeypatch, classifier)
    store = MemoryStore(store_config(tmp_path), encryption_key=b'C' * 32)
    try:
        record = store.remember('\ufeffFirst line of the note\r\nsecond line of the note').record
        assert label_owed(store, classifier=classifier) == 1
        body = store.get(record.id).content
    finally:
        store.close()

    assert classifier.calls == [body]


@pytest.mark.usefixtures('canonical_store_authority', 'offline_passage_geometry')
def test_the_labeler_reads_an_imported_memory_as_its_stored_body(tmp_path, monkeypatch):
    fake_home = _wire_home(monkeypatch, tmp_path)
    memory_dir = fake_home / '.claude' / 'projects' / '-tmp-project' / 'memory'
    memory_dir.mkdir(parents=True)
    (memory_dir / 'feedback_decimals.md').write_bytes(
        '\ufeffAlways keep exact decimals.\r\nNever round an amount early.\r\n'.encode('utf-8'),
    )
    source = discover_native_memory_sources(fake_home)[0]
    _grant_consent(source)
    config = _config(tmp_path)
    classifier = FakeClassifier()
    use_classifier(monkeypatch, classifier)

    import_native_memory_sources(config, [source])
    assert classifier.calls == []

    store = MemoryStore(config)
    try:
        label_owed(store, classifier=classifier)
        records = store.list_records(include_inactive=True)
    finally:
        store.close()
    assert classifier.calls
    assert classifier.calls == [record.content for record in records]
