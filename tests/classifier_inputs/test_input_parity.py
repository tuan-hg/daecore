"""Every route hands the facet classifier the same text for the same content."""
from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import pytest

from daecore.classifier_inputs import section_input
from daecore.config import Config, DiscoveryConfig, LiveReindexConfig, SourceConfig
from daecore.inference.roles import classifier as classifier_role
from daecore.inference.roles.classifier import FacetStamps
from daecore.memory.facet_restamp import restamp_records
from daecore.memory.native_import import (
    discover_native_memory_sources,
    import_native_memory_sources,
)
from daecore.memory.store import MemoryStore
from daecore.retrieval import delta, workspace_resolution
from daecore.retrieval.build import global_build
from daecore.retrieval.build.source import group_logical_sections
from daecore.storage.index import connections, model_policy
from daecore.storage.index.payloads import hydrate_text_rows
from daecore.workspace.registry import WorkspaceEntry, load_registry, register_workspace
from tests._authority_fixtures import sync_authority_with_registry
from tests._helpers.classification import FACETS, complete_pending_classification
from tests._helpers.memory_store import store_config
from tests._helpers.native_import import _config, _grant_consent, _wire_home
from tests._helpers.operation_authority import offline_store_operation

_WORKSPACE = 'ws-input-parity'
_GUIDE_PATH = 'docs/guide.md'

# One document covering every grouping rule: a short section, one that overflows
# the passage window into a parent, a record the parser splits into parts, and
# two identical sections under one heading.
_PARAGRAPHS = [f'Paragraph {index} explains one step of the procedure. ' + 'detail ' * 120
               for index in range(16)]
_GUIDE = '\n'.join((
    '---', 'type: decision', 'date: 2026-01-02', '---',
    '# Guide', '',
    '## Short note', '', 'A short note about cache sizes, with ünïcödé text.', '',
    '## Overflow', '', 'The overflow section keeps going well past one passage. ' * 45, '',
    '## Split record', '', '\n\n'.join(_PARAGRAPHS), '',
    '## Repeated', '', 'The same repeated section body, long enough to chunk.', '',
    '## Repeated', '', 'The same repeated section body, long enough to chunk.', '',
))
# Only the record's first part and the short note change, so the edited part is
# stored after the unchanged parts that follow it.
_GUIDE_EDITED = (_GUIDE.replace(_PARAGRAPHS[0], _PARAGRAPHS[0].replace('detail', 'change'))
                 .replace('about cache sizes', 'about queue depths'))


class _Recorder:
    """Answers like the facet classifier and keeps every text it was asked to read."""

    tau_version = 'parity-tau'
    tau = dict.fromkeys(FACETS, 0.5)

    def __init__(self, version: str) -> None:
        self.version = version
        self.inputs: list[str] = []

    def stamp(self) -> FacetStamps:
        return FacetStamps(
            content_types=('decision',),
            posteriors={facet: (0.9 if facet == 'decision' else 0.1) for facet in FACETS},
            classifier_version=self.version,
            tau_version=self.tau_version,
        )

    def classify(self, text: str) -> FacetStamps:
        self.inputs.append(text)
        return self.stamp()

    def classify_batch(self, texts, *, on_progress=None):
        texts = list(texts)
        self.inputs.extend(texts)
        if on_progress is not None:
            on_progress(len(texts), len(texts))
        return [self.stamp() for _ in texts]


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
        sources=(SourceConfig(name='docs', path_glob='docs/**/*.md', parser='auto', recursive=True),),
        live_reindex=LiveReindexConfig(),
        discovery=DiscoveryConfig(cascade=False),
        workspace_id=_WORKSPACE,
    )
    register_workspace(WorkspaceEntry(workspace_id=_WORKSPACE, display_name=_WORKSPACE,
                                      root_path=str(repo), added_at='2026-10-22T00:00:00Z'))
    sync_authority_with_registry()
    return config, document


def _use(monkeypatch, classifier: _Recorder) -> None:
    monkeypatch.setattr(classifier_role, 'load_default', lambda *_args, **_kwargs: classifier)


def _build(config: Config, classifier: _Recorder, monkeypatch) -> None:
    _use(monkeypatch, classifier)
    with mock.patch.object(workspace_resolution, 'resolve_workspace_config', return_value=config):
        global_build.build_global_index(config, load_registry())


def _update(config: Config, document: Path, text: str, classifier: _Recorder, monkeypatch) -> None:
    document.write_bytes(text.replace('\n', '\r\n').encode('utf-8'))
    _use(monkeypatch, classifier)
    assert delta.delta_update_for_file(config, document)['action'] == 'modified'


def _stored_units(config: Config) -> list[dict]:
    """The classified units as the served index stores them, in storage order.

    They are overflow parents and passages that are their own parent; passages
    under a parent inherit its result and are not read.
    """
    conn = connections.open_db(config.index_path)
    try:
        rows = conn.execute(
            "SELECT 'parent' AS kind, id, source_path, section_path, metadata, content_ref "
            'FROM chunk_parents WHERE source_path = ? UNION ALL '
            "SELECT 'passage', id, source_path, section_path, metadata, content_ref FROM chunks "
            'WHERE source_path = ? AND memory_id IS NULL AND id = parent_id',
            (_GUIDE_PATH, _GUIDE_PATH),
        ).fetchall()
        units = hydrate_text_rows(conn, rows)
    finally:
        conn.close()
    for unit in units:
        unit['metadata'] = json.loads(unit['metadata']) if unit['metadata'] else None
    return units


def _inputs(units: list[dict]) -> set[str]:
    return {section_input(group) for group in group_logical_sections(units)}


@pytest.mark.usefixtures('isolated_daecore_home', 'index_and_store_write_authority', 'model_free_release')
def test_a_full_build_and_a_file_update_read_the_same_sections(tmp_path, monkeypatch):
    config, document = _workspace(tmp_path, _GUIDE)
    _build(config, _Recorder('first'), monkeypatch)

    # A different classifier version reuses nothing, so each route reads every section.
    update = _Recorder('second')
    _update(config, document, _GUIDE_EDITED, update, monkeypatch)
    rebuild = _Recorder('third')
    _build(config, rebuild, monkeypatch)

    assert len(set(update.inputs)) >= 5
    assert set(update.inputs) == set(rebuild.inputs)


@pytest.mark.usefixtures('isolated_daecore_home', 'index_and_store_write_authority', 'model_free_release')
def test_stored_rows_rebuild_the_text_the_classifier_read_after_a_later_part_edit(tmp_path, monkeypatch):
    config, document = _workspace(tmp_path, _GUIDE)
    first = _Recorder('first')
    _build(config, first, monkeypatch)
    units = _stored_units(config)
    # The document exercises an overflow parent and a record split into parts.
    assert any(unit['kind'] == 'parent' for unit in units)
    assert sum('(part ' in (unit['section_path'] or '') for unit in units) >= 2
    assert _inputs(units) == set(first.inputs)

    update = _Recorder('second')
    _update(config, document, _GUIDE_EDITED, update, monkeypatch)

    assert _inputs(_stored_units(config)) == set(update.inputs)


@pytest.mark.usefixtures('checked_daecore_home', 'canonical_store_authority')
def test_a_saved_memory_is_read_as_its_stored_body(tmp_path):
    store = MemoryStore(store_config(tmp_path), encryption_key=b'C' * 32)
    try:
        record = store.remember('\ufeffFirst line of the note\r\nsecond line of the note').record
        writer = _Recorder('write')
        complete_pending_classification(store, classifier=writer)
        body = store.get(record.id).content

        restamper = _Recorder('restamp')
        with offline_store_operation('daecore.cli.memory.reclassify.apply'):
            restamp_records(store, [store.get(record.id)], classifier=restamper)
    finally:
        store.close()

    assert writer.inputs == [body]
    assert restamper.inputs == [body]


@pytest.mark.usefixtures('canonical_store_authority')
def test_an_imported_memory_is_read_as_its_stored_body(tmp_path, monkeypatch):
    fake_home = _wire_home(monkeypatch, tmp_path)
    memory_dir = fake_home / '.claude' / 'projects' / '-tmp-project' / 'memory'
    memory_dir.mkdir(parents=True)
    (memory_dir / 'feedback_decimals.md').write_bytes(
        '\ufeffAlways keep exact decimals.\r\nNever round an amount early.\r\n'.encode('utf-8'),
    )
    source = discover_native_memory_sources(fake_home)[0]
    _grant_consent(source)
    config = _config(tmp_path)
    importer = _Recorder('import')

    import_native_memory_sources(config, [source], classifier=importer)

    records = MemoryStore(config).list_records(include_inactive=True)
    assert importer.inputs
    assert importer.inputs == [record.content for record in records]
