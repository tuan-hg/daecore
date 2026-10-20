"""Classifier-transition behavior through the daemon coordinator."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from contextlib import closing, contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.cli.commands.memory.reclassify import (
    cmd_reclassify as run_classifier_transition,
)
from daecore.daemon import classifier_transition
from daecore.memory.reclassification import (
    ClassifierTransitionPlan,
)
from daecore.memory.records.contracts import memory_id
from daecore.memory.store import MemoryStore
from tests._helpers.memory_state import set_exact_record_state

pytestmark = pytest.mark.usefixtures('isolated_daemon_endpoint')

FACETS = ("trap", "decision", "constraint", "mechanism", "procedure")


class _Classifier:
    version = "test-classifier-current"
    tau_version = "test-tau-current"

    def classify(self, content):
        return self.classify_batch([content])[0]

    def classify_batch(self, texts, on_progress=None):
        from daecore.inference.roles.classifier import FacetStamps

        posteriors = {facet: 0.02 for facet in FACETS}
        posteriors["constraint"] = 0.91
        results = [
            FacetStamps(
                content_types=("constraint",),
                posteriors=dict(posteriors),
                classifier_version=self.version,
                tau_version=self.tau_version,
            )
            for _ in texts
        ]
        if on_progress is not None:
            on_progress(len(texts), len(texts))
        return results


def _args(tmp_path: Path, monkeypatch):
    from tests._authority_fixtures import write_authority

    authority_home = tmp_path / "home"
    monkeypatch.setenv("DAECORE_HOME", str(authority_home))
    monkeypatch.setenv("DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK", "1")
    authority_home.mkdir(parents=True)
    write_authority(authority_home)
    return SimpleNamespace(
        dry_run=False,
        json=False,
    )


def _config(args):
    from daecore.config import load_config

    return load_config()


def _seed_unstamped(
    args,
    *,
    label: str,
    declared_type: str = "decision",
    workspace_id: str | None = None,
) -> str:
    from daecore.memory.records.schema import MemoryRecord

    content = f"Record {label} chose Postgres for the ledger."
    record_id = memory_id(content)
    store = MemoryStore(_config(args))
    try:
        set_exact_record_state(store, [MemoryRecord(
            id=record_id,
            content=content,
            content_types=[declared_type],
            declared_types=[declared_type],
            workspace_id=workspace_id,
        )])
    finally:
        store.close()
    return record_id


def _read_record(args, record_id: str):
    store = MemoryStore(_config(args), create=False)
    try:
        return store.get(record_id)
    finally:
        store.close()


def _ensure_empty_store(args) -> None:
    store = MemoryStore(_config(args))
    try:
        store.list_records(include_inactive=True)
    finally:
        store.close()


def _install_classifier(monkeypatch) -> None:
    monkeypatch.setattr(
        "daecore.inference.roles.classifier.load_default",
        lambda *_args, **_kwargs: _Classifier(),
    )


def test_reclassify_replaces_routing_stamp_and_preserves_declared_provenance(
    tmp_path, monkeypatch,
) -> None:
    args = _args(tmp_path, monkeypatch)
    record_id = _seed_unstamped(args, label="unstamped")
    _install_classifier(monkeypatch)

    assert run_classifier_transition(args) == 0
    # A completed transition is no longer owed; the recovery adapter refuses
    # a healthy replay instead of becoming a free-form classifier command.
    assert run_classifier_transition(args) == 1

    record = _read_record(args, record_id)
    assert record.content_types == ["constraint"]
    assert record.content_type == "constraint"
    assert record.declared_types == ["decision"]
    assert record.classifier_version == _Classifier.version
    assert record.facet_posteriors["constraint"] == pytest.approx(0.91)


def test_bare_reclassify_still_updates_global_memory_across_attributions(
    tmp_path, monkeypatch,
) -> None:
    args = _args(tmp_path, monkeypatch)
    record_ids = [
        _seed_unstamped(args, label=label, workspace_id=workspace_id)
        for label, workspace_id in (
            ("local", "ws-local"),
            ("foreign", "ws-foreign"),
            ("unattributed", None),
        )
    ]
    _install_classifier(monkeypatch)

    assert run_classifier_transition(args) == 0

    for record_id in record_ids:
        assert _read_record(args, record_id).classifier_version == _Classifier.version


def test_reclassify_dry_run_mutates_neither_memory_nor_corpus(tmp_path, monkeypatch) -> None:
    args = _args(tmp_path, monkeypatch)
    args.dry_run = True
    record_id = _seed_unstamped(args, label="dry_run")
    chunk_id = _seed_corpus_chunk(
        args,
        source_path="docs/dry-run.md",
        content="Dry-run corpus content.",
    )
    _allow_current_test_workspace_configs(args, monkeypatch)
    monkeypatch.setattr(
        'daecore.held_lock.acquire_held_lock',
        lambda _path: pytest.fail('dry-run acquired the recovery lock'),
    )
    monkeypatch.setattr(
        'daecore.inference.roles.classifier.load_default',
        lambda: pytest.fail('dry-run loaded the classifier'),
    )

    assert run_classifier_transition(args) == 0

    record = _read_record(args, record_id)
    row = _read_chunk(args, chunk_id)
    assert record.classifier_version is None
    assert record.content_types == ["decision"]
    assert row["classifier_version"] is None
    assert row["content_types"] == '["observation"]'


def test_reclassify_refuses_without_classifier_before_mutation(tmp_path, monkeypatch) -> None:
    args = _args(tmp_path, monkeypatch)
    record_id = _seed_unstamped(args, label="no_classifier")
    monkeypatch.setattr(
        "daecore.inference.roles.classifier.load_default",
        lambda *_args, **_kwargs: None,
    )

    assert run_classifier_transition(args) == 1
    assert _read_record(args, record_id).classifier_version is None


def _seed_corpus_chunk(
    args,
    *,
    source_path: str,
    content: str,
    workspace_id: str | None = None,
) -> str:
    import time

    from daecore.config import SourceConfig
    from daecore.retrieval.projection import CorpusProjector
    from daecore.storage.index import chunk_projection, connections, model_policy
    from daecore.storage.index.schema import PROJECTION_IDENTITY_SCHEMA

    config = _config(args)
    workspace_id = workspace_id or "ws-test"
    chunk = {
        "source": "docs",
        "source_path": source_path,
        "section_path": None,
        "content": content,
        "content_type": "observation",
        "content_types": ["observation"],
        "workspace_id": workspace_id,
    }
    CorpusProjector(
        projection_version=PROJECTION_IDENTITY_SCHEMA,
        updated_at="2026-07-22T00:00:00+00:00",
    ).project_source([chunk], SourceConfig(name="docs", path="docs"))
    conn = connections.open_db(config.index_path)
    try:
        chunk_projection.init_schema(conn, embed_dim=model_policy.EMBED_DIM)
        chunk_projection.insert_chunk(
            conn,
            chunk=chunk,
            embedding=[0.0] * model_policy.EMBED_DIM,
            now_epoch=int(time.time()),
        )
        conn.commit()
    finally:
        conn.close()
    return chunk_projection.chunk_id(
        content,
        source_path,
        None,
        workspace_id=workspace_id,
    )


def _allow_current_test_workspace_configs(args, monkeypatch) -> None:
    from dataclasses import replace

    from daecore.config import SourceConfig
    from daecore.workspace.registry import WorkspaceEntry, register_workspace
    from tests._authority_fixtures import sync_authority_with_registry

    config = replace(
        _config(args),
        sources=(SourceConfig(name="docs", path="docs"),),
    )
    workspace_root = config.memory_root.parent / 'workspace'
    workspace_root.mkdir(parents=True, exist_ok=True)
    register_workspace(WorkspaceEntry(
        workspace_id='ws-test',
        display_name='test-workspace',
        root_path=str(workspace_root),
        git_remote=None,
        added_at='2026-08-28T00:00:00Z',
    ))
    sync_authority_with_registry()
    monkeypatch.setattr(
        'daecore.retrieval.workspace_resolution.resolve_workspace_config',
        lambda _entry, **_kwargs: config,
    )


def _read_chunk(args, chunk_id: str):
    from daecore.storage.index import connections

    conn = connections.open_db(_config(args).index_path)
    try:
        row = dict(conn.execute(
            "SELECT chunks.*, chunk_vectors.embedding_ref AS vec_reference "
            "FROM chunks JOIN chunk_vectors ON chunks.rowid = chunk_vectors.rowid "
            "WHERE chunks.id = ?",
            (chunk_id,),
        ).fetchone())
        row['content'] = conn.payloads.read([bytes.fromhex(row['content_ref'])])[0].decode('utf-8')
        row['vec_embedding'] = conn.payloads.read([row.pop('vec_reference')])[0]
        return row
    finally:
        conn.close()


def _vector_bytes(conn):
    rows = conn.execute('SELECT rowid, embedding_ref FROM vec_chunks ORDER BY rowid').fetchall()
    return list(zip((row[0] for row in rows), conn.payloads.read([row[1] for row in rows]), strict=True))


def _index_meta(args, key: str):
    from daecore.storage.index import connections, metadata

    conn = connections.open_db(_config(args).index_path)
    try:
        return metadata.get_meta(conn, key)
    finally:
        conn.close()


def test_global_reclassify_restamps_corpus_without_reembedding_and_anchors_both_sides(
    tmp_path, monkeypatch,
) -> None:
    from daecore.inference.roles.classifier_artifacts import CLASSIFIER_BUNDLE
    from daecore.memory.facet_restamp import read_store_meta
    from daecore.memory.index_projection import project_record
    from daecore.storage.index import connections, generations, model_policy

    args = _args(tmp_path, monkeypatch)
    chunk_id = _seed_corpus_chunk(
        args,
        source_path="docs/choice.md",
        content="The ledger uses Postgres.",
    )
    record_id = _seed_unstamped(args, label="with_corpus")
    conn = connections.open_db(_config(args).index_path)
    try:
        project_record(conn, _read_record(args, record_id), [0.5] * model_policy.EMBED_DIM)
        conn.commit()
        projection_before = tuple(conn.execute('SELECT * FROM chunks WHERE memory_id = ?', (record_id,)).fetchone())
    finally:
        conn.close()
    embedding_before = _read_chunk(args, chunk_id)["vec_embedding"]
    _install_classifier(monkeypatch)
    _allow_current_test_workspace_configs(args, monkeypatch)

    lease_held = False
    real_lease = generations.generation_lease
    real_open = connections.open_db_readonly
    scope_reads = []

    @contextmanager
    def tracked_lease(index_path):
        nonlocal lease_held
        with real_lease(index_path):
            lease_held = True
            try:
                yield
            finally:
                lease_held = False

    def checked_reader(*args, **kwargs):
        connection = real_open(*args, **kwargs)

        class Reader:
            def __getattr__(self, name):
                return getattr(connection, name)

            def execute(self, sql, *parameters):
                if 'WHERE memory_id IS NULL' in sql:
                    assert lease_held, 'corpus scope was read outside the generation lease'
                    scope_reads.append(sql)
                return connection.execute(sql, *parameters)

        return Reader()

    monkeypatch.setattr(generations, 'generation_lease', tracked_lease)
    monkeypatch.setattr(connections, 'open_db_readonly', checked_reader)

    assert run_classifier_transition(args) == 0
    assert len(scope_reads) == 2

    row = _read_chunk(args, chunk_id)
    assert row["content_types"] == '["constraint"]'
    assert row["content_type"] == "constraint"
    # Per-row provenance carries the LIVE classifier's tag...
    assert row["classifier_version"] == _Classifier.version
    assert row["vec_embedding"] == embedding_before
    assert _read_record(args, record_id).classifier_version == _Classifier.version
    conn = connections.open_db_readonly(_config(args).index_path)
    try:
        # Canonical memory restamping creates an outbox obligation. The
        # corpus pass must not also stamp or re-embed its projection row.
        assert tuple(conn.execute('SELECT * FROM chunks WHERE memory_id = ?', (record_id,)).fetchone()) == projection_before
    finally:
        conn.close()
    # ...while the GLOBAL anchors speak the reconcile registry's package
    # vocabulary: `plan_reconciliations` compares them against
    # `CLASSIFIER_BUNDLE.classifier_version`, so anchoring the live tag left
    # a populated store re-planning the transition forever.
    assert _index_meta(args, "classifier_version") == CLASSIFIER_BUNDLE.classifier_version
    store = MemoryStore(_config(args), create=False)
    try:
        assert read_store_meta(store)["classifier_version"] == (
            CLASSIFIER_BUNDLE.classifier_version
        )
    finally:
        store.close()


def test_all_workspace_corpus_restamp_uses_each_workspace_config(tmp_path, monkeypatch) -> None:
    from daecore.workspace.registry import WorkspaceEntry, register_workspace
    from tests._authority_fixtures import sync_authority_with_registry

    args = _args(tmp_path, monkeypatch)
    first_id = _seed_corpus_chunk(
        args,
        source_path="docs/a.md",
        content="First workspace.",
        workspace_id="ws-a",
    )
    second_id = _seed_corpus_chunk(
        args,
        source_path="docs/b.md",
        content="Second workspace.",
        workspace_id="ws-b",
    )
    for workspace_id in ('ws-a', 'ws-b'):
        root = tmp_path / workspace_id
        root.mkdir()
        register_workspace(WorkspaceEntry(workspace_id, workspace_id, str(root)))
    sync_authority_with_registry()
    seen: dict[str, str] = {}
    stamped_ids = set()

    def _capture(workspace_config, group, **_kwargs):
        seen[group[0]["workspace_id"]] = workspace_config.label
        for chunk in group:
            stamped_ids.add(chunk['id'])
            chunk.update(
                content_type="constraint",
                content_types=["constraint"],
                facet_confidence=0.91,
                corpus_date=None,
                facet_posteriors={"constraint": 0.91},
                classifier_version=_Classifier.version,
                tau_version=_Classifier.tau_version,
            )

    monkeypatch.setattr(
        "daecore.retrieval.build.facets.classify_and_stamp_facets",
        _capture,
    )
    configs = {
        "ws-a": SimpleNamespace(label="config-a"),
        "ws-b": SimpleNamespace(label="config-b"),
    }
    monkeypatch.setattr(
        'daecore.retrieval.workspace_resolution.resolve_workspace_config',
        lambda entry, **_kwargs: configs[entry.workspace_id],
    )
    _install_classifier(monkeypatch)
    assert run_classifier_transition(args) == 0

    assert stamped_ids == {first_id, second_id}
    assert seen == {"ws-a": "config-a", "ws-b": "config-b"}


def test_unregistered_corpus_rows_refuse_before_anchor_publication(
    tmp_path, monkeypatch,
) -> None:

    args = _args(tmp_path, monkeypatch)
    _seed_corpus_chunk(
        args,
        source_path='docs/current.md',
        content='Current workspace content.',
        workspace_id='ws-current',
    )
    _seed_corpus_chunk(
        args,
        source_path='docs/orphaned.md',
        content='Stale unregistered workspace content.',
        workspace_id='ws-removed',
    )
    config = _config(args)
    registry = SimpleNamespace(
        workspaces=[SimpleNamespace(workspace_id='ws-current')],
        disabled_workspaces=lambda: [],
    )
    monkeypatch.setattr(
        'daecore.workspace.registry.load_registry',
        lambda: registry,
    )

    with pytest.raises(ValueError, match='unregistered workspace.*ws-removed'):
        classifier_transition.preview_classifier_transition(config, ClassifierTransitionPlan('old', 'new', 'preview'))


def test_populated_corpus_read_failure_is_not_mislabeled_as_empty(
    tmp_path, monkeypatch,
) -> None:
    from daecore.storage.index import connections

    args = _args(tmp_path, monkeypatch)
    _seed_corpus_chunk(
        args,
        source_path='docs/read-failure.md',
        content='A populated index must fail closed on an incomplete read.',
    )
    real_open = connections.open_db_readonly

    def _broken_open(*open_args, **open_kwargs):
        connection = real_open(*open_args, **open_kwargs)

        class _BrokenRead:
            payloads = connection.payloads

            def execute(self, sql, parameters=()):
                if 'FROM chunk_parents' in sql:
                    raise RuntimeError('injected chunk-parent read failure')
                return connection.execute(sql, parameters)

            def close(self):
                connection.close()

        return _BrokenRead()

    monkeypatch.setattr(connections, 'open_db_readonly', _broken_open)

    with pytest.raises(RuntimeError, match='chunk-parent read failure'):
        classifier_transition.preview_classifier_transition(_config(args), ClassifierTransitionPlan('old', 'new', 'preview'))


def test_current_anchor_plus_incomplete_record_is_journaled_stamp_debt(
    tmp_path, monkeypatch,
) -> None:
    from daecore.inference.roles.classifier_artifacts import CLASSIFIER_BUNDLE
    from daecore.memory import reclassification
    from daecore.memory.facet_restamp import write_store_meta

    args = _args(tmp_path, monkeypatch)
    record_id = _seed_unstamped(args, label='current_anchor_stamp_debt')
    store = MemoryStore(_config(args), create=False)
    try:
        from daecore.operations.contract import Initiator
        from daecore.operations.registry import INTERNAL_OPERATION_TYPES
        from daecore.operations.runtime import operation_scope

        with operation_scope(
            INTERNAL_OPERATION_TYPES['canonical-store-mutation'],
            initiator=Initiator.INTERNAL,
        ):
            write_store_meta(
                store,
                'classifier_version',
                CLASSIFIER_BUNDLE.classifier_version,
            )
    finally:
        store.close()

    transition = reclassification.owed_classifier_transition(_config(args))

    assert transition is not None
    assert transition.reason == 'memory_stamp_debt'
    assert transition.current_version == transition.target_version
    assert transition.memory_stamp_debt == 1
    from daecore.reconcile import plan_current

    assert plan_current(_config(args)) == ()
    assert [rule.name for rule in plan_current(_config(args), verify_stamps=True)] == ['classifier']

    _install_classifier(monkeypatch)
    assert run_classifier_transition(args) == 0
    assert _read_record(args, record_id).classifier_version == _Classifier.version
    assert reclassification.owed_classifier_transition(_config(args)) is None


@pytest.mark.parametrize('index_anchor', ['packaged', 'older'])
def test_reclassification_keeps_stamps_the_live_classifier_wrote_and_an_anchored_corpus(
    tmp_path, monkeypatch, index_anchor,
) -> None:
    from daecore.inference.roles.classifier_artifacts import CLASSIFIER_BUNDLE
    from daecore.memory import reclassification
    from daecore.memory.facet_restamp import read_store_meta
    from daecore.memory.records.schema import MemoryRecord
    from daecore.storage.index import chunk_projection, connections, metadata

    args = _args(tmp_path, monkeypatch)
    unstamped_chunk = _seed_corpus_chunk(args, source_path='docs/unstamped.md', content='The ledger uses Postgres.')
    stamped_chunk = _seed_corpus_chunk(args, source_path='docs/stamped.md', content='The queue uses NATS.')
    damaged_chunk = _seed_corpus_chunk(args, source_path='docs/damaged.md', content='The cache uses Redis.')
    contents = {
        'current': 'Record current chose SQLite for the cache.',
        'stale': 'Record stale chose Kafka for events.',
        'unstamped': 'Record unstamped chose Redis for sessions.',
    }
    decision = {facet: 0.9 if facet == 'decision' else 0.02 for facet in FACETS}
    store = MemoryStore(_config(args))
    try:
        # No store anchor: an incomplete write, or a released hold whose
        # complete stamp came from an older classifier, withdraws it.
        set_exact_record_state(store, [
            MemoryRecord(
                id=memory_id(contents['current']), content=contents['current'], content_types=['decision'],
                declared_types=['decision'], facet_posteriors=decision,
                classifier_version=_Classifier.version, tau_version=_Classifier.tau_version,
            ),
            MemoryRecord(
                id=memory_id(contents['stale']), content=contents['stale'], content_types=['decision'],
                declared_types=['decision'], facet_posteriors=decision,
                classifier_version='older-classifier@1', tau_version='older-tau',
            ),
            MemoryRecord(
                id=memory_id(contents['unstamped']), content=contents['unstamped'], content_types=['decision'],
                declared_types=['decision'],
            ),
        ])
    finally:
        store.close()
    conn = connections.open_db(_config(args).index_path)
    try:
        # One document the live classifier stamped, one a build saved while
        # the classifier was unavailable, and one whose stamp was damaged.
        for chunk in (stamped_chunk, damaged_chunk):
            chunk_projection.update_chunk_classifier_stamp(
                conn, chunk, content_type='decision', content_types=['decision'], facet_confidence=0.9,
                corpus_date=None, corpus_date_basis=None, facet_posteriors=decision,
                classifier_version=_Classifier.version, tau_version=_Classifier.tau_version, now_epoch=1,
            )
        conn.execute("UPDATE chunks SET facet_posteriors = '{}' WHERE id = ?", (damaged_chunk,))
        metadata.set_meta(conn, 'classifier_version', (
            CLASSIFIER_BUNDLE.classifier_version if index_anchor == 'packaged' else 'older-classifier'))
        from daecore.retrieval.freshness import build_contract_meta_values
        from tests._helpers.chunk_geometry import character_geometry

        facet_contract = build_contract_meta_values(character_geometry())['facet_contract_version']
        metadata.set_meta(conn, 'facet_contract_version', facet_contract)
        conn.commit()
    finally:
        conn.close()

    transition = reclassification.owed_classifier_transition(_config(args))
    assert transition is not None and transition.reason == 'version_transition'
    anchored = index_anchor == 'packaged'
    _allow_current_test_workspace_configs(args, monkeypatch)
    stamped_before = _read_chunk(args, stamped_chunk)
    _install_classifier(monkeypatch)
    assert run_classifier_transition(args) == 0

    after = {name: _read_record(args, memory_id(content)) for name, content in contents.items()}
    # The stamp is the cache key: missing and other classifiers' stamps are
    # redone, while a stamp the live classifier already wrote is kept.
    assert after['unstamped'].classifier_version == _Classifier.version
    assert after['stale'].classifier_version == _Classifier.version
    assert after['current'].content_types == ['decision']
    # Documents follow the same key: the unstamped and damaged ones are
    # classified, and the stamped one keeps its stamp; an index that anchors
    # the packaged classifier does not even rewrite it.
    assert _read_chunk(args, unstamped_chunk)['classifier_version'] == _Classifier.version
    assert chunk_projection.decode_content_types(_read_chunk(args, damaged_chunk)['content_types']) == ['constraint']
    assert _read_chunk(args, stamped_chunk)['content_types'] == stamped_before['content_types']
    if anchored:
        assert _read_chunk(args, stamped_chunk) == stamped_before
    store = MemoryStore(_config(args), create=False)
    try:
        assert read_store_meta(store)['classifier_version'] == CLASSIFIER_BUNDLE.classifier_version
    finally:
        store.close()
    assert reclassification.owed_classifier_transition(_config(args)) is None


@pytest.mark.parametrize('anchored', [False, True])
@pytest.mark.parametrize('defect', ['unattributed', 'missing_parent', 'metadata'])
def test_corpus_scope_refuses_noncurrent_rows_before_reclassification(
    tmp_path, monkeypatch, defect, anchored,
) -> None:
    from daecore.storage.index import connections, metadata

    args = _args(tmp_path, monkeypatch)
    chunk_id = _seed_corpus_chunk(
        args,
        source_path=f'docs/{defect}.md',
        content=f'Corpus row with {defect}.',
    )
    conn = connections.open_db(_config(args).index_path)
    try:
        if defect == 'unattributed':
            conn.execute(
                'UPDATE chunks SET workspace_id = NULL WHERE id = ?',
                (chunk_id,),
            )
            match = 'has no workspace identity'
        elif defect == 'missing_parent':
            conn.execute(
                'UPDATE chunks SET parent_id = ? WHERE id = ?',
                ('corp_' + 'f' * 64, chunk_id),
            )
            match = 'names missing parent'
        else:
            conn.execute(
                'UPDATE chunks SET metadata = ? WHERE id = ?',
                ('{malformed', chunk_id),
            )
            match = 'has malformed metadata'
        if anchored:
            # An index that already anchors the target still checks every row.
            metadata.set_meta(conn, 'classifier_version', 'new')
        conn.commit()
    finally:
        conn.close()

    with pytest.raises(ValueError, match=match):
        classifier_transition.preview_classifier_transition(_config(args), ClassifierTransitionPlan('old', 'new', 'preview'))


def test_incomplete_write_invalidates_a_current_classifier_anchor(
    tmp_path, monkeypatch,
) -> None:
    from daecore.inference.roles.classifier_artifacts import CLASSIFIER_BUNDLE
    from daecore.memory.facet_restamp import read_store_meta, write_store_meta

    args = _args(tmp_path, monkeypatch)
    store = MemoryStore(_config(args))
    try:
        from daecore.operations.contract import Initiator
        from daecore.operations.registry import INTERNAL_OPERATION_TYPES
        from daecore.operations.runtime import operation_scope

        with operation_scope(
            INTERNAL_OPERATION_TYPES['canonical-store-mutation'],
            initiator=Initiator.INTERNAL,
        ):
            write_store_meta(
                store,
                'classifier_version',
                CLASSIFIER_BUNDLE.classifier_version,
            )
        store.remember('classifier unavailable during this durable write')
        assert read_store_meta(store).get('classifier_version') is not None, (
            'a queued classification stage is pending, not unrepaired'
        )
        from tests._helpers.classification import complete_pending_classification

        complete_pending_classification(store, classifier=None)
        assert read_store_meta(store).get('classifier_version') is None
    finally:
        store.close()


@pytest.mark.parametrize('store_exists', [False, True])
def test_corpus_only_reclassify_skips_phantom_store_backup(
    tmp_path, monkeypatch, capsys, store_exists,
) -> None:
    from daecore import reconcile
    from daecore.daemon import drift_state
    from daecore.daemon.quiescence import background_mutation_unit
    from daecore.memory.canonical.location import resolve_memory_store_location

    args = _args(tmp_path, monkeypatch)
    if store_exists:
        _ensure_empty_store(args)
    chunk_id = _seed_corpus_chunk(
        args,
        source_path="docs/corpus-only.md",
        content="Corpus-only content.",
    )
    _install_classifier(monkeypatch)
    _allow_current_test_workspace_configs(args, monkeypatch)
    config = _config(args)
    store_path = resolve_memory_store_location(config).store_dir / 'store.enc'
    before = _read_chunk(args, chunk_id)
    assert store_path.exists() is store_exists
    assert 'classifier' in {rule.name for rule in reconcile.plan_current(config)}
    args.dry_run = True
    assert run_classifier_transition(args) == 0
    assert store_path.exists() is store_exists
    assert _read_chunk(args, chunk_id)['classifier_version'] is None
    args.dry_run = False

    assert run_classifier_transition(args) == 0

    output = capsys.readouterr().out
    assert _read_chunk(args, chunk_id)["classifier_version"] == _Classifier.version
    assert "no memory records in scope" in output
    assert "backup: skipped" in output
    assert not (_config(args).memory_root.parent / "backups").exists()
    assert store_path.exists() is store_exists
    after = _read_chunk(args, chunk_id)
    assert (after['id'], after['content'], after['vec_embedding']) == (before['id'], before['content'], before['vec_embedding'])
    assert 'classifier' not in {rule.name for rule in reconcile.plan_current(config)}
    with background_mutation_unit('cli-activation-drift-capture') as admitted:
        assert admitted
        snapshot = drift_state.capture(config, source='test', include_store_axis=True, environ={})
    assert 'classifier' not in snapshot.drifted_rules


@pytest.mark.parametrize('with_passages', [False, True])
def test_overflow_parents_are_eligible_and_passages_inherit_without_reembedding(tmp_path, monkeypatch, with_passages):
    from daecore.chunking.geometry import HybridChunkGeometry
    from daecore.memory import reclassification
    from daecore.storage.index import chunk_projection, connections, model_policy
    from tests._helpers.chunks import make_chunk, project_chunks

    class Counter:
        identity = 'test-character-counter'

        def count_total(self, text):
            return len(text)

    args = _args(tmp_path, monkeypatch)
    _allow_current_test_workspace_configs(args, monkeypatch)
    chunks = project_chunks([make_chunk('abcdefghijk', source='docs', source_path='docs/overflow.md', type=None)], source_name='docs')
    geometry = HybridChunkGeometry(counter=Counter(), max_total_tokens=8).project(chunks)
    config = _config(args)
    conn = connections.open_db(config.index_path)
    try:
        chunk_projection.init_schema(conn, embed_dim=model_policy.EMBED_DIM)
        for row in geometry.overflow_parents:
            chunk_projection.stage_chunk_parent(conn, chunk=row, now_epoch=1)
        if with_passages:
            for row in geometry.passages:
                chunk_projection.insert_chunk(conn, chunk=row, embedding=[0.25] * model_policy.EMBED_DIM, now_epoch=1)
        conn.commit()
        vectors = _vector_bytes(conn)
    finally:
        conn.close()
    classified = []
    classifier = _Classifier()
    classify = classifier.classify_batch

    def record_inputs(texts, **kwargs):
        classified.extend(texts)
        return classify(texts, **kwargs)

    monkeypatch.setattr(classifier, 'classify_batch', record_inputs)
    monkeypatch.setattr('daecore.inference.roles.classifier.load_default', lambda: classifier)
    assert reclassification.owed_classifier_transition(config) is not None
    assert run_classifier_transition(args) == 0
    assert classified == ['abcdefghijk']
    conn = connections.open_db_readonly(config.index_path)
    try:
        parents = conn.execute('SELECT id, classifier_version, content_types FROM chunk_parents').fetchall()
        assert len(parents) == 1 and parents[0]['classifier_version'] == _Classifier.version
        for row in conn.execute('SELECT parent_id, classifier_version, content_types FROM chunks'):
            assert row['parent_id'] == parents[0]['id']
            assert row['classifier_version'] == parents[0]['classifier_version']
            assert row['content_types'] == parents[0]['content_types']
        assert _vector_bytes(conn) == vectors
    finally:
        conn.close()
    assert reclassification.owed_classifier_transition(config) is None


def test_dry_run_store_failure_stays_inside_the_contracted_json_boundary(
    tmp_path, monkeypatch, capsys,
) -> None:
    from daecore.memory import reclassification
    from daecore.memory.store import StoreNotProvisionedError

    args = _args(tmp_path, monkeypatch)
    args.dry_run = True
    args.json = True
    transition = ClassifierTransitionPlan(None, 'classifier-next', 'journal-test')
    monkeypatch.setattr(
        reclassification,
        'owed_classifier_transition',
        lambda _config: transition,
    )
    monkeypatch.setattr(
        classifier_transition,
        'preview_classifier_transition',
        lambda *_args: (_ for _ in ()).throw(
            StoreNotProvisionedError('store is not provisioned')
        ),
    )

    code = run_classifier_transition(args)
    captured = capsys.readouterr()
    payload = json.loads(captured.out)

    assert code == 1
    assert payload['ok'] is False
    assert payload['code'] == 'reclassify.preview_failed'
    assert 'store is not provisioned' in payload['error']
    assert 'Traceback' not in captured.out + captured.err


def test_dry_run_reports_malformed_rows_without_creating_holds(
    tmp_path, monkeypatch, capsys,
) -> None:
    args = _args(tmp_path, monkeypatch)
    args.dry_run = True
    args.json = True
    record_id = _seed_unstamped(args, label='malformed_preview')
    store = MemoryStore(_config(args), create=False)
    try:
        conn = store.backend._connection()
        conn.execute(
            'UPDATE records SET payload = ? WHERE id = ?',
            ('not-json', record_id),
        )
        conn.commit()
    finally:
        store.close()

    code = run_classifier_transition(args)
    payload = json.loads(capsys.readouterr().out)

    assert code == 0
    assert payload['disposition'] == 'previewed'
    assert payload['transition_state'] == 'owed'
    assert payload['memory_records'] == 0
    assert payload['held_records'] == 0
    assert payload['records_requiring_hold'] == 1
    assert payload['resumable'] is True
    probe = MemoryStore(_config(args), create=False, recovery_ro=True)
    try:
        held_count = probe.backend._connection().execute(
            'SELECT COUNT(*) FROM record_holds'
        ).fetchone()[0]
    finally:
        probe.close()
    assert held_count == 0

    _install_classifier(monkeypatch)
    args.dry_run = False
    args.json = False
    assert run_classifier_transition(args) == 0
    applied = MemoryStore(_config(args), create=False, recovery_ro=True)
    try:
        held_after_apply = applied.backend._connection().execute(
            'SELECT COUNT(*) FROM record_holds'
        ).fetchone()[0]
    finally:
        applied.close()
    assert held_after_apply == 1


def test_classifier_obligation_reads_each_fingerprint_source_once(monkeypatch) -> None:
    from daecore import reconcile
    from daecore.memory import reclassification

    classifier_rule = next(
        rule for rule in reconcile.RECONCILE_RULES if rule.name == 'classifier'
    )
    calls = {'stored': 0, 'packaged': 0}

    def _stored(_config):
        calls['stored'] += 1
        return {classifier_rule.meta_key: 'classifier-old'}

    def _packaged(_rules, _config):
        calls['packaged'] += 1
        return {classifier_rule.meta_key: 'classifier-new'}

    monkeypatch.setattr(
        reconcile,
        'eligible_rules',
        lambda _config, rules: tuple(rules),
    )
    monkeypatch.setattr(reconcile, 'stored_fingerprints_for', _stored)
    monkeypatch.setattr(reconcile, 'package_fingerprints', _packaged)

    transition = reclassification.owed_classifier_transition(object())

    assert transition is not None
    assert transition.current_version == 'classifier-old'
    assert transition.target_version == 'classifier-new'
    assert calls == {'stored': 1, 'packaged': 1}


@pytest.mark.parametrize('failure', ['snapshot-io', 'work-busy'])
def test_backup_failure_changes_no_memory_and_leaves_the_transition_owed(
    tmp_path, monkeypatch, capsys, failure,
) -> None:
    from daecore.memory import facet_restamp, reclassification

    args = _args(tmp_path, monkeypatch)
    record_id = _seed_unstamped(args, label='backup_failure')
    _install_classifier(monkeypatch)
    before = _read_record(args, record_id).to_dict()
    if failure == 'snapshot-io':
        monkeypatch.setattr(
            facet_restamp, 'backup_store',
            lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError('disk full')),
        )
    else:
        from daecore._exclusive_lock import LockHeldError
        from daecore.work import WorkArea

        monkeypatch.setattr(
            WorkArea, 'allocate',
            lambda *_args, **_kwargs: (_ for _ in ()).throw(LockHeldError('work allocation is busy')),
        )

    assert run_classifier_transition(args) == 1

    assert _read_record(args, record_id).to_dict() == before
    assert reclassification.owed_classifier_transition(_config(args)) is not None
    rendered = capsys.readouterr()
    assert 'Backup creation failed' in rendered.err
    assert 'no classifications changed' in rendered.err


def test_backup_interrupted_after_copy_never_publishes_an_empty_set(tmp_path, monkeypatch):
    from daecore.memory.store import MemoryStore
    from daecore.paths import home

    args = _args(tmp_path, monkeypatch)
    record_id = _seed_unstamped(args, label='backup_interrupted')
    _install_classifier(monkeypatch)
    before = _read_record(args, record_id).to_dict()
    original = MemoryStore.backup_to
    produced = []
    def fail_after_copy(store, destination):
        original(store, destination)
        produced.append(Path(destination))
        assert Path(destination).stat().st_size > 0
        raise OSError('interrupted after writing the encrypted snapshot')
    monkeypatch.setattr(MemoryStore, 'backup_to', fail_after_copy)

    assert run_classifier_transition(args) == 1
    assert produced and all(not path.exists() for path in produced)
    assert not list((home() / 'backups').glob('reclassify-*'))
    assert not list((home() / 'work').glob('reclassify-backup-*'))
    assert _read_record(args, record_id).to_dict() == before


def test_repeated_backup_publication_needs_no_hardlinks_and_preserves_name_collisions(tmp_path, monkeypatch):
    from daecore.memory import facet_restamp
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope
    from daecore.paths import home

    args = _args(tmp_path, monkeypatch)
    _seed_unstamped(args, label='portable-backup')
    out = home() / 'backups' / 'reclassify-20260913T000000Z'
    with closing(MemoryStore(_config(args), create=False)) as store, operation_scope(
        'daecore.cli.store.backup', initiator=Initiator.CLI,
    ):
        monkeypatch.setattr(facet_restamp.time, 'time_ns', lambda: 42)

        def unsupported(*_args, **_kwargs):
            raise OSError('this volume does not support hard links')

        monkeypatch.setattr(os, 'link', unsupported)
        first, = facet_restamp.backup_store(store, out)
        original = first.read_bytes()
        second, = facet_restamp.backup_store(store, out)
        assert first != second
        assert first.read_bytes() == original
        assert second.is_file() and second.stat().st_size > 0
    assert set(out.iterdir()) == {first, second}
    assert not list((home() / 'work').glob('reclassify-backup-*'))


def test_anchor_failure_remains_owed_and_an_idempotent_retry_converges(
    tmp_path, monkeypatch,
) -> None:
    from daecore.memory import facet_restamp, reclassification

    args = _args(tmp_path, monkeypatch)
    record_id = _seed_unstamped(args, label='anchor_retry')
    _install_classifier(monkeypatch)
    monkeypatch.setattr(facet_restamp, 'backup_store', lambda *_args, **_kwargs: None)
    real_write = facet_restamp.write_store_meta
    attempts = 0

    def _fail_once(store, key, value):
        nonlocal attempts
        if key == 'classifier_version':
            attempts += 1
            if attempts == 1:
                raise OSError('anchor write failed')
        return real_write(store, key, value)

    monkeypatch.setattr(facet_restamp, 'write_store_meta', _fail_once)

    assert run_classifier_transition(args) == 1
    assert _read_record(args, record_id).classifier_version == _Classifier.version
    assert reclassification.owed_classifier_transition(_config(args)) is not None

    assert run_classifier_transition(args) == 0
    assert reclassification.owed_classifier_transition(_config(args)) is None


@pytest.mark.parametrize('boundary', [
    'classifier-memory-restamped', 'classifier-corpus-restamped',
    'classifier-index-anchored', 'classifier-store-anchored',
])
def test_process_death_recovers_the_original_obligation_across_population_and_anchor_commits(tmp_path, monkeypatch, boundary, request):
    import socket

    from daecore.daemon.maintenance.manifest import read_maintenance_manifest
    from daecore.daemon.maintenance.status import read_maintenance_status
    from daecore.memory import reclassification
    from daecore.storage.index import connections, metadata
    from tests.reconcile.test_evidence import _seed_store_meta

    args = _args(tmp_path, monkeypatch)
    record_id = _seed_unstamped(args, label='durable-restamp')
    chunk_id = _seed_corpus_chunk(args, source_path='docs/crash.md', content='Durable corpus content.')
    _allow_current_test_workspace_configs(args, monkeypatch)
    config = _config(args)
    _seed_store_meta(config, 'classifier_version', 'previous-classifier')
    conn = connections.open_db(config.index_path)
    try:
        metadata.set_meta(conn, 'classifier_version', 'previous-classifier')
        conn.commit()
    finally:
        conn.close()
    original = reclassification.owed_classifier_transition(config)
    before = _read_chunk(args, chunk_id)
    script = '''
import sys
from dataclasses import replace
from types import SimpleNamespace
from daecore.config import SourceConfig
from daecore.inference.roles import classifier
from daecore.retrieval import workspace_resolution
from daecore.security import key_material
from tests.memory.test_reclassification import _Classifier, _config, run_classifier_transition
key_material.provisioning_order = tuple
classifier.load_default = lambda: _Classifier()
args = SimpleNamespace(dry_run=False, json=False)
config = _config(args)
workspace = replace(config, sources=(SourceConfig(name='docs', path='docs'),))
workspace_resolution.resolve_workspace_config = lambda _entry, **_kwargs: workspace
if sys.argv[1] == 'recover':
    from daecore.daemon.automatic_recovery import attempt_automatic_maintenance_recovery
    result = attempt_automatic_maintenance_recovery(config_override=config)
    print(result)
    sys.exit(0 if result.recovered else 1)
sys.exit(run_classifier_transition(args))
'''
    environment = os.environ.copy()
    repository = Path(__file__).resolve().parents[2]
    environment['PYTHONPATH'] = os.pathsep.join((str(repository / 'src'), str(repository)))
    environment['DAECORE_CRASHPOINT'] = f'drill:{boundary}'
    endpoint = socket.socket()
    endpoint.bind(('127.0.0.1', 0))
    request.addfinalizer(endpoint.close)
    environment['DAECORE_DAEMON_PORT'] = str(endpoint.getsockname()[1])
    crashed = subprocess.run([sys.executable, '-c', script, 'run'], env=environment, cwd=repository, capture_output=True, text=True, timeout=30)
    assert crashed.returncode == 97, crashed.stdout + crashed.stderr
    assert read_maintenance_status().recovery_required
    assert read_maintenance_manifest().operation_journal_id == original.journal_id
    remaining = reclassification.owed_classifier_transition(config)
    if boundary == 'classifier-index-anchored':
        assert remaining.current_version is None
        assert remaining.journal_id == original.journal_id
    environment.pop('DAECORE_CRASHPOINT')
    recovered = subprocess.run([sys.executable, '-c', script, 'recover'], env=environment, cwd=repository, capture_output=True, text=True, timeout=30)
    assert recovered.returncode == 0, recovered.stdout + recovered.stderr
    assert not read_maintenance_status().active
    assert reclassification.owed_classifier_transition(config) is None
    record = _read_record(args, record_id)
    assert record.classifier_version == _Classifier.version
    assert record.declared_types == ['decision']
    after = _read_chunk(args, chunk_id)
    assert after['classifier_version'] == _Classifier.version
    assert (after['id'], after['content'], after['vec_embedding']) == (before['id'], before['content'], before['vec_embedding'])
    # A healthy replay refuses before creating another backup or re-stamp.
    repeat = subprocess.run([sys.executable, '-c', script, 'run'], env=environment, cwd=repository, capture_output=True, text=True, timeout=30)
    assert repeat.returncode == 1
    assert 'no classifier transition is owed' in repeat.stderr


def test_held_reclassification_lock_refuses_before_loading_the_classifier(
    tmp_path, monkeypatch, capsys,
) -> None:
    args = _args(tmp_path, monkeypatch)
    _seed_unstamped(args, label='busy_lock')
    monkeypatch.setattr(
        'daecore.held_lock.acquire_held_lock',
        lambda _path: None,
    )
    monkeypatch.setattr(
        'daecore.inference.roles.classifier.load_default',
        lambda: pytest.fail('busy recovery loaded the classifier'),
    )

    assert run_classifier_transition(args) == 1

    rendered = capsys.readouterr()
    assert 'Memory reclassification busy' in rendered.err
    assert 'daecore memory reclassify' in rendered.err


@pytest.mark.parametrize('converged', [False, True])
def test_transition_rechecks_its_obligation_before_cutover(
    tmp_path, monkeypatch, offline_store_replacement_authority, converged,
) -> None:
    from daecore.memory import reclassification
    from daecore.operations.context import current_operation_context

    expected = ClassifierTransitionPlan('old', 'new', 'classifier-expected')
    current = None if converged else ClassifierTransitionPlan('new', 'newer', 'classifier-current')
    events: list[tuple[str, str]] = []
    flow = SimpleNamespace(
        stage=lambda stage, _title, **_kwargs: events.append(('stage', stage)),
        finish=lambda status, **_kwargs: events.append(('finish', status)),
    )
    fence = SimpleNamespace(
        operation_context=current_operation_context(),
        mark_cutover=lambda: pytest.fail('a changed obligation entered cutover'),
    )
    store = SimpleNamespace(
        list_records=lambda **_kwargs: pytest.fail('a changed obligation scanned records'),
        close=lambda: None,
    )
    monkeypatch.setattr(reclassification, 'existing_transition_store', lambda _config: store)
    monkeypatch.setattr(reclassification, 'owed_classifier_transition', lambda _config: current)

    result = classifier_transition.execute_classifier_transition(
        SimpleNamespace(index_path=tmp_path / 'index.db', memory_root=tmp_path / 'projects'),
        expected, flow=flow, fence=fence, stream=None,
    )

    assert result is (classifier_transition.ClassifierTransitionStatus.COMPLETED if converged
                      else classifier_transition.ClassifierTransitionStatus.FAILED)
    assert events == ([('stage', 'preflight'), ('stage', 'verify'), ('finish', 'complete')] if converged
                      else [('stage', 'preflight'), ('finish', 'failed')])
