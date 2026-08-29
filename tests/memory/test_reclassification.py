"""Memory-owned classifier-transition behavior."""
from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.cli.memory_commands.reclassify import (
    cmd_reclassify as run_classifier_transition,
)
from daecore.memory import TierMode
from daecore.memory.reclassification import (
    ClassifierTransitionPlan,
)
from daecore.memory.schema import memory_id
from daecore.memory.store import MemoryStore
from tests._helpers.memory_state import set_exact_record_state

FACETS = ("trap", "decision", "constraint", "mechanism", "procedure")


@pytest.fixture(autouse=True)
def _isolate_daemon_endpoint(monkeypatch):
    from daecore.scripts import mcp_launcher

    monkeypatch.setattr(
        mcp_launcher,
        "daemon_endpoint_alive",
        lambda *_args, **_kwargs: False,
    )


class _Classifier:
    version = "test-classifier-current"
    tau_version = "test-tau-current"

    def classify(self, content):
        return self.classify_batch([content])[0]

    def classify_batch(self, texts, on_progress=None):
        from daecore.inference.classifier import FacetStamps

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
    from daecore.cli.common import _load_config

    return _load_config(args)


def _seed_unstamped(
    args,
    *,
    label: str,
    declared_type: str = "decision",
    workspace_id: str | None = None,
) -> str:
    from daecore.memory.schema import MemoryRecord

    content = f"Record {label} chose Postgres for the ledger."
    record_id = memory_id(content)
    store = MemoryStore(_config(args))
    try:
        set_exact_record_state(store, [MemoryRecord(
            id=record_id,
            content=content,
            tier_mode=TierMode.PINNED_LONG,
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
        "daecore.inference.classifier.load_default",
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
        'daecore.daemon.filelock.acquire_held_lock',
        lambda _path: pytest.fail('dry-run acquired the recovery lock'),
    )
    monkeypatch.setattr(
        'daecore.inference.classifier.load_default',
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
        "daecore.inference.classifier.load_default",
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

    from daecore import storage
    from daecore.config.schema import SourceConfig
    from daecore.retrieval.projection import CorpusProjector
    from daecore.storage.schema import PROJECTION_IDENTITY_SCHEMA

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
        observed_at="2026-07-22T00:00:00+00:00",
        served_from="2026-07-22T00:00:00+00:00",
    ).project_source([chunk], SourceConfig(name="docs", path="docs"))
    conn = storage.open_db(config.index_path)
    try:
        storage.init_schema(conn, embed_dim=storage.EMBED_DIM)
        storage.insert_chunk(
            conn,
            chunk=chunk,
            embedding=[0.0] * storage.EMBED_DIM,
            now_epoch=int(time.time()),
        )
        conn.commit()
    finally:
        conn.close()
    return storage.chunk_id(
        content,
        source_path,
        None,
        workspace_id=workspace_id,
    )


def _allow_current_test_workspace_configs(args, monkeypatch) -> None:
    from dataclasses import replace

    from daecore.config.schema import SourceConfig
    from daecore.memory import reclassification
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
        reclassification,
        "_resolve_corpus_reclassify_configs",
        lambda _config, rows: {
            str(row["workspace_id"]): config
            for row in rows
            if row.get("workspace_id") is not None
        },
    )


def _read_chunk(args, chunk_id: str):
    from daecore import storage

    conn = storage.open_db(_config(args).index_path)
    try:
        return conn.execute(
            "SELECT chunks.*, vec_chunks.embedding AS vec_embedding "
            "FROM chunks JOIN vec_chunks ON chunks.rowid = vec_chunks.rowid "
            "WHERE chunks.id = ?",
            (chunk_id,),
        ).fetchone()
    finally:
        conn.close()


def _index_meta(args, key: str):
    from daecore import storage

    conn = storage.open_db(_config(args).index_path)
    try:
        return storage.get_meta(conn, key)
    finally:
        conn.close()


def test_global_reclassify_restamps_corpus_without_reembedding_and_anchors_both_sides(
    tmp_path, monkeypatch,
) -> None:
    from daecore.inference.classifier import CLASSIFIER_BUNDLE
    from daecore.memory import reclassification
    from daecore.memory.facet_restamp import read_store_meta
    from daecore.storage import index_generations as generations

    args = _args(tmp_path, monkeypatch)
    chunk_id = _seed_corpus_chunk(
        args,
        source_path="docs/choice.md",
        content="The ledger uses Postgres.",
    )
    record_id = _seed_unstamped(args, label="with_corpus")
    embedding_before = _read_chunk(args, chunk_id)["vec_embedding"]
    _install_classifier(monkeypatch)
    _allow_current_test_workspace_configs(args, monkeypatch)

    lease_held = False
    real_lease = generations.generation_lease
    real_scope = reclassification._corpus_reclassify_scope

    @contextmanager
    def tracked_lease(index_path):
        nonlocal lease_held
        with real_lease(index_path):
            lease_held = True
            try:
                yield
            finally:
                lease_held = False

    def checked_scope(config):
        assert lease_held, 'corpus scope was read outside the generation lease'
        return real_scope(config)

    monkeypatch.setattr(generations, 'generation_lease', tracked_lease)
    monkeypatch.setattr(
        reclassification,
        '_corpus_reclassify_scope',
        checked_scope,
    )

    assert run_classifier_transition(args) == 0

    row = _read_chunk(args, chunk_id)
    assert row["content_types"] == '["constraint"]'
    assert row["content_type"] == "constraint"
    # Per-row provenance carries the LIVE classifier's tag...
    assert row["classifier_version"] == _Classifier.version
    assert row["vec_embedding"] == embedding_before
    assert _read_record(args, record_id).classifier_version == _Classifier.version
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
    from daecore.memory import reclassification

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
    config = _config(args)
    monkeypatch.setattr(
        'daecore.workspace.registry.load_registry',
        lambda: SimpleNamespace(
            workspaces=[
                SimpleNamespace(workspace_id='ws-a'),
                SimpleNamespace(workspace_id='ws-b'),
            ],
            disabled_workspaces=lambda: [],
        ),
    )
    rows, _ = reclassification._corpus_reclassify_scope(config)
    seen: dict[str, str] = {}

    def _capture(workspace_config, group, **_kwargs):
        seen[group[0]["workspace_id"]] = workspace_config.label
        for chunk in group:
            chunk.update(
                content_type="constraint",
                content_types=["constraint"],
                facet_confidence=0.91,
                corpus_date=None,
                facet_posteriors={"constraint": 0.91},
                classifier_version=_Classifier.version,
                tau_version=_Classifier.tau_version,
                zone="docs",
            )

    monkeypatch.setattr(
        "daecore.retrieval.indexer._classify_and_stamp_facets",
        _capture,
    )
    reclassification._restamp_corpus_chunks(
        config,
        rows,
        classifier=_Classifier(),
        workspace_configs={
            "ws-a": SimpleNamespace(label="config-a"),
            "ws-b": SimpleNamespace(label="config-b"),
        },
    )

    assert {row["id"] for row in rows} == {first_id, second_id}
    assert seen == {"ws-a": "config-a", "ws-b": "config-b"}


def test_unregistered_corpus_rows_refuse_before_anchor_publication(
    tmp_path, monkeypatch,
) -> None:
    from daecore.memory import reclassification

    args = _args(tmp_path, monkeypatch)
    current_id = _seed_corpus_chunk(
        args,
        source_path='docs/current.md',
        content='Current workspace content.',
        workspace_id='ws-current',
    )
    orphaned_id = _seed_corpus_chunk(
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

    rows, out_of_scope = reclassification._corpus_reclassify_scope(config)

    assert {row['id'] for row in rows} == {current_id, orphaned_id}
    assert out_of_scope == 0
    with pytest.raises(ValueError, match='unregistered workspace.*ws-removed'):
        reclassification._resolve_corpus_reclassify_configs(config, rows)


def test_populated_corpus_read_failure_is_not_mislabeled_as_empty(
    tmp_path, monkeypatch,
) -> None:
    from daecore import storage
    from daecore.memory import reclassification

    args = _args(tmp_path, monkeypatch)
    _seed_corpus_chunk(
        args,
        source_path='docs/read-failure.md',
        content='A populated index must fail closed on an incomplete read.',
    )
    real_open = storage.open_db_readonly

    def _broken_open(*open_args, **open_kwargs):
        connection = real_open(*open_args, **open_kwargs)

        class _BrokenRead:
            def execute(self, sql, parameters=()):
                if 'FROM chunk_parents' in sql:
                    raise RuntimeError('injected chunk-parent read failure')
                return connection.execute(sql, parameters)

            def close(self):
                connection.close()

        return _BrokenRead()

    monkeypatch.setattr(storage, 'open_db_readonly', _broken_open)

    with pytest.raises(RuntimeError, match='chunk-parent read failure'):
        reclassification._corpus_reclassify_scope(_config(args))


def test_current_anchor_plus_incomplete_record_is_journaled_stamp_debt(
    tmp_path, monkeypatch,
) -> None:
    from daecore.inference.classifier import CLASSIFIER_BUNDLE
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

    transition = reclassification._owed_classifier_transition(_config(args))

    assert transition is not None
    assert transition.reason == 'memory_stamp_debt'
    assert transition.current_version == transition.target_version
    assert transition.memory_stamp_debt == 1

    _install_classifier(monkeypatch)
    assert run_classifier_transition(args) == 0
    assert _read_record(args, record_id).classifier_version == _Classifier.version
    assert reclassification._owed_classifier_transition(_config(args)) is None


@pytest.mark.parametrize('defect', ['unattributed', 'missing_parent', 'metadata'])
def test_corpus_scope_refuses_noncurrent_rows_before_reclassification(
    tmp_path, monkeypatch, defect,
) -> None:
    from daecore import storage
    from daecore.memory import reclassification

    args = _args(tmp_path, monkeypatch)
    chunk_id = _seed_corpus_chunk(
        args,
        source_path=f'docs/{defect}.md',
        content=f'Corpus row with {defect}.',
    )
    conn = storage.open_db(_config(args).index_path)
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
        conn.commit()
    finally:
        conn.close()

    with pytest.raises(ValueError, match=match):
        reclassification._corpus_reclassify_scope(_config(args))


def test_incomplete_write_invalidates_a_current_classifier_anchor(
    tmp_path, monkeypatch,
) -> None:
    from daecore.inference.classifier import CLASSIFIER_BUNDLE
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
        monkeypatch.setattr(
            'daecore.memory.engine._get_write_classifier',
            lambda: None,
        )
        store.remember('classifier unavailable during this durable write')
        assert read_store_meta(store).get('classifier_version') is None
    finally:
        store.close()


def test_corpus_only_reclassify_skips_phantom_store_backup(
    tmp_path, monkeypatch, capsys,
) -> None:
    args = _args(tmp_path, monkeypatch)
    _ensure_empty_store(args)
    chunk_id = _seed_corpus_chunk(
        args,
        source_path="docs/corpus-only.md",
        content="Corpus-only content.",
    )
    _install_classifier(monkeypatch)
    _allow_current_test_workspace_configs(args, monkeypatch)

    assert run_classifier_transition(args) == 0

    output = capsys.readouterr().out
    assert _read_chunk(args, chunk_id)["classifier_version"] == _Classifier.version
    assert "no memory records in scope" in output
    assert "backup: skipped" in output
    assert not (_config(args).memory_root.parent / "backups").exists()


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
        '_owed_classifier_transition',
        lambda _config: transition,
    )
    monkeypatch.setattr(
        reclassification,
        '_preview_classifier_transition',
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

    transition = reclassification._owed_classifier_transition(object())

    assert transition is not None
    assert transition.current_version == 'classifier-old'
    assert transition.target_version == 'classifier-new'
    assert calls == {'stored': 1, 'packaged': 1}


def test_backup_failure_changes_no_memory_and_leaves_the_transition_owed(
    tmp_path, monkeypatch, capsys,
) -> None:
    from daecore.memory import facet_restamp, reclassification

    args = _args(tmp_path, monkeypatch)
    record_id = _seed_unstamped(args, label='backup_failure')
    _install_classifier(monkeypatch)
    before = _read_record(args, record_id).to_dict()
    monkeypatch.setattr(
        facet_restamp,
        'backup_store',
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError('disk full')),
    )

    assert run_classifier_transition(args) == 1

    assert _read_record(args, record_id).to_dict() == before
    assert reclassification._owed_classifier_transition(_config(args)) is not None
    rendered = capsys.readouterr()
    assert 'backup creation failed' in rendered.err
    assert 'no facet stamps changed' in rendered.err


def test_anchor_failure_remains_owed_and_an_idempotent_retry_converges(
    tmp_path, monkeypatch,
) -> None:
    from daecore.memory import facet_restamp, reclassification

    args = _args(tmp_path, monkeypatch)
    record_id = _seed_unstamped(args, label='anchor_retry')
    _install_classifier(monkeypatch)
    monkeypatch.setattr(facet_restamp, 'backup_store', lambda *_args, **_kwargs: None)
    real_anchor = reclassification._anchor_classifier_version
    attempts = 0

    def _fail_once(config, store):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise OSError('anchor write failed')
        return real_anchor(config, store)

    monkeypatch.setattr(reclassification, '_anchor_classifier_version', _fail_once)

    assert run_classifier_transition(args) == 1
    assert _read_record(args, record_id).classifier_version == _Classifier.version
    assert reclassification._owed_classifier_transition(_config(args)) is not None

    assert run_classifier_transition(args) == 0
    assert reclassification._owed_classifier_transition(_config(args)) is None


def test_held_reclassification_lock_refuses_before_loading_the_classifier(
    tmp_path, monkeypatch, capsys,
) -> None:
    args = _args(tmp_path, monkeypatch)
    _seed_unstamped(args, label='busy_lock')
    monkeypatch.setattr(
        'daecore.daemon.filelock.acquire_held_lock',
        lambda _path: None,
    )
    monkeypatch.setattr(
        'daecore.inference.classifier.load_default',
        lambda: pytest.fail('busy recovery loaded the classifier'),
    )

    assert run_classifier_transition(args) == 1

    rendered = capsys.readouterr()
    assert 'memory reclassification busy' in rendered.err
    assert 'daecore memory reclassify' in rendered.err


def test_locked_transition_is_a_noop_when_another_writer_already_converged(
    tmp_path, monkeypatch,
) -> None:
    from daecore.memory import reclassification

    expected = ClassifierTransitionPlan('old', 'new', 'classifier-expected')
    events: list[tuple[str, str]] = []
    flow = SimpleNamespace(
        stage=lambda stage, _title, **_kwargs: events.append(('stage', stage)),
        finish=lambda status, **_kwargs: events.append(('finish', status)),
    )
    fence = SimpleNamespace(
        mark_cutover=lambda: pytest.fail('a converged retry entered cutover'),
    )
    store = SimpleNamespace(
        list_records=lambda **_kwargs: pytest.fail('a converged retry scanned records'),
    )
    monkeypatch.setattr(
        reclassification,
        '_owed_classifier_transition',
        lambda _config: None,
    )

    result = reclassification._execute_classifier_transition_locked(
        config=SimpleNamespace(index_path=tmp_path / 'index.db'),
        store=store,
        expected_transition=expected,
        flow=flow,
        fence=fence,
        stream=None,
    )

    assert result is reclassification.ClassifierTransitionStatus.COMPLETED
    assert events == [('stage', 'verify'), ('finish', 'complete')]


def test_locked_transition_refuses_a_changed_obligation_before_cutover(
    tmp_path, monkeypatch,
) -> None:
    from daecore.memory import reclassification

    expected = ClassifierTransitionPlan('old', 'new', 'classifier-expected')
    current = ClassifierTransitionPlan('new', 'newer', 'classifier-current')
    events: list[tuple[str, str]] = []
    flow = SimpleNamespace(
        stage=lambda stage, _title, **_kwargs: events.append(('stage', stage)),
        finish=lambda status, **_kwargs: events.append(('finish', status)),
    )
    fence = SimpleNamespace(
        mark_cutover=lambda: pytest.fail('a changed obligation entered cutover'),
    )
    store = SimpleNamespace(
        list_records=lambda **_kwargs: pytest.fail('a changed obligation scanned records'),
    )
    monkeypatch.setattr(
        reclassification,
        '_owed_classifier_transition',
        lambda _config: current,
    )

    result = reclassification._execute_classifier_transition_locked(
        config=SimpleNamespace(index_path=tmp_path / 'index.db'),
        store=store,
        expected_transition=expected,
        flow=flow,
        fence=fence,
        stream=None,
    )

    assert result is reclassification.ClassifierTransitionStatus.FAILED
    assert events == [('finish', 'failed')]
