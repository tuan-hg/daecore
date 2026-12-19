from __future__ import annotations

import json
import sqlite3

import pytest


def _health(provider_id: str):
    from daecore.assurance_runtime.builtin import build_builtin_catalog

    return next(
        health
        for health in build_builtin_catalog().health_contracts.values()
        if health.provider_id == provider_id
    )


def test_default_internal_reranker_satisfies_the_runtime_model_policy() -> None:
    from types import SimpleNamespace

    from daecore.inference.assurance_provider import inspect_model_inventory
    from daecore.storage.index.model_policy import DEFAULT_EMBED_MODEL, DEFAULT_RERANKER_MODEL

    inventory = inspect_model_inventory(
        SimpleNamespace(
            embedder_model=DEFAULT_EMBED_MODEL,
            reranker_model=DEFAULT_RERANKER_MODEL,
        )
    )

    assert inventory.valid_policy is True


def _operation_event(correlation_id: str) -> str:
    return json.dumps({
        "timestamp": "2026-08-15T00:00:00+00:00",
        "kind": "operation.started",
        "level": "info",
        "operation_type": "daecore.cli.doctor",
        "operation_correlation_id": correlation_id,
        "operation_initiator": "cli",
        "operation_posture": "restricted-read",
    }) + "\n"


def test_campaign_event_identity_allows_append_only_growth_but_detects_prefix_change(
    tmp_path,
) -> None:
    from daecore.observability.assurance_provider import (
        EventSchemaCampaignProvider,
        EventSchemaProvider,
    )
    from daecore.observability.rotate import append_with_rotation

    path = tmp_path / "daemon_events.jsonl"
    append_with_rotation(path, _operation_event("before"))
    health = _health("observability.event-schema.provider")
    provider = EventSchemaCampaignProvider(EventSchemaProvider(tmp_path), tmp_path)
    plan = provider.plan(health)

    append_with_rotation(path, _operation_event("after"))
    advanced = []
    result = provider.observe_campaign(
        health,
        plan,
        lambda done, action=None: advanced.append((done, action)),
    )

    assert result.verdict.value == "pass"
    assert provider.identity_digest(health) == plan.identity_digest
    assert advanced == [(plan.work_units, None)]

    original = path.read_bytes()
    path.write_bytes(b"[" + original[1:])
    assert provider.identity_digest(health) != plan.identity_digest


def test_campaign_event_identity_follows_a_planned_segment_across_rotation(
    tmp_path,
) -> None:
    from daecore.observability.assurance_provider import (
        EventSchemaCampaignProvider,
        EventSchemaProvider,
    )
    from daecore.observability.rotate import append_with_rotation

    path = tmp_path / "daemon_events.jsonl"
    first = _operation_event("before")
    append_with_rotation(path, first)
    health = _health("observability.event-schema.provider")
    provider = EventSchemaCampaignProvider(EventSchemaProvider(tmp_path), tmp_path)
    plan = provider.plan(health)

    append_with_rotation(
        path,
        _operation_event("after"),
        max_bytes=len(first.encode("utf-8")) + 1,
    )

    assert (tmp_path / "daemon_events.jsonl.1").is_file()
    assert provider.identity_digest(health) == plan.identity_digest


def test_campaign_hashing_does_not_block_writers_or_include_later_bytes(tmp_path, monkeypatch):
    import os
    from concurrent.futures import ThreadPoolExecutor

    from daecore.observability.assurance_provider import (
        EventSchemaCampaignProvider,
        EventSchemaProvider,
    )
    from daecore.observability.rotate import append_with_rotation

    health = _health("observability.event-schema.provider")
    provider = EventSchemaCampaignProvider(EventSchemaProvider(tmp_path), tmp_path)
    path = tmp_path / "daemon_events.jsonl"
    append_with_rotation(path, _operation_event("first"))
    original = path.stat()
    read = os.read
    appends = []

    def during_hash(fd, size):
        if os.path.samestat(original, os.fstat(fd)):
            with ThreadPoolExecutor(max_workers=1) as pool:
                appends.append(pool.submit(append_with_rotation, path, _operation_event("later"),
                                           lock_timeout_seconds=0).result())
        return read(fd, size)

    with monkeypatch.context() as patch:
        patch.setattr(os, 'read', during_hash)
        plan = provider.plan(health)
        assert plan.work_units == original.st_size and appends
        count = len(appends)
        assert provider.identity_digest(health) == plan.identity_digest
        assert len(appends) > count
    for n in range(4):
        append_with_rotation(path, _operation_event(str(n)), max_bytes=1)
    assert provider.identity_digest(health) != plan.identity_digest


def test_model_provider_does_not_count_optional_classifier_as_required_model() -> None:
    from daecore.inference.assurance_provider import (
        ModelInferenceProvider,
        ModelInventory,
    )

    inventory = ModelInventory(
        configured_models=3,
        required_models=2,
        required_ready_models=1,
        ready_models=2,
        artifact_ready_models=2,
        classifier_ready=True,
        classifier_installed=True,
        valid_policy=True,
        identity_digest="a" * 64,
        work_bytes=1,
    )
    provider = ModelInferenceProvider(
        object(),
        inventory_supplier=lambda: inventory,
    )

    result = provider.observe(_health(provider.provider_id))

    assert result.verdict.value == "fail"
    assert result.reason_code == "required_model_missing"


def test_model_campaign_provider_requires_functional_execution() -> None:
    from daecore.inference.assurance_provider import (
        ModelExecutionReport,
        ModelInferenceProvider,
        ModelInventory,
    )

    inventory = ModelInventory(
        configured_models=3,
        required_models=2,
        required_ready_models=2,
        ready_models=3,
        artifact_ready_models=3,
        classifier_ready=True,
        classifier_installed=True,
        valid_policy=True,
        identity_digest="a" * 64,
        work_bytes=1,
    )
    provider = ModelInferenceProvider(
        object(),
        inventory_supplier=lambda: inventory,
        execution_supplier=lambda _inventory: ModelExecutionReport(3, 1),
    )

    result = provider.observe_campaign(_health(provider.provider_id), None)

    assert result.verdict.value == "fail"
    assert result.reason_code == "model_functional_probe_failed"
    assert result.counts["failed_model_probes"] == 1


def test_acceleration_provider_distinguishes_absence_from_broken_runtime() -> None:
    from types import SimpleNamespace

    from daecore.inference.assurance_provider import AccelerationProvider

    no_hardware = AccelerationProvider(
        status_supplier=lambda: SimpleNamespace(
            providers=("CPUExecutionProvider",),
            gpu_hardware_detected=False,
            import_error=None,
            shadowed_provider_package=False,
            platform="test",
        )
    )
    broken = AccelerationProvider(
        status_supplier=lambda: SimpleNamespace(
            providers=(),
            gpu_hardware_detected=True,
            import_error="onnxruntime import failed",
            shadowed_provider_package=False,
            platform="test",
        )
    )

    assert no_hardware.observe(
        _health(no_hardware.provider_id)
    ).verdict.value == "not_applicable"
    broken_result = broken.observe(_health(broken.provider_id))
    assert broken_result.verdict.value == "fail"
    assert broken_result.reason_code == "runtime_provider_unavailable"


def test_acceleration_provider_does_not_judge_a_discovery_that_ran_out_of_time() -> None:
    """A slow cold start proves neither a working nor a broken runtime, as a slow route probe does not."""
    from types import SimpleNamespace

    from daecore.assurance.providers import ObservationUnavailable
    from daecore.inference.assurance_provider import AccelerationProvider

    timed_out = AccelerationProvider(
        status_supplier=lambda: SimpleNamespace(
            providers=(),
            gpu_hardware_detected=True,
            import_error="provider discovery did not finish within 30 s",
            shadowed_provider_package=False,
            platform="test",
        )
    )

    with pytest.raises(ObservationUnavailable) as caught:
        timed_out.observe(_health(timed_out.provider_id))
    assert caught.value.reason_code == "model_probe_unavailable"


def test_acceleration_campaign_provider_executes_the_selected_route() -> None:
    from types import SimpleNamespace

    from daecore.inference.assurance_provider import AccelerationProvider

    status = SimpleNamespace(
        providers=("CPUExecutionProvider",),
        gpu_hardware_detected=False,
        import_error=None,
        shadowed_provider_package=False,
        platform="test",
    )
    provider = AccelerationProvider(
        status_supplier=lambda: status,
        runtime_verifier=lambda _status: False,
    )

    result = provider.observe_campaign(_health(provider.provider_id), None)

    assert result.verdict.value == "fail"
    assert result.reason_code == "runtime_provider_execution_failed"


def test_retrieval_provider_requires_generation_when_workspaces_exist() -> None:
    from daecore.retrieval.assurance_provider import (
        RetrievalInspection,
        RetrievalProvider,
    )

    provider = RetrievalProvider(
        object(),
        b"r" * 32,
        workspace_count=1,
        inspector=lambda: RetrievalInspection(present=False),
    )

    result = provider.observe(_health(provider.provider_id))

    assert result.verdict.value == "fail"
    assert result.reason_code == "retrieval_generation_missing"


def test_retrieval_provider_names_an_index_the_installed_models_cannot_serve() -> None:
    from daecore.doctor.guidance import action_for_reason
    from daecore.retrieval.assurance_provider import (
        RetrievalInspection,
        RetrievalProvider,
    )

    provider = RetrievalProvider(
        object(),
        b"r" * 32,
        workspace_count=1,
        inspector=lambda: RetrievalInspection(present=True, generation=29, index_faults=1, config_hash_faults=1),
    )

    result = provider.observe(_health(provider.provider_id))

    # The serving refusal outranks consistency findings, and Doctor names its repair.
    assert result.reason_code == "retrieval_index_unusable"
    assert result.counts["index_faults"] == 1
    assert action_for_reason("retrieval_index_unusable") == "Run `daecore refresh --all`."


def test_retrieval_provider_names_generation_consistency_faults() -> None:
    from daecore.retrieval.assurance_provider import (
        RetrievalInspection,
        RetrievalProvider,
    )

    provider = RetrievalProvider(
        object(),
        b"r" * 32,
        workspace_count=1,
        inspector=lambda: RetrievalInspection(
            present=True,
            generation=29,
            chunk_count=17_441,
            source_count=304,
            config_hash_faults=1,
            fts_faults=1,
            authority_hash_faults=1,
        ),
    )

    result = provider.observe(_health(provider.provider_id))

    assert result.reason_code == "retrieval_generation_inconsistent"
    assert result.counts["config_hash_faults"] == 1
    assert result.counts["fts_faults"] == 1
    assert result.counts["authority_hash_faults"] == 1
    # Freshness reads the recorded generation to notice a replaced index, so
    # it stays a stored fact; corpus totals are measures.
    assert result.counts["generation"] == 29
    assert dict(result.measures) == {"chunks": 17_441, "sources": 304}
    assert not result.counts.keys() & {"chunks", "sources", "ledger_workspaces"}


def test_retrieval_campaign_identity_ignores_empty_sqlite_wal_creation(
    tmp_path,
    monkeypatch,
) -> None:
    from types import SimpleNamespace

    from daecore.retrieval.assurance_provider import RetrievalProvider

    generation = tmp_path / "index.db.gen-0001"
    generation.write_bytes(b"encrypted-index")
    monkeypatch.setattr(
        "daecore.storage.index.generations.capture_generation_snapshot",
        lambda _base: SimpleNamespace(
            path=generation,
            generation=1,
            token=(1, 2, 3),
        ),
    )
    provider = RetrievalProvider(
        SimpleNamespace(index_path=tmp_path / "index.db"),
        b"r" * 32,
        workspace_count=1,
    )
    health = _health(provider.provider_id)
    before = provider.campaign_estimate(health).identity_digest

    generation.with_name(generation.name + "-wal").touch()

    assert provider.campaign_estimate(health).identity_digest == before


def test_retrieval_inspector_classifies_a_configuration_hash_mismatch(
    tmp_path, monkeypatch,
) -> None:
    from types import SimpleNamespace

    from daecore.retrieval.assurance_provider import inspect_retrieval_generation
    from daecore.security import key_material as keys
    from daecore.storage.index import connections
    from daecore.storage.index import generations as index_generations

    generation_path = tmp_path / 'index.db.gen-0028'
    generation_path.touch()

    class _Cursor:
        def __init__(self, row):
            self._row = row

        def fetchone(self):
            return self._row

    class _Connection:
        def execute(self, sql, params=()):
            if 'FROM daecore_meta' in sql:
                assert params == ('config_hash',)
                return _Cursor(('stale-configuration',))
            if 'COUNT(DISTINCT source)' in sql:
                return _Cursor((304,))
            if 'FROM chunks_fts' in sql:
                return _Cursor((17_441,))
            if 'FROM chunks' in sql:
                return _Cursor((17_441,))
            raise AssertionError(f'unexpected inspection query: {sql}')

        @staticmethod
        def close():
            return None

    monkeypatch.setattr(
        index_generations,
        'capture_generation_snapshot',
        lambda _base: SimpleNamespace(path=generation_path, generation=28),
    )
    monkeypatch.setattr(
        connections,
        'open_db_readonly',
        lambda *_args, **_kwargs: _Connection(),
    )
    # The generation serves under the installed models; only its configuration hash is stale.
    monkeypatch.setattr('daecore.retrieval.searcher.index_fault', lambda *_args, **_kwargs: None)
    monkeypatch.setattr(keys, 'derive_index_key', lambda _key: b'index-key')
    monkeypatch.setattr(
        'daecore.sqlite_identity.require_database_integrity',
        lambda _connection: None,
    )
    config = SimpleNamespace(
        index_path=tmp_path / 'index.db',
        embedder_model='embedder',
        registry_signature='current-configuration',
        is_global=True,
        authority_geometry_hash=None,
    )

    inspection = inspect_retrieval_generation(
        config,
        b'm' * 32,
    )

    assert inspection.consistency_faults == 1
    assert inspection.config_hash_faults == 1
    assert inspection.fts_faults is None
    assert inspection.authority_hash_faults == 0
    assert inspection.chunk_count is None
    assert inspection.source_count is None


def test_host_provider_keeps_customization_visible_as_attention() -> None:
    from daecore.setup.assurance_provider import (
        HostInspection,
        HostIntegrationsProvider,
    )

    provider = HostIntegrationsProvider(
        inspector=lambda: HostInspection(
            managed_hosts=1,
            targets=2,
            drifted_targets=0,
            customized_targets=1,
            planning_failures=0,
            identity_digest="b" * 64,
        ),
    )

    result = provider.observe(_health(provider.provider_id))

    assert result.verdict.value == "warn"
    assert result.reason_code == "host_integration_drift"


@pytest.mark.parametrize(("targets", "verdict", "reason"), [
    (0, "not_applicable", "host_integration_not_installed"),
    (1, "warn", "host_integration_drift"),
])
def test_host_provider_reports_what_an_earlier_version_left_without_a_managed_host(targets, verdict, reason) -> None:
    from daecore.setup.assurance_provider import (
        HostInspection,
        HostIntegrationsProvider,
    )

    provider = HostIntegrationsProvider(
        inspector=lambda: HostInspection(
            managed_hosts=0, targets=targets, drifted_targets=targets, customized_targets=0,
            planning_failures=0, identity_digest="c" * 64,
        ),
    )

    result = provider.observe(_health(provider.provider_id))

    assert (result.verdict.value, result.reason_code) == (verdict, reason)


@pytest.mark.parametrize(("writes", "latest_without", "verdict", "reason"), [
    (3, True, "warn", "host_model_evidence_missing"),
    (3, False, "pass", "host_model_evidence_current"),
    (0, False, "not_applicable", "host_model_evidence_unused"),
])
def test_model_reporting_warns_when_an_app_stops_sending_the_model(writes, latest_without, verdict, reason) -> None:
    from daecore.setup.assurance_provider import ModelEvidenceInspection, ModelReportingProvider

    def observe(writes):
        return ModelReportingProvider(inspector=lambda: ModelEvidenceInspection(
            writes=writes, without_evidence=min(writes, 1), latest_without_evidence=latest_without,
        )).observe(_health(ModelReportingProvider.provider_id))

    result = observe(writes)

    assert (result.verdict.value, result.reason_code) == (verdict, reason)
    if writes:
        assert (result.measures["model_evidence_writes"], result.counts["writes_without_model_evidence"]) == (3, 1)
        # More recent writes in the window is not changed health.
        busier = observe(9)
        assert (busier.counts, busier.evidence_digest) == (result.counts, result.evidence_digest)


def test_each_agent_app_check_reports_its_own_problem() -> None:
    """Changed agent app files and an app that stopped sending its model each
    show on their own row; the first no longer hides the second."""
    from daecore.setup.assurance_provider import (
        HostInspection,
        HostIntegrationsProvider,
        ModelEvidenceInspection,
        ModelReportingProvider,
    )

    files = HostIntegrationsProvider(inspector=lambda: HostInspection(
        managed_hosts=1, targets=2, drifted_targets=1, customized_targets=0,
        planning_failures=0, identity_digest="b" * 64,
    )).observe(_health(HostIntegrationsProvider.provider_id))
    model = ModelReportingProvider(inspector=lambda: ModelEvidenceInspection(
        writes=2, without_evidence=1, latest_without_evidence=True,
    )).observe(_health(ModelReportingProvider.provider_id))

    assert (files.reason_code, model.reason_code) == ("host_integration_drift", "host_model_evidence_missing")


def test_a_new_write_leaves_model_reportings_pinned_identity_unchanged(tmp_path, monkeypatch) -> None:
    """Model reporting reads recent writes, which move with every call, so it
    pins no files: a new write leaves the identity Doctor checks for it unchanged."""
    from types import SimpleNamespace

    from daecore.assurance_runtime.builtin import build_builtin_catalog
    from daecore.assurance_runtime.provider_set import build_assurance_provider_set
    from daecore.config import ResourcesConfig

    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    catalog = build_builtin_catalog()
    providers = build_assurance_provider_set(
        home=tmp_path, config=SimpleNamespace(index_path=tmp_path / "index.db", resources=ResourcesConfig()),
        master=SimpleNamespace(key=b"k" * 32), ledger=SimpleNamespace(), catalog=catalog,
        checkpoint_engine=SimpleNamespace(), integrity_owner=SimpleNamespace(), workspace_count=0,
    )
    check = providers.campaign.require("host.model-reporting.provider")
    health = catalog.health_contracts["host.model-reporting.health"]
    before = check.identity_digest(health)

    (tmp_path / "mcp_events.jsonl").write_text('{"kind": "write_audit"}\n', encoding="utf-8")

    assert check.identity_digest(health) == before


def test_checks_that_need_doctors_own_thread_ask_for_it(tmp_path, monkeypatch) -> None:
    """Doctor runs most checks beside each other. The model checks start probe processes that only
    its own thread can stop on Ctrl-C, and Health records and Backups and restore use the caller's
    shared health records and backup engine, so those four ask to run on Doctor's own thread."""
    from types import SimpleNamespace

    from daecore.assurance_runtime.builtin import build_builtin_catalog
    from daecore.assurance_runtime.provider_set import build_assurance_provider_set
    from daecore.config import ResourcesConfig

    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    providers = build_assurance_provider_set(
        home=tmp_path, config=SimpleNamespace(index_path=tmp_path / "index.db", resources=ResourcesConfig()),
        master=SimpleNamespace(key=b"k" * 32), ledger=SimpleNamespace(), catalog=build_builtin_catalog(),
        checkpoint_engine=SimpleNamespace(), integrity_owner=SimpleNamespace(), workspace_count=0,
    )

    on_caller = {
        provider_id for provider_id in providers.campaign.ids()
        if getattr(providers.campaign.require(provider_id), "on_caller", False)
    }

    assert on_caller == {
        "models.acceleration.provider", "models.inference.provider",
        "monitoring.repair.provider", "recovery.checkpoints.provider",
    }


def test_only_checks_of_files_written_from_outside_watch_them(tmp_path, monkeypatch) -> None:
    """A check re-runs when a file it judged changes. Only a check that reads the
    file itself, of files a person or setup writes, watches them. The service
    rewrites its health records, logs, task results and memory store all the time,
    so watching those would re-run their checks on every pass; and a check that
    judges the running service's report would re-run on a report made before the
    change."""
    from types import SimpleNamespace

    from daecore.assurance_runtime.builtin import build_builtin_catalog
    from daecore.assurance_runtime.provider_set import build_assurance_provider_set
    from daecore.config import ResourcesConfig

    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    providers = build_assurance_provider_set(
        home=tmp_path, config=SimpleNamespace(index_path=tmp_path / "index.db", resources=ResourcesConfig()),
        master=SimpleNamespace(key=b"k" * 32), ledger=SimpleNamespace(), catalog=build_builtin_catalog(),
        checkpoint_engine=SimpleNamespace(), integrity_owner=SimpleNamespace(), workspace_count=0,
    )

    watching = {
        provider_id for provider_id in providers.observations.ids()
        if getattr(providers.observations.require(provider_id), "evidence_changed_at", None) is not None
    }

    assert watching == {
        "background.labeling.provider", "host.integrations.provider", "index.retrieval.provider",
        "runtime.settings.provider",
    }


def test_model_evidence_reads_only_writes_from_hosts_that_send_the_model(tmp_path) -> None:
    from daecore.setup.assurance_provider import inspect_model_evidence

    rows = [
        {"kind": "write_audit", "requester": "codex-mcp-client", "attribution_source": "host_reported"},
        {"kind": "write_audit", "requester": "claude-code", "attribution_source": "caller_declared"},
        # A row written before writes recorded their attribution says nothing.
        {"kind": "write_audit", "requester": "codex-mcp-client"},
        {"kind": "read_audit", "requester": "codex-mcp-client"},
        {"kind": "write_audit", "requester": "codex-mcp-client", "attribution_source": "caller_declared"},
    ]
    (tmp_path / "mcp_events.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows) + "not json\n", encoding="utf-8")

    inspection = inspect_model_evidence(tmp_path)

    assert (inspection.writes, inspection.without_evidence, inspection.latest_without_evidence) == (2, 1, True)
    assert inspect_model_evidence(tmp_path / "absent").writes == 0


def test_unreadable_model_evidence_does_not_mean_no_app_has_written(tmp_path, monkeypatch):
    from daecore.setup.assurance_provider import ModelReportingProvider

    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    protected = tmp_path / "protected"
    protected.write_bytes(b'not a log')
    (tmp_path / "mcp_events.jsonl").hardlink_to(protected)
    check = ModelReportingProvider()
    result = check.observe(_health(check.provider_id))
    assert (result.verdict.value, result.reason_code) == ("warn", "host_model_evidence_unavailable")
    assert "model_evidence_writes" not in result.measures


def test_owned_hosts_is_a_marker_fact_shared_by_doctor_and_the_daemon(monkeypatch) -> None:
    """A host is managed when one of its artifacts carries Daecore's marker,
    current or not; a host whose root merely exists, or whose plan failed,
    is not. The daemon's sandbox recognition reads the same fact."""
    from types import SimpleNamespace

    from daecore.setup import assurance_provider
    from daecore.setup.hosts import host_sandboxes
    from daecore.setup.merge.types import MergeAction

    def plan(host, *actions, error=None, retires=None):
        return SimpleNamespace(
            host=host,
            planning_error=error,
            items=[SimpleNamespace(merge_plan=SimpleNamespace(action=a), retires=retires) for a in actions],
        )

    plans = [
        plan("claude", MergeAction.NOOP, MergeAction.CREATE),
        plan("cursor", MergeAction.CREATE, MergeAction.MERGE_KEYS),
        plan("codex", MergeAction.STALE_REFRESH),
        plan("copilot", error="template missing"),
    ]

    assert assurance_provider.owned_hosts(plans) == frozenset({"claude", "codex"})
    assert assurance_provider.owned_hosts(
        [plan("codex", MergeAction.CUSTOMIZED)],
    ) == frozenset({"codex"})
    assert assurance_provider.owned_hosts(
        [plan("codex", MergeAction.ORPHAN_FILE_NO_MARKER)],
    ) == frozenset()
    # Removing what an earlier version left in a file no row declares is
    # cleanup; it does not make the host managed.
    assert assurance_provider.owned_hosts(
        [plan("codex", MergeAction.STALE_REFRESH, retires=object())],
    ) == frozenset()

    from daecore.setup import hosts
    from daecore.setup import plan as host_planning

    monkeypatch.setattr(hosts, "host_sandboxes", lambda names: host_sandboxes(names, platform="nt"))
    monkeypatch.setattr(host_planning, "build_plan", lambda **_kwargs: plans)
    assert assurance_provider.managed_host_sandboxes() == host_sandboxes(["claude", "codex"], platform="nt")

    monkeypatch.setattr(
        host_planning, "build_plan",
        lambda **_kwargs: [plan("codex", MergeAction.CREATE)],
    )
    assert assurance_provider.managed_host_sandboxes() == ()


def test_retrieval_source_coverage_requires_a_file_row_for_the_same_passages_and_owner() -> None:
    from contextlib import closing

    from daecore.storage.index.file_ledger import (
        LedgerFile,
        init_file_ledger,
        passage_faults,
        write_files,
    )

    with closing(sqlite3.connect(':memory:')) as conn:
        conn.execute('CREATE TABLE chunks (workspace_id, source_path, memory_id, origin, source, origin_subtype)')
        conn.execute("INSERT INTO chunks VALUES ('w1', 'a.md', NULL, 'declared', 'docs', NULL)")
        init_file_ledger(conn)
        row = LedgerFile('w1', 'a.md', 'declared', 'docs', stored_lane='declared', stored_source_name='docs',
                         stored_fingerprint='a' * 64, stored_reader='reader', passage_count=1, verdict='indexed',
                         reason='parsed', verdict_fingerprint='a' * 64, verdict_reader='reader')
        assert list(passage_faults(conn)) == ['w1: a.md has 1 passages, its row records 0']
        write_files(conn, [row])
        assert not list(passage_faults(conn))
        conn.execute("UPDATE chunks SET source='other'")
        assert list(passage_faults(conn)) == ['w1: a.md has passages built under another owner than its row records']
        conn.execute('DELETE FROM chunks')
        assert list(passage_faults(conn)) == ['w1: a.md has 0 passages, its row records 1']


def test_retrieval_functional_probe_executes_keyword_and_uncached_dense_lanes(native_text_searcher) -> None:
    import struct

    from daecore.retrieval.assurance_provider import _functional_retrieval_probe
    from tests.retrieval.test_unique_text_ranking import _put

    _put(native_text_searcher, 'probe.md', 'assurance probe token')
    connection = native_text_searcher.conn
    assert _functional_retrieval_probe(connection) == (2, 0)
    assert native_text_searcher._dense_retrieve([1., 0., 0.], 1)
    # Assurance must inspect stored bytes even when a healthy vector was cached.
    connection.execute('UPDATE vec_chunks SET embedding_ref=?',
                       (connection.payloads.stage(struct.pack('<f', float('nan')) + bytes(3)),))
    connection.commit()
    assert _functional_retrieval_probe(connection) == (2, 1)
    pages = connection.execute("SELECT name,page,length FROM lexical_pages WHERE name LIKE '%.term'").fetchall()
    assert pages
    for name, page, length in pages:
        connection.execute('UPDATE lexical_pages SET reference=? WHERE name=? AND page=?',
                           (connection.payloads.stage(bytes(length)), name, page))
    connection.commit()
    assert _functional_retrieval_probe(connection) == (2, 2)


def test_retrieval_functional_probe_searches_saved_memory_when_no_workspace_is_indexed(native_text_searcher) -> None:
    """A memory-only installation has no passages to sample; the probe searches a saved memory instead of none."""
    import struct

    from daecore.memory.index_projection import record_to_chunk
    from daecore.memory.records.contracts import memory_id
    from daecore.memory.records.schema import MemoryRecord
    from daecore.retrieval.assurance_provider import _functional_retrieval_probe
    from daecore.storage.index import chunk_projection

    connection = native_text_searcher.conn
    assert _functional_retrieval_probe(connection) == (0, 0)
    record = MemoryRecord(id=memory_id('a saved memory the probe searches'), content='a saved memory the probe searches')
    chunk_projection.upsert_memory_chunk(connection, chunk=record_to_chunk(record), embedding=[1., 0., 0.], now_epoch=1)
    connection.commit()
    assert _functional_retrieval_probe(connection) == (2, 0)
    connection.execute('UPDATE vec_chunks SET embedding_ref=?',
                       (connection.payloads.stage(struct.pack('<f', float('nan')) + bytes(3)),))
    connection.commit()
    assert _functional_retrieval_probe(connection) == (2, 1)


@pytest.mark.parametrize('workspace', [None, 'a'])
def test_probe_uses_the_stored_quantized_vector_and_nullable_workspace(native_text_searcher, workspace):
    from daecore.retrieval.assurance_provider import _functional_retrieval_probe
    from tests.retrieval.test_unique_text_ranking import _put

    _put(native_text_searcher, 'probe.md', 'quantized probe evidence', workspace='a',
         vector=(0.12345, 0.87654, -0.00432))
    if workspace is None:
        native_text_searcher.conn.execute('UPDATE chunks SET workspace_id=NULL')
        native_text_searcher.conn.commit()
    assert _functional_retrieval_probe(native_text_searcher.conn) == (2, 0)


def test_stored_full_dimension_quantization_preserves_the_probe_self_cosine(tmp_path):
    from types import SimpleNamespace

    import numpy as np

    from daecore.retrieval.assurance_provider import _functional_retrieval_probe
    from daecore.storage.index import chunk_projection, connections
    from tests.retrieval.test_unique_text_ranking import _put

    connection = connections.open_db(tmp_path / 'quantized.db')
    try:
        chunk_projection.init_schema(connection, embed_dim=768)
        rng = np.random.default_rng(812)
        for number in range(8):
            vector = rng.normal(size=768).astype(np.float32)
            vector /= np.linalg.norm(vector)
            _put(SimpleNamespace(conn=connection), f'{number}.md', f'quantized probe {number}', vector=vector, commit=False)
        connection.commit()
        assert _functional_retrieval_probe(connection) == (2, 0)
    finally:
        connection.close()


def test_probe_reads_a_passage_whose_run_holds_more_words_than_one_lookup_takes(native_text_searcher):
    """A run of Chinese text is one word to the reader and many to the keyword index."""
    from daecore.retrieval.assurance_provider import _functional_retrieval_probe
    from daecore.retrieval.lexical import MAX_TERMS
    from tests.retrieval.test_unique_text_ranking import _put

    _put(native_text_searcher, 'probe.md', ''.join(chr(0x4e00 + index) for index in range(MAX_TERMS * 2)))
    assert _functional_retrieval_probe(native_text_searcher.conn) == (2, 0)


def test_probe_reports_a_typed_dense_integrity_fault(native_text_searcher, monkeypatch):
    from daecore.retrieval import dense
    from daecore.retrieval.assurance_provider import _functional_retrieval_probe
    from daecore.storage.index.errors import SchemaMismatchError
    from tests.retrieval.test_unique_text_ranking import _put

    _put(native_text_searcher, 'probe.md', 'broken dense integrity')
    def broken(*args, **kwargs):
        raise SchemaMismatchError('orphan sign code')
    monkeypatch.setattr(dense, 'retrieve', broken)
    assert _functional_retrieval_probe(native_text_searcher.conn) == (2, 1)


def test_retrieval_assurance_probe_uses_the_same_population_for_selection_and_scoring(native_text_searcher):
    from daecore.retrieval.assurance_provider import _functional_retrieval_probe
    from tests.retrieval.test_unique_text_ranking import _put

    first = _put(native_text_searcher, 'older.md', 'older assurance probe')
    _put(native_text_searcher, 'live.md', 'live assurance probe')
    native_text_searcher.conn.execute('UPDATE chunks SET invalid_at=? WHERE rowid=?', ('2026-09-09', first))
    native_text_searcher.conn.commit()
    assert _functional_retrieval_probe(native_text_searcher.conn) == (2, 0)
