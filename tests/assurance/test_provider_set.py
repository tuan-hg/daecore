from __future__ import annotations

from types import SimpleNamespace

import pytest

from daecore.config import ResourcesConfig


@pytest.mark.parametrize('reserve', [0, 96])
def test_production_provider_set_exactly_matches_the_compiled_catalog(tmp_path, reserve) -> None:
    from daecore.assurance_runtime.builtin import build_builtin_catalog
    from daecore.assurance_runtime.provider_set import build_assurance_provider_set
    from daecore.inference.memory_budget import gpu_reserve_mb
    from daecore.observability.assurance_provider import EventSchemaCampaignProvider

    catalog = build_builtin_catalog()
    integrity_owner = SimpleNamespace()
    providers = build_assurance_provider_set(
        home=tmp_path,
        config=SimpleNamespace(resources=ResourcesConfig(reserve), index_path=tmp_path / "index.db"),
        master=SimpleNamespace(key=b"k" * 32),
        ledger=SimpleNamespace(),
        catalog=catalog,
        checkpoint_engine=SimpleNamespace(),
        integrity_owner=integrity_owner,
        workspace_count=0,
    )

    assert gpu_reserve_mb() == reserve
    assert providers.observations.ids() == catalog.provider_ids
    assert providers.campaign.ids() == catalog.provider_ids
    assert providers.integrity is integrity_owner
    assert isinstance(
        providers.campaign.require("observability.event-schema.provider"),
        EventSchemaCampaignProvider,
    )


def test_without_settings_the_acceleration_probe_never_runs(tmp_path, monkeypatch) -> None:
    from daecore.assurance.providers import ObservationUnavailable
    from daecore.assurance_runtime.builtin import build_builtin_catalog
    from daecore.assurance_runtime.provider_set import build_assurance_provider_set
    from tests.assurance.test_execution_profile_findings import _accel_status, _seed_profile, _timed
    from tests.assurance.test_feature_providers import _health

    _seed_profile(tmp_path, monkeypatch)
    _timed()
    monkeypatch.setattr(
        "daecore.inference.accelerator.detect_accelerator_status",
        lambda: _accel_status(("WebGpuExecutionProvider", "CPUExecutionProvider")),
    )
    monkeypatch.setattr(
        "daecore.inference.accelerator.verify_runtime_provider",
        lambda *_args, **_kwargs: pytest.fail("the execution probe must not run"),
    )
    providers = build_assurance_provider_set(
        home=tmp_path,
        config=None,
        master=SimpleNamespace(key=b"k" * 32),
        ledger=SimpleNamespace(),
        catalog=build_builtin_catalog(),
        checkpoint_engine=SimpleNamespace(),
        integrity_owner=SimpleNamespace(),
        workspace_count=0,
    )
    acceleration = providers.observations.require("models.acceleration.provider")

    # Discovery still reports; only the probe that needs the reserve is unavailable.
    assert acceleration.observe(_health(acceleration.provider_id)).verdict.value == "pass"
    with pytest.raises(ObservationUnavailable) as raised:
        acceleration.observe_campaign(_health(acceleration.provider_id), None)
    assert raised.value.reason_code == "model_probe_unavailable"


def test_storage_provider_ignores_empty_sqlite_wal_creation(tmp_path) -> None:
    from daecore.assurance_runtime.builtin import build_builtin_catalog
    from daecore.assurance_runtime.provider_set import build_assurance_provider_set

    home = tmp_path / "home"
    store = home / "projects" / "default" / "store.enc"
    store.parent.mkdir(parents=True)
    store.write_bytes(b"encrypted-store")
    catalog = build_builtin_catalog()
    integrity_owner = SimpleNamespace()
    providers = build_assurance_provider_set(
        home=home,
        config=SimpleNamespace(resources=ResourcesConfig(), index_path=home / "index.db"),
        master=SimpleNamespace(key=b"k" * 32),
        ledger=SimpleNamespace(),
        catalog=catalog,
        checkpoint_engine=SimpleNamespace(),
        integrity_owner=integrity_owner,
        workspace_count=0,
    )
    provider = providers.campaign.require("storage.integrity-signals.provider")
    health = catalog.health_contracts["storage.integrity-signals.health"]
    before = provider.plan(health).identity_digest

    store.with_name("store.enc-wal").touch()

    assert provider.plan(health).identity_digest == before


def test_sqlite_wal_identity_keeps_a_linked_empty_sidecar_exact(tmp_path) -> None:
    import os

    from daecore.assurance.campaign import sqlite_wal_identity

    source = tmp_path / "shared-empty"
    wal = tmp_path / "store.enc-wal"
    source.touch()
    os.link(source, wal)

    identity = sqlite_wal_identity(wal)

    assert identity["state"] == "file"
    assert identity["size"] == 0


def test_encryption_subject_is_stable_across_a_real_read_only_open(tmp_path):
    import sqlite3

    from daecore.assurance_runtime.builtin import build_builtin_catalog
    from daecore.assurance_runtime.provider_set import build_assurance_provider_set

    database = tmp_path / 'meta.enc'
    with sqlite3.connect(database) as connection:
        connection.execute('PRAGMA journal_mode=WAL')
        connection.execute('CREATE TABLE evidence (value INTEGER)')
        connection.execute('INSERT INTO evidence VALUES (1)')
    connection.close()
    assert not database.with_name('meta.enc-wal').exists()
    catalog = build_builtin_catalog()
    providers = build_assurance_provider_set(
        home=tmp_path, config=SimpleNamespace(resources=ResourcesConfig(), index_path=tmp_path / 'index.db'),
        master=SimpleNamespace(key=b'k' * 32),
        ledger=SimpleNamespace(), catalog=catalog, checkpoint_engine=SimpleNamespace(),
        integrity_owner=SimpleNamespace(), workspace_count=0,
    )
    provider = providers.campaign.require('storage.encryption.provider')
    health = catalog.health_contracts['storage.encryption.health']
    before = provider.plan(health)
    with sqlite3.connect(database.as_uri() + '?mode=ro', uri=True) as reader:
        assert reader.execute('SELECT value FROM evidence').fetchall() == [(1,)]
        assert database.with_name('meta.enc-wal').stat().st_size == 0
        assert database.with_name('meta.enc-shm').stat().st_size > 0
        after = provider.plan(health)
    reader.close()
    assert before.identity_digest == after.identity_digest
    assert before.work_units == after.work_units


def test_runtime_context_uses_registered_workspaces_independent_of_cwd(
    monkeypatch,
    tmp_path,
) -> None:
    from daecore.assurance_runtime.provider_set import load_assurance_runtime_context

    registered = (tmp_path / "workspace-a").resolve()
    elsewhere = tmp_path / "invocation-directory"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    class Registry:
        def enabled_workspaces(self):
            return (SimpleNamespace(root_path=str(registered)),)

    monkeypatch.setattr("daecore.workspace.registry.load_registry", lambda: Registry())

    context = load_assurance_runtime_context(
        SimpleNamespace(repo_root=tmp_path / "config-fallback"),
    )

    assert context.workspace_count == 1


def test_runtime_context_keeps_unknown_workspace_count_when_registry_is_unreadable(
    monkeypatch,
    tmp_path,
) -> None:
    from daecore.assurance_runtime.provider_set import load_assurance_runtime_context

    configured = tmp_path / "configured-root"
    monkeypatch.setattr(
        "daecore.workspace.registry.load_registry",
        lambda: (_ for _ in ()).throw(OSError("registry locked")),
    )

    context = load_assurance_runtime_context(SimpleNamespace(repo_root=configured))

    assert context.workspace_count is None


@pytest.mark.parametrize(('count', 'verdict', 'reason'), [
    (None, 'fail', 'workspace_registry_unavailable'),
    (0, 'not_applicable', 'retrieval_not_initialized'),
    (1, 'fail', 'retrieval_generation_missing'),
])
def test_missing_retrieval_distinguishes_unknown_and_empty_workspace_scope(count, verdict, reason):
    from daecore.assurance_runtime.builtin import build_builtin_catalog
    from daecore.retrieval.assurance_provider.index_check import RetrievalProvider
    from daecore.retrieval.assurance_provider.inspection import RetrievalInspection

    provider = RetrievalProvider(SimpleNamespace(), b'k' * 32, workspace_count=count,
                                 full_inspector=lambda: RetrievalInspection(present=False))
    result = provider.observe_campaign(build_builtin_catalog().health_contracts['index.retrieval.health'], None)
    assert result.verdict.value == verdict and result.reason_code == reason
    assert ('workspaces' in result.counts) == (count is not None)
