from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace


def test_production_provider_set_exactly_matches_the_compiled_catalog(tmp_path) -> None:
    from daecore.assurance.builtin import build_builtin_catalog
    from daecore.assurance.provider_set import build_assurance_provider_set
    from daecore.observability.assurance_provider import EventSchemaDeepProvider

    class Registry:
        def ids(self):
            return ()

    catalog = build_builtin_catalog()
    providers = build_assurance_provider_set(
        home=tmp_path,
        config=SimpleNamespace(index_path=tmp_path / "index.db"),
        key_verdict=SimpleNamespace(key=b"k" * 32),
        ledger=SimpleNamespace(),
        catalog=catalog,
        repair_registry=Registry(),
        checkpoint_engine=SimpleNamespace(),
        workspace_roots=(Path(tmp_path),),
        workspace_count=0,
    )

    assert providers.observations.ids() == catalog.provider_ids
    assert providers.deep.ids() == catalog.provider_ids
    assert isinstance(
        providers.deep.require("observability.event-schema.provider"),
        EventSchemaDeepProvider,
    )


def test_runtime_context_uses_registered_workspaces_independent_of_cwd(
    monkeypatch,
    tmp_path,
) -> None:
    from daecore.assurance.provider_set import load_assurance_runtime_context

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

    assert context.workspace_roots == (registered,)
    assert context.workspace_count == 1


def test_runtime_context_uses_configured_root_when_registry_is_unreadable(
    monkeypatch,
    tmp_path,
) -> None:
    from daecore.assurance.provider_set import load_assurance_runtime_context

    configured = tmp_path / "configured-root"
    monkeypatch.setattr(
        "daecore.workspace.registry.load_registry",
        lambda: (_ for _ in ()).throw(OSError("registry locked")),
    )

    context = load_assurance_runtime_context(SimpleNamespace(repo_root=configured))

    assert context.workspace_roots == (configured,)
    assert context.workspace_count == 0
