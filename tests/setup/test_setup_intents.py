from __future__ import annotations

from tests._helpers.setup import run_host_setup


def test_setup_materializes_optional_capability_defaults(tmp_path, monkeypatch, relay_renderer) -> None:
    from daecore.assurance.intent import ActivationIntent, read_intent_registry
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope
    from daecore.setup import render as render_mod

    user_home = tmp_path / "home"
    codex_home = user_home / ".codex"
    codex_home.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(user_home))
    monkeypatch.setenv("USERPROFILE", str(user_home))
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    monkeypatch.setenv("COPILOT_HOME", str(user_home / ".copilot"))
    monkeypatch.setenv("DAECORE_SETUP_ALLOW_EDITABLE_RUNTIME", "1")
    monkeypatch.setattr(
        render_mod,
        "find_executable",
        lambda name: f"C:/bin/{name}.exe",
    )

    with operation_scope("daecore.cli.setup", initiator=Initiator.CLI):
        assert run_host_setup(["--host", "codex", "--yes"]) == 0

    registry = read_intent_registry(user_home / ".daecore" / "assurance-intent.json")
    assert set(registry.records) == {"host.integrations", "models.acceleration"}
    acceleration = registry.records["models.acceleration"]
    assert acceleration.intent is ActivationIntent.ENABLED
    assert acceleration.source == "setup"
