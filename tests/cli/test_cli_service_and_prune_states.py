"""Narrow state evidence for CLI leaves that otherwise lack handler tests."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from daecore.cli import exit_codes


def _prune_action(tmp_path):
    return SimpleNamespace(
        path=tmp_path / "stale-backup",
        kind="backup",
        bytes=17,
        reason="superseded",
    )


def test_prune_empty_and_preview_states_do_not_delete(monkeypatch, tmp_path, capsys):
    from daecore.cli import prune_commands

    monkeypatch.setattr(prune_commands, "home", lambda: tmp_path)
    monkeypatch.setattr(prune_commands, "plan_prune", lambda _home: [])
    monkeypatch.setattr(
        prune_commands,
        "execute_prune",
        lambda _actions: pytest.fail("empty state must not execute"),
    )
    assert prune_commands.cmd_prune(SimpleNamespace(apply=False)) == exit_codes.OK
    output = capsys.readouterr().out
    assert "nothing to prune" in output
    assert "lifecycle:" not in output
    assert "0.0s" in output

    action = _prune_action(tmp_path)
    monkeypatch.setattr(prune_commands, "plan_prune", lambda _home: [action])
    assert prune_commands.cmd_prune(SimpleNamespace(apply=False)) == exit_codes.OK
    output = capsys.readouterr().out
    assert "re-run with --apply" in output
    assert "lifecycle:" not in output
    assert not action.path.exists()


def test_prune_apply_executes_the_planned_artifacts(monkeypatch, tmp_path, capsys):
    from daecore.cli import prune_commands

    action = _prune_action(tmp_path)
    monkeypatch.setattr(prune_commands, "home", lambda: tmp_path)
    monkeypatch.setattr(prune_commands, "plan_prune", lambda _home: [action])
    monkeypatch.setattr(
        prune_commands,
        "execute_prune",
        lambda actions: {
            "deleted": len(actions),
            "skipped": 0,
            "bytes_reclaimed": sum(item.bytes for item in actions),
        },
    )

    assert prune_commands.cmd_prune(SimpleNamespace(apply=True)) == exit_codes.OK
    output = capsys.readouterr().out
    assert "pruned 1" in output
    assert output.count("lifecycle: Storage cleanup") == 1
    assert output.count("  Success! —") == 1


@pytest.mark.parametrize(
    "failure",
    [OSError("prune disk unavailable"), KeyboardInterrupt()],
    ids=["external-failure", "interrupt"],
)
def test_prune_failure_reaches_shared_dispatch_boundary(
    monkeypatch, tmp_path, failure,
):
    from daecore.cli import prune_commands

    monkeypatch.setattr(prune_commands, "home", lambda: tmp_path)
    monkeypatch.setattr(
        prune_commands,
        "plan_prune",
        lambda _home: (_ for _ in ()).throw(failure),
    )

    with pytest.raises(type(failure), match=str(failure) or None):
        prune_commands.cmd_prune(SimpleNamespace(apply=True))
