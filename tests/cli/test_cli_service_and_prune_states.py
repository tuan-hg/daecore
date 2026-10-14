"""Narrow state evidence for CLI leaves that otherwise lack handler tests."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from daecore import exit_codes
from daecore.storage.janitor import PrunePlan
from tests.term.shape import closing_verdicts


def _prune_action(tmp_path):
    from daecore.storage.janitor import PruneAction

    return PruneAction(
        path=tmp_path / "stale-backup",
        kind="backup",
        bytes=17,
        reason="superseded",
    )


def test_prune_empty_and_preview_states_do_not_delete(monkeypatch, tmp_path, capsys):
    from daecore.cli.commands import prune as prune_commands

    monkeypatch.setattr(prune_commands, "home", lambda: tmp_path)
    monkeypatch.setattr(prune_commands, "plan_prune", lambda _home, **_scope: PrunePlan())
    monkeypatch.setattr(
        prune_commands,
        "execute_prune",
        lambda _actions: pytest.fail("empty state must not execute"),
    )
    assert prune_commands.cmd_prune(SimpleNamespace(apply=False)) == exit_codes.OK
    output = capsys.readouterr().out
    assert "Nothing to prune" in output
    assert "  Clean up storage\n" not in output
    assert "0.0s" in output

    action = _prune_action(tmp_path)
    monkeypatch.setattr(prune_commands, "plan_prune", lambda _home, **_scope: PrunePlan([action]))
    assert prune_commands.cmd_prune(SimpleNamespace(apply=False)) == exit_codes.OK
    output = capsys.readouterr().out
    assert "re-run with --apply" in output
    assert "  Clean up storage\n" not in output
    assert not action.path.exists()


def test_prune_apply_executes_the_planned_artifacts(monkeypatch, tmp_path, capsys):
    from daecore.cli.commands import prune as prune_commands

    action = _prune_action(tmp_path)
    monkeypatch.setattr(prune_commands, "home", lambda: tmp_path)
    monkeypatch.setattr(prune_commands, "plan_prune", lambda _home, **_scope: PrunePlan([action]))
    monkeypatch.setattr(
        prune_commands,
        "execute_prune",
        lambda actions, **_owners: {
            "deleted": len(actions),
            "skipped": 0,
            "bytes_reclaimed": sum(item.bytes for item in actions),
        },
    )

    assert prune_commands.cmd_prune(SimpleNamespace(apply=True)) == exit_codes.OK
    output = capsys.readouterr().out
    assert "pruned 1" in output
    assert output.count("Clean up storage") == 1
    assert sum(v.startswith("Complete —") for v in closing_verdicts(output)) == 1


@pytest.mark.parametrize(
    "failure",
    [OSError("prune disk unavailable"), KeyboardInterrupt()],
    ids=["external-failure", "interrupt"],
)
def test_prune_failure_reaches_shared_dispatch_boundary(
    monkeypatch, tmp_path, failure,
):
    from daecore.cli.commands import prune as prune_commands

    monkeypatch.setattr(prune_commands, "home", lambda: tmp_path)
    monkeypatch.setattr(
        prune_commands,
        "plan_prune",
        lambda _home, **_scope: (_ for _ in ()).throw(failure),
    )

    with pytest.raises(type(failure), match=str(failure) or None):
        prune_commands.cmd_prune(SimpleNamespace(apply=True))


@pytest.mark.usefixtures('artifact_prune_authority')
def test_prune_uses_the_configured_index_and_recovers_interrupted_work(tmp_path, monkeypatch, capsys):
    from daecore import config
    from daecore.cli.commands import prune as prune_commands

    index = tmp_path / 'indexes' / 'corpus.db'
    index.parent.mkdir()
    rejected = index.with_name('corpus.db.gen-0001.quarantined-1700000000000000000')
    rejected.write_bytes(b'rejected generation')
    orphan = tmp_path / 'work' / ('snapshot-' + 'a' * 32)
    orphan.mkdir(parents=True)
    diagnostics = tmp_path / 'update-errors'
    diagnostics.mkdir()
    logs = [diagnostics / f'failure-{index:020d}.log' for index in range(7)]
    for number, log in enumerate(logs):
        log.write_text(f'failure {number}')
    monkeypatch.setattr(prune_commands, 'home', lambda: tmp_path)
    monkeypatch.setattr(config, 'load_config', lambda: SimpleNamespace(index_path=index))
    assert prune_commands.cmd_prune(SimpleNamespace(apply=False)) == exit_codes.OK
    assert str(rejected) in capsys.readouterr().out
    assert rejected.read_bytes() == b'rejected generation' and orphan.exists()
    assert all(log.exists() for log in logs)
    assert prune_commands.cmd_prune(SimpleNamespace(apply=True)) == exit_codes.OK
    assert not rejected.exists() and not orphan.exists()
    assert set(diagnostics.glob('*.log')) == set(logs[-5:])


def test_a_bounded_prune_preview_reports_partial_inspection_instead_of_failure(tmp_path, monkeypatch, capsys):
    from daecore.cli.commands import prune as prune_commands
    from daecore.work import WorkResult

    monkeypatch.setattr(prune_commands, 'home', lambda: tmp_path)
    monkeypatch.setattr(prune_commands, 'plan_prune', lambda *_args, **_kwargs: PrunePlan(
        outcomes=(WorkResult(tmp_path, 'deferred', 'more backup sets remain to inspect'),),
    ))
    assert prune_commands.cmd_prune(SimpleNamespace(apply=False)) == exit_codes.PARTIAL
    assert 'more backup sets remain to inspect' in capsys.readouterr().err
