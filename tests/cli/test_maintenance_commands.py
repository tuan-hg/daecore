from __future__ import annotations

from types import SimpleNamespace

from daecore.cli import exit_codes
from daecore.cli import maintenance_commands as commands
from daecore.cli.parser import build_parser
from daecore.operations.registry import operation_type_for_cli


def _decision():
    fields = {
        "kind": "select-identity",
        "operation_type": "daecore.cli.store.restore",
        "correlation_id": "corr-1",
        "journal_kind": "store-restore-v1",
        "journal_id": "restore-1",
        "disposition": "roll-back",
        "resume_phase": "verifying",
        "evidence_sha256": "a" * 64,
        "reason": "current installation identity matches the frozen identity",
    }
    return SimpleNamespace(
        operation_type=fields["operation_type"],
        reason=fields["reason"],
        as_dict=lambda: dict(fields),
    )


def test_recovery_preview_is_non_mutating_and_returns_drift(
    monkeypatch,
    capsys,
) -> None:
    applied: list[bool] = []
    monkeypatch.setattr(commands, "_load_config", lambda _args: object())
    monkeypatch.setattr(
        commands,
        "recover_offline_maintenance",
        lambda _config, *, apply: applied.append(apply) or _decision(),
    )

    rc = commands.cmd_maintenance_recover(
        SimpleNamespace(apply=False, json=False),
    )

    assert rc == exit_codes.DRIFT
    assert applied == [False]
    rendered = capsys.readouterr().out
    assert "preview only" in rendered
    assert "maintenance recover --apply" in rendered


def test_recovery_apply_reports_verified_completion(monkeypatch, capsys) -> None:
    monkeypatch.setattr(commands, "_load_config", lambda _args: object())
    monkeypatch.setattr(
        commands,
        "recover_offline_maintenance",
        lambda _config, *, apply: _decision(),
    )

    rc = commands.cmd_maintenance_recover(
        SimpleNamespace(apply=True, json=False),
    )

    assert rc == exit_codes.OK
    assert "maintenance recovered" in capsys.readouterr().out


def test_recovery_ambiguity_is_a_normal_refusal(monkeypatch, capsys) -> None:
    from daecore.daemon.maintenance.adjudication import (
        MaintenanceRecoveryAdjudicationError,
    )

    monkeypatch.setattr(commands, "_load_config", lambda _args: object())
    monkeypatch.setattr(
        commands,
        "recover_offline_maintenance",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            MaintenanceRecoveryAdjudicationError("cutover is ambiguous")
        ),
    )

    rc = commands.cmd_maintenance_recover(
        SimpleNamespace(apply=True, json=False),
    )

    assert rc == exit_codes.FAILED
    stderr = capsys.readouterr().err
    assert "maintenance recovery refused" in stderr
    assert "cutover is ambiguous" in stderr
    assert "unexpected error" not in stderr


def test_parser_maps_recovery_preview_and_apply_to_distinct_operations() -> None:
    parser = build_parser()
    preview = parser.parse_args(["maintenance", "recover"])
    apply = parser.parse_args(["maintenance", "recover", "--apply"])

    assert operation_type_for_cli(preview).endswith("maintenance.recover.preview")
    assert operation_type_for_cli(apply).endswith("maintenance.recover.apply")
