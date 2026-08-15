"""Output-routing contracts for intake, verification, and audit CLI helpers."""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.cli import (
    data,
    event_commands,
    exit_codes,
    salience_commands,
    verify_commands,
)


def test_verify_json_error_uses_data_emitter_without_chrome(
    monkeypatch, capsys,
) -> None:
    emitted: list[object] = []
    monkeypatch.setattr(data, "emit_json", emitted.append)

    verify_commands._emit_error(
        argparse.Namespace(format="json"),
        "keystore locked",
    )

    assert emitted == [{"ok": False, "error": "keystore locked"}]
    assert capsys.readouterr() == ("", "")


def test_verify_events_json_uses_data_emitter(monkeypatch, capsys) -> None:
    report = SimpleNamespace(
        ok=True,
        to_dict=lambda: {"ok": True, "records_checked": 0},
    )
    emitted: list[object] = []
    monkeypatch.setattr(event_commands, "verify_event_logs", lambda _root: report)
    monkeypatch.setattr(data, "emit_json", emitted.append)

    code = event_commands.cmd_verify_events(
        argparse.Namespace(home=None, format="json")
    )

    assert code == exit_codes.OK
    assert emitted == [{"ok": True, "records_checked": 0}]
    assert capsys.readouterr() == ("", "")


def test_salience_markdown_uses_plain_data_emitter(monkeypatch, capsys) -> None:
    emitted: list[str] = []
    monkeypatch.setattr(salience_commands.salience_audit, "read_entries", lambda **_kw: [])
    monkeypatch.setattr(data, "emit", lambda value, **_kw: emitted.append(value))

    code = salience_commands.cmd_inspect_salience(
        SimpleNamespace(
            aging=False,
            proposed=False,
            relay_skips=False,
            salience_limit=None,
            format="markdown",
        )
    )

    assert code == exit_codes.OK
    assert emitted == ["# Salience decisions\n\n_no firing decisions logged yet._\n"]
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize(
    ("handler", "args"),
    [
        (
            verify_commands.cmd_verify_inclusion,
            SimpleNamespace(
                event_id="missing",
                against=None,
                format="json",
            ),
        ),
        (
            verify_commands.cmd_anchor_export,
            SimpleNamespace(
                output="anchor.json",
                to="file",
                format="json",
            ),
        ),
    ],
    ids=["verify-inclusion", "verify-anchor"],
)
def test_missing_assurance_authority_is_an_operational_failure(
    tmp_path, capsys, handler, args,
) -> None:
    args.home = str(tmp_path)

    code = handler(args)

    assert code == exit_codes.FAILED
    payload = json.loads(capsys.readouterr().out)
    assert "assurance authority has not been initialized" in payload["error"]


def test_owned_cli_modules_have_no_direct_output_calls() -> None:
    cli_root = Path(__file__).resolve().parents[2] / "src" / "daecore" / "cli"
    owned = (
        "absorb_commands.py",
        "event_commands.py",
        "salience_commands.py",
        "verify_commands.py",
    )
    offenders: list[str] = []
    for name in owned:
        path = cli_root / name
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if isinstance(node.func, ast.Name) and node.func.id == "print":
                offenders.append(f"{name}:{node.lineno}:print")
                continue
            if not isinstance(node.func, ast.Attribute) or node.func.attr != "write":
                continue
            owner = node.func.value
            if (
                isinstance(owner, ast.Attribute)
                and isinstance(owner.value, ast.Name)
                and owner.value.id == "sys"
                and owner.attr in {"stdout", "stderr"}
            ):
                offenders.append(f"{name}:{node.lineno}:sys.{owner.attr}.write")
    assert not offenders, "direct output calls require classification:\n" + "\n".join(
        offenders
    )
