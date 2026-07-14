"""Output-routing contracts for intake, verification, and audit CLI helpers."""
from __future__ import annotations

import argparse
import ast
import io
import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.cli import (
    archon_commands,
    data,
    event_commands,
    exit_codes,
    salience_commands,
    schema_commands,
    verify_commands,
)


def test_archon_json_preserves_serialization_through_data_emitter(
    monkeypatch, capsys,
) -> None:
    emitted: list[str] = []
    monkeypatch.setattr(data, "emit", emitted.append)
    timestamp = datetime(2026, 7, 13, 12, 30, tzinfo=UTC)

    archon_commands._emit(
        argparse.Namespace(format="json"),
        {"ok": True, "timestamp": timestamp},
    )

    assert json.loads(emitted[0]) == {
        "ok": True,
        "timestamp": "2026-07-13 12:30:00+00:00",
    }
    assert capsys.readouterr() == ("", "")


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


def test_schema_noop_captured_is_one_timed_verdict(tmp_path, monkeypatch, capsys) -> None:
    from daecore import storage

    path = tmp_path / "index.db"
    conn = storage.open_db(path)
    storage.set_meta(conn, "schema_version", str(storage.SCHEMA_VERSION))
    conn.commit()
    conn.close()
    monkeypatch.setattr(
        schema_commands,
        "_load_config",
        lambda _args: SimpleNamespace(index_path=str(path)),
    )

    assert schema_commands.cmd_migrate_schema(argparse.Namespace(config=None)) == 0

    rendered = capsys.readouterr().out
    assert "schema already current" in rendered
    assert "0.0s" in rendered
    assert "lifecycle:" not in rendered


def test_schema_noop_tty_is_one_timed_verdict(tmp_path, monkeypatch) -> None:
    from daecore import storage

    class _TtyBuffer(io.StringIO):
        encoding = "utf-8"

        def isatty(self) -> bool:
            return True

    output = _TtyBuffer()
    path = tmp_path / "index.db"
    conn = storage.open_db(path)
    storage.set_meta(conn, "schema_version", str(storage.SCHEMA_VERSION))
    conn.commit()
    conn.close()
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setattr(
        schema_commands,
        "sys",
        SimpleNamespace(stdout=output, stderr=_TtyBuffer()),
    )
    monkeypatch.setattr(
        schema_commands,
        "_load_config",
        lambda _args: SimpleNamespace(index_path=str(path)),
    )

    assert schema_commands.cmd_migrate_schema(argparse.Namespace(config=None)) == 0

    rendered = output.getvalue()
    assert "schema already current" in rendered
    assert "0.0s" in rendered
    assert "lifecycle:" not in rendered
    assert "\x1b[" not in rendered


def test_archon_typed_confirmation_is_stderr_chrome(
    monkeypatch, capsys, tmp_path,
) -> None:
    stdin = SimpleNamespace(
        isatty=lambda: True,
        readline=lambda: "wrong sentence\n",
    )
    monkeypatch.setattr(archon_commands.sys, "stdin", stdin)
    (tmp_path / "meta.enc").write_bytes(b"preflight-present")
    monkeypatch.setattr(
        archon_commands,
        "_resolve_master_key",
        lambda _home: b"k" * 32,
    )

    code = archon_commands.cmd_breach_acknowledge(
        SimpleNamespace(
            acknowledge_breach=True,
            reason="operator reviewed incident",
            non_interactive=False,
            confirm_sentence=None,
            format="markdown",
            home=str(tmp_path),
        )
    )

    captured = capsys.readouterr()
    assert code == exit_codes.USAGE
    assert "lifecycle: daecore archon acknowledge" in captured.out
    assert "Cancelled — breach remains locked" in captured.out
    assert "type 'I understand this acknowledges potential tampering" in captured.err
    assert "archon command refused" in captured.err
    assert "fix: daecore archon --help" in captured.err
    assert "ERROR:" not in captured.err


@pytest.mark.parametrize(
    ("handler", "args"),
    [
        (
            archon_commands.cmd_feedback_submit,
            SimpleNamespace(
                kind="general",
                source="operator",
                content="feedback",
                target_memory_id=None,
                project_id=None,
                format="json",
            ),
        ),
        (
            verify_commands.cmd_verify_inclusion,
            SimpleNamespace(
                decision_id="missing",
                against=None,
                segment=None,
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
    ids=["feedback-submit", "verify-inclusion", "verify-anchor"],
)
def test_missing_audit_store_names_install_prerequisite(
    tmp_path, capsys, handler, args,
) -> None:
    args.home = str(tmp_path)

    code = handler(args)

    assert code == exit_codes.USAGE
    payload = json.loads(capsys.readouterr().out)
    assert "daecore install" in payload["error"]


def test_schema_rebuild_diagnostic_uses_term_shape(
    tmp_path, monkeypatch, capsys,
) -> None:
    from daecore import storage

    path = tmp_path / "index.db"
    conn = storage.open_db(path)
    storage.set_meta(conn, "schema_version", "11")
    conn.commit()
    conn.close()
    monkeypatch.setattr(
        schema_commands,
        "_load_config",
        lambda _args: SimpleNamespace(index_path=str(path)),
    )

    code = schema_commands.cmd_migrate_schema(argparse.Namespace(config=None))

    captured = capsys.readouterr()
    assert code == schema_commands.NEEDS_REBUILD
    assert "no in-place path" in captured.out
    assert "fix: daecore refresh" in captured.out
    assert "daecore migrate-schema:" not in captured.err
    assert "ERROR:" not in captured.err


def test_schema_migration_failure_keeps_data_and_chrome_separate(
    tmp_path, monkeypatch, capsys,
) -> None:
    from daecore import storage
    from daecore.storage import corpus_migrations
    from daecore.storage.migrations import MigrationError

    path = tmp_path / "index.db"
    conn = storage.open_db(path)
    storage.set_meta(conn, "schema_version", "13")
    conn.commit()
    conn.close()
    monkeypatch.setattr(
        schema_commands,
        "_load_config",
        lambda _args: SimpleNamespace(index_path=str(path)),
    )
    monkeypatch.setattr(
        corpus_migrations,
        "migrate_corpus_schema",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(MigrationError("disk full")),
    )

    code = schema_commands.cmd_migrate_schema(argparse.Namespace(config=None))

    captured = capsys.readouterr()
    assert code == exit_codes.FAILED
    assert "lifecycle: daecore migrate-schema" in captured.out
    assert "schema migration failed" in captured.out
    assert "disk full" in captured.out
    assert "fix: daecore refresh" in captured.out
    assert "Failed — schema remains unchanged" in captured.out
    assert "ERROR:" not in captured.err


def test_owned_cli_modules_have_no_direct_output_calls() -> None:
    cli_root = Path(__file__).resolve().parents[2] / "src" / "daecore" / "cli"
    owned = (
        "absorb_commands.py",
        "archon_commands.py",
        "event_commands.py",
        "schema_commands.py",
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
