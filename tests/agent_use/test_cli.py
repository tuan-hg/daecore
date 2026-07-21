from __future__ import annotations

import argparse
import io
import json

from daecore.agent_use.adoption import EVENT_SCHEMA_VERSION, POLICY_VERSION
from daecore.cli import adoption_commands
from daecore.cli.parser import build_parser


class _FakeStdin:
    """Minimal stand-in for ``sys.stdin`` exposing a ``.buffer`` of raw bytes."""

    def __init__(self, data: bytes) -> None:
        self.buffer = io.BytesIO(data)


def _payload() -> bytes:
    return json.dumps(
        {
            "schema_version": EVENT_SCHEMA_VERSION,
            "policy_version": POLICY_VERSION,
            "host_adapter": "claude-code",
            "raw_session_id": "private-session-id",
            "started_at": None,
            "ended_at": "2026-07-20T18:00:00Z",
            "substantive": True,
            "brief_calls": 1,
            "history_calls": 0,
            "decision_calls": 0,
            "constraint_calls": 0,
            "mechanism_calls": 0,
            "procedure_calls": 0,
            "risk_calls": 0,
            "timeline_calls": 0,
            "memory_recall_calls": 0,
            "remember_calls": 0,
            "annotate_calls": 0,
            "supersede_calls": 0,
            "merge_calls": 0,
            "revert_calls": 0,
            "first_daecore_context_call_before_first_material_action": True,
            "lifecycle_action_with_prior_daecore_context_call_count": 0,
            "lifecycle_action_without_prior_daecore_context_call_count": 0,
            "finding_codes": [],
        }
    ).encode()


def test_internal_agent_use_commands_never_appear_in_help(monkeypatch, capsys) -> None:
    parser = build_parser()
    parser.print_help()
    ordinary = capsys.readouterr().out
    assert "_adoption-record" not in ordinary
    assert "_adoption-summary" not in ordinary

    monkeypatch.setenv("DAECORE_SHOW_DEV", "1")
    parser = build_parser()
    parser.print_help()
    developer = capsys.readouterr().out
    assert "_adoption-record" not in developer
    assert "_adoption-summary" not in developer

    record_args = parser.parse_args(["_adoption-record"])
    summary_args = parser.parse_args(["_adoption-summary"])
    assert record_args.cmd == "_adoption-record"
    assert summary_args.cmd == "_adoption-summary"
    assert record_args._skip_autonomous_housekeeping is True
    assert summary_args._skip_autonomous_housekeeping is True


def test_recorder_returns_bounded_result_without_session_identity(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(adoption_commands, "home", lambda: tmp_path)
    monkeypatch.setattr(adoption_commands, "_resolve_adoption_key", lambda: b"k" * 32)
    stdout = io.StringIO()

    rc = adoption_commands.record_payload(_payload(), stdout=stdout)

    result = json.loads(stdout.getvalue())
    assert rc == 0
    assert result == {
        "schema_version": adoption_commands.RESULT_SCHEMA_VERSION,
        "ok": True,
        "disposition": "inserted",
        "retained_sessions": 1,
    }
    assert "private-session-id" not in stdout.getvalue()


def test_recorder_failure_is_typed_and_content_free(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(adoption_commands, "home", lambda: tmp_path)
    monkeypatch.setattr(adoption_commands, "_resolve_adoption_key", lambda: b"k" * 32)
    stdout = io.StringIO()

    rc = adoption_commands.record_payload(b'{"raw_session_id":"private-session-id"}', stdout=stdout)

    result = json.loads(stdout.getvalue())
    assert rc != 0
    assert result["ok"] is False
    assert result["code"] == "invalid-event"
    assert "private-session-id" not in stdout.getvalue()


def test_recorder_rejects_non_utf8_session_identity_as_invalid_event(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(adoption_commands, "home", lambda: tmp_path)
    monkeypatch.setattr(adoption_commands, "_resolve_adoption_key", lambda: b"k" * 32)
    event = json.loads(_payload())
    event["raw_session_id"] = "\ud800"
    stdout = io.StringIO()

    rc = adoption_commands.record_payload(
        json.dumps(event, ensure_ascii=True).encode("ascii"),
        stdout=stdout,
    )

    result = json.loads(stdout.getvalue())
    assert rc != 0
    assert result["ok"] is False
    assert result["code"] == "invalid-event"


def test_recorder_default_stdout_follows_current_stream(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(adoption_commands, "home", lambda: tmp_path)
    monkeypatch.setattr(adoption_commands, "_resolve_adoption_key", lambda: b"k" * 32)
    current_stdout = io.StringIO()
    monkeypatch.setattr(adoption_commands.sys, "stdout", current_stdout)

    rc = adoption_commands.record_payload(_payload())

    assert rc == 0
    assert json.loads(current_stdout.getvalue())["ok"] is True


def test_cmd_adoption_record_reads_stdin_and_emits_result(tmp_path, monkeypatch) -> None:
    # The WIRED seam: cmd_adoption_record -> _stdin_bytes(sys.stdin.buffer) ->
    # record_payload -> real sys.stdout. record_payload is covered above with an
    # explicit stream; this proves the actual command reads stdin bytes and
    # emits its result line on the live stdout the JS spawnSync bridge parses.
    monkeypatch.setattr(adoption_commands, "home", lambda: tmp_path)
    monkeypatch.setattr(adoption_commands, "_resolve_adoption_key", lambda: b"k" * 32)
    monkeypatch.setattr(adoption_commands.sys, "stdin", _FakeStdin(_payload()))
    out = io.StringIO()
    monkeypatch.setattr(adoption_commands.sys, "stdout", out)

    rc = adoption_commands.cmd_adoption_record(argparse.Namespace())

    assert rc == 0
    assert json.loads(out.getvalue())["ok"] is True
    assert "private-session-id" not in out.getvalue()


def test_cmd_adoption_record_rejects_oversize_stdin(tmp_path, monkeypatch) -> None:
    # _stdin_bytes reads _MAX_STDIN_BYTES + 1 so record_payload's >MAX guard can
    # fire; the wired command must surface that as a typed content-free failure.
    monkeypatch.setattr(adoption_commands, "home", lambda: tmp_path)
    monkeypatch.setattr(adoption_commands, "_resolve_adoption_key", lambda: b"k" * 32)
    oversize = b"x" * (adoption_commands._MAX_STDIN_BYTES + 100)
    monkeypatch.setattr(adoption_commands.sys, "stdin", _FakeStdin(oversize))
    out = io.StringIO()
    monkeypatch.setattr(adoption_commands.sys, "stdout", out)

    rc = adoption_commands.cmd_adoption_record(argparse.Namespace())

    assert rc != 0
    assert json.loads(out.getvalue())["ok"] is False
