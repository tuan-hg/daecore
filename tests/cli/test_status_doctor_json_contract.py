"""Machine contracts for the one-shot status and diagnosis surfaces."""
from __future__ import annotations

import contextlib
import io
import json
from argparse import Namespace
from unittest import mock

import daecore.cli.commands.status as status_command
from daecore import exit_codes, term
from tests._helpers.status import status_snapshot


def _run_json(fn, args):
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        code = fn(args)
    return code, json.loads(buffer.getvalue())


def _status_args(**overrides):
    values = {"json": True, "project_root": None}
    values.update(overrides)
    return Namespace(**values)


def test_status_json_is_one_schema_eleven_snapshot() -> None:
    snapshot = status_snapshot()
    with mock.patch(
        'daecore.cli.commands.status.build_status_snapshot',
        return_value=snapshot,
    ):
        code, payload = _run_json(status_command.cmd_status, _status_args())

    assert code == exit_codes.OK
    expected = json.loads(json.dumps(snapshot.as_dict()))
    assert payload == {
        **expected,
        "schema_version": 11,
        "ok": True,
    }
    assert payload['live_updates'] == {}
    assert "residency" not in payload
    assert set(payload) == {
        'schema_version', 'ok', 'daemon', 'runtime', 'sync', 'workspace',
        'workspaces', 'index', 'models', 'background_tasks', 'maintenance',
        'current_operation', 'degradation', 'daecore_home', 'memory_store_present',
        'inventory', 'observed_at', 'operations', 'live_updates', 'version', 'resources', 'tool_usage',
    }
    assert payload['workspaces'] == []


def test_status_json_failure_stays_one_parseable_object() -> None:
    with mock.patch(
        'daecore.cli.commands.status.build_status_snapshot',
        side_effect=RuntimeError("workspace registry unreadable"),
    ):
        code, payload = _run_json(status_command.cmd_status, _status_args())

    assert code == exit_codes.FAILED
    assert payload == {
        "error": "workspace registry unreadable",
        "ok": False,
        "schema_version": 11,
    }


def test_status_human_view_uses_the_same_snapshot(capsys) -> None:
    with mock.patch(
        'daecore.cli.commands.status.build_status_snapshot',
        return_value=status_snapshot(),
    ), mock.patch.object(
        term,
        "summary",
        wraps=term.summary,
    ) as summary:
        code = status_command.cmd_status(_status_args(json=False, verbose=True))

    output = capsys.readouterr().out
    assert code == exit_codes.OK
    assert "Daecore status" in output
    assert "127.0.0.1:7424" in output
    assert "repo" in output
    assert "index generation" in output
    assert "index rebuild" in output
    assert "pending" in output
    assert "cpu.r3" in output
    assert "usable memories" in output
    assert summary.call_args.kwargs["ok"] is True


def test_status_human_view_does_not_call_an_unreadable_sentinel_enabled(
    capsys,
) -> None:
    from dataclasses import replace

    snapshot = status_snapshot()
    snapshot = replace(
        snapshot,
        workspace=replace(
            snapshot.workspace,
            user_disabled=False,
            user_sentinel_state="indeterminate",
        ),
        degradation=("user_disable_state_unreadable",),
    )
    with mock.patch(
        'daecore.cli.commands.status.build_status_snapshot',
        return_value=snapshot,
    ), mock.patch.object(
        term,
        "summary",
        wraps=term.summary,
    ) as summary:
        code = status_command.cmd_status(_status_args(json=False, verbose=True))

    output = capsys.readouterr().out
    assert code == exit_codes.OK
    assert "indeterminate" in output
    assert "the on/off state cannot be read" in output
    assert "usable memories" in output
    assert summary.call_args.kwargs["ok"] is None


def test_status_human_view_names_failed_recall_readiness(capsys) -> None:
    from dataclasses import replace

    snapshot = status_snapshot()
    snapshot = replace(
        snapshot,
        daemon=replace(
            snapshot.daemon,
            recall_ready=False,
            readiness={"phase": "failed", "posture": None},
        ),
    )
    with mock.patch(
        'daecore.cli.commands.status.build_status_snapshot',
        return_value=snapshot,
    ):
        code = status_command.cmd_status(_status_args(json=False, verbose=True))

    output = capsys.readouterr().out
    assert code == exit_codes.OK
    assert "unavailable" in output
    assert "warming" not in output
