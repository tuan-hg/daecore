"""Machine contracts for the one-shot status and diagnosis surfaces."""
from __future__ import annotations

import contextlib
import io
import json
from argparse import Namespace
from unittest import mock

import daecore.cli.commands.doctor as doctor_command
import daecore.cli.commands.status as status_command
from daecore import exit_codes, term
from daecore.assurance.contracts import AssuranceArea
from daecore.doctor.standard.contracts import CheckResult, DoctorVerdict
from daecore.doctor.standard.engine import assemble_standard_result
from daecore.status import (
    DaemonStatus,
    IndexStatus,
    ModelStatus,
    RuntimeStatus,
    SyncStatus,
    SystemStatusSnapshot,
    WorkspaceStatus,
)


def _run_json(fn, args):
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        code = fn(args)
    return code, json.loads(buffer.getvalue())


def _status_args(**overrides):
    values = {"json": True, "project_root": None}
    values.update(overrides)
    return Namespace(**values)


def _status_snapshot() -> SystemStatusSnapshot:
    return SystemStatusSnapshot(
        daemon=DaemonStatus(
            state="running",
            host="127.0.0.1",
            port=7424,
            accelerator="CPU",
            recall_ready=True,
            attachments={"keep_running": False},
            readiness={"phase": "ready", "posture": "model-free"},
            locked=False,
            execution_profile={"active_profile": "cpu.r3"},
        ),
        runtime=RuntimeStatus(state="up", repair_needed=False, rollback_error=None),
        sync=SyncStatus(automatic=True, source="default", error=None),
        workspace=WorkspaceStatus(
            requested_root="C:/work/repo/src",
            workspace_id="ws-example",
            name="repo",
            root="C:/work/repo",
            user_disabled=False,
            workspace_disabled=False,
            user_sentinel_state="enabled",
            workspace_sentinel_state="enabled",
        ),
        index=IndexStatus(generation=7, last_flip=42.0, rebuild_deferred=True),
        models=ModelStatus(
            posture="model-free",
            detail=None,
            roles=({"role": "embedder", "state": "unavailable"},),
        ),
        background_tasks={'state': 'absent', 'tasks': 0, 'failed_tasks': {}, 'error': None},
        maintenance={
            "active": False,
            "integrity": "ok",
            "operation": None,
            "phase": "open",
            "recovery_required": False,
            "action": None,
        },
        current_operation=None,
        degradation=(),
        daecore_home="C:/state/daecore",
        memory_store_present=True,
    )


def test_status_json_is_one_schema_eight_snapshot() -> None:
    snapshot = _status_snapshot()
    with mock.patch(
        'daecore.cli.commands.status.build_status_snapshot',
        return_value=snapshot,
    ):
        code, payload = _run_json(status_command.cmd_status, _status_args())

    assert code == exit_codes.OK
    expected = json.loads(json.dumps(snapshot.as_dict()))
    assert payload == {
        **expected,
        "schema_version": 8,
        "ok": True,
    }
    assert "live_updates" not in payload
    assert "residency" not in payload
    assert set(payload) == {
        'schema_version', 'ok', 'daemon', 'runtime', 'sync', 'workspace',
        'workspaces', 'index', 'models', 'background_tasks', 'maintenance',
        'current_operation', 'degradation', 'daecore_home', 'memory_store_present',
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
        "schema_version": 8,
    }


def test_status_human_view_uses_the_same_snapshot(capsys) -> None:
    with mock.patch(
        'daecore.cli.commands.status.build_status_snapshot',
        return_value=_status_snapshot(),
    ), mock.patch.object(
        term,
        "summary",
        wraps=term.summary,
    ) as summary:
        code = status_command.cmd_status(_status_args(json=False))

    output = capsys.readouterr().out
    assert code == exit_codes.OK
    assert "System status" in output
    assert "127.0.0.1:7424" in output
    assert "repo" in output
    assert "index generation" in output
    assert "index rebuild" in output
    assert "pending" in output
    assert "cpu.r3" in output
    assert "status ready" in output
    assert summary.call_args.kwargs["ok"] is True


def test_status_human_view_does_not_call_an_unreadable_sentinel_enabled(
    capsys,
) -> None:
    from dataclasses import replace

    snapshot = _status_snapshot()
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
        code = status_command.cmd_status(_status_args(json=False))

    output = capsys.readouterr().out
    assert code == exit_codes.OK
    assert "indeterminate" in output
    assert "user disable state unreadable" in output
    assert "status ready" in output
    assert summary.call_args.kwargs["ok"] is None


def test_status_human_view_names_failed_recall_readiness(capsys) -> None:
    from dataclasses import replace

    snapshot = _status_snapshot()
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
        code = status_command.cmd_status(_status_args(json=False))

    output = capsys.readouterr().out
    assert code == exit_codes.OK
    assert "unavailable" in output
    assert "warming" not in output


def _doctor_args(**overrides):
    values = {
        "json": True,
        "deep": False,
        "verbose": False,
        "project_root": None,
    }
    values.update(overrides)
    return Namespace(**values)


def _doctor_result(*, failed: bool):
    checks = tuple(
        CheckResult(
            check_id=f"contract.health.{index}",
            name="Contract proof",
            area=area,
            verdict=(
                DoctorVerdict.FAILED
                if failed and index == 1
                else DoctorVerdict.PASS
            ),
            reason_code="provider_invalid" if failed and index == 1 else None,
        )
        for index, area in enumerate(AssuranceArea)
    )
    return assemble_standard_result(
        checks,
        completed=True,
        evidence_persisted=False,
        duration_ms=7,
    )


def test_doctor_json_uses_schema_four_and_health_exit_code() -> None:
    with mock.patch(
        'daecore.cli.commands.doctor.run_standard_doctor',
        return_value=_doctor_result(failed=True),
    ):
        code, payload = _run_json(doctor_command.cmd_doctor, _doctor_args())

    assert code == exit_codes.FAILED
    assert payload["schema_version"] == 4
    assert payload["command"] == "doctor"
    assert payload["tier"] == "standard"
    assert payload["completed"] is True
    assert payload["verdict"] == "failed"
    assert payload["evidence_persisted"] is False
    assert len(payload["areas"]) == 9
    assert "ok" not in payload
