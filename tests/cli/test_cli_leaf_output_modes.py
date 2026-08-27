"""Representative real-handler evidence for each CLI output grammar."""
from __future__ import annotations

import io
import json
import os
import sys
from types import SimpleNamespace
from unittest import mock

from daecore import term
from daecore.cli import (
    daemon_commands,
    drift_commands,
    maintenance_commands,
    prune_commands,
)
from daecore.cli.retrieval_commands import reports


class _Utf8Tty(io.StringIO):
    encoding = "utf-8"

    def isatty(self) -> bool:
        return True


class _Captured(io.StringIO):
    encoding = "utf-8"

    def isatty(self) -> bool:
        return False


def _render_flat(stream: io.StringIO) -> str:
    with (
        mock.patch.object(daemon_commands.sys, "stdout", stream),
        mock.patch.object(daemon_commands, "_daecore_version", return_value="1.2.3"),
    ):
        assert daemon_commands.cmd_version(SimpleNamespace()) == 0
    return stream.getvalue()


def _render_lifecycle(stream: io.StringIO) -> str:
    action = SimpleNamespace(
        bytes=128,
        kind="backup",
        path="C:/tmp/stale.backup",
        reason="superseded",
    )
    report = {"deleted": 1, "skipped": 0, "bytes_reclaimed": 128}
    with (
        mock.patch.object(prune_commands.sys, "stdout", stream),
        mock.patch.object(prune_commands, "home", return_value="C:/tmp/home"),
        mock.patch.object(prune_commands, "plan_prune", return_value=[action]),
        mock.patch.object(prune_commands, "execute_prune", return_value=report),
    ):
        assert prune_commands.cmd_prune(SimpleNamespace(apply=True)) == 0
    return stream.getvalue()


def _render_data(stream: io.StringIO) -> str:
    with (
        mock.patch.object(sys, "stdout", stream),
        mock.patch(
            "daecore.observability.query_log.read_entries",
            return_value=([], 0),
        ),
        mock.patch(
            "daecore.observability.routing_report.build_routing_report",
            return_value={},
        ),
        mock.patch(
            "daecore.observability.routing_report.render_routing_report",
            return_value="routing body",
        ),
    ):
        args = SimpleNamespace(oci=False, routing=True, reset=False, days=0, tool=None)
        assert reports.cmd_telemetry_report(args) == 0
    return stream.getvalue()


def _render_machine(stream: io.StringIO) -> str:
    with (
        mock.patch.object(sys, "stdout", stream),
        mock.patch(
            "daecore.reconcile.plan_current", return_value=(),
        ),
        mock.patch(
            "daecore.cli.common._load_config", return_value=SimpleNamespace(),
        ),
    ):
        assert drift_commands.cmd_drift_plan(SimpleNamespace()) == 0
    return stream.getvalue()


def _render_maintenance_status(stream: io.StringIO) -> str:
    status = SimpleNamespace(
        active=False,
        integrity="ok",
        operation=None,
        posture=None,
        phase="idle",
        recovery_required=False,
        detail=None,
    )
    with (
        mock.patch.object(maintenance_commands.sys, "stdout", stream),
        mock.patch.object(
            maintenance_commands, "read_maintenance_status", return_value=status,
        ),
    ):
        assert maintenance_commands.cmd_maintenance_status(
            SimpleNamespace(json=False)
        ) == 0
    return stream.getvalue()


def test_flat_real_handler_tty():
    out = _Utf8Tty()
    with mock.patch.dict(os.environ, {"FORCE_COLOR": "1", "NO_COLOR": ""}):
        rendered = _render_flat(out)
    plain = term._ANSI_RE.sub("", rendered)
    assert plain == "daecore 1.2.3\n"


def test_flat_real_handler_captured():
    rendered = _render_flat(_Captured())
    assert rendered == "daecore 1.2.3\n"


def test_maintenance_status_flat_tty_closes_with_timed_verdict():
    rendered = term._ANSI_RE.sub("", _render_maintenance_status(_Utf8Tty()))
    assert "Maintenance status" in rendered
    assert "maintenance status ready" in rendered
    assert "0.0s" in rendered


def test_maintenance_status_flat_captured_closes_with_timed_verdict():
    rendered = _render_maintenance_status(_Captured())
    assert "maintenance status ready" in rendered
    assert "0.0s" in rendered
    assert "\x1b[" not in rendered


def test_lifecycle_real_handler_tty():
    out = _Utf8Tty()
    with mock.patch.dict(os.environ, {"FORCE_COLOR": "1", "NO_COLOR": ""}):
        rendered = _render_lifecycle(out)
    plain = term._ANSI_RE.sub("", rendered)
    assert "┌" in plain and "└" in plain
    assert "Resolving prune plan" in plain and "Deleting superseded artifacts" in plain
    assert "Success!" in plain and "[0.0s]" not in plain


def test_lifecycle_real_handler_captured():
    rendered = _render_lifecycle(_Captured())
    assert "lifecycle: Storage cleanup" in rendered
    assert "resolved: Resolve prune plan" not in rendered
    assert "apply: Delete superseded artifacts" not in rendered
    assert "Success! — pruned 1 artifact(s)" in rendered
    assert "\x1b[" not in rendered


def test_data_real_handler_tty():
    assert _render_data(_Utf8Tty()) == "routing body\n"


def test_data_real_handler_captured():
    assert _render_data(_Captured()) == "routing body\n"


def test_machine_real_handler_tty():
    rendered = _render_machine(_Utf8Tty())
    payload = json.loads(rendered)
    assert payload["ok"] is True
    assert payload["drift"] is False
    assert payload["planned"] == []
    assert "\x1b[" not in rendered


def test_machine_real_handler_captured():
    rendered = _render_machine(_Captured())
    assert json.loads(rendered)["planned"] == []
    assert "\x1b[" not in rendered
