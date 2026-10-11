"""Representative real-handler evidence for each CLI output grammar."""
from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from daecore import term
from daecore.cli.commands import drift as drift_commands
from daecore.cli.commands import prune as prune_commands
from daecore.cli.parser import build_parser
from daecore.storage.janitor import PrunePlan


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
        mock.patch.object(sys, "stdout", stream),
        mock.patch('daecore.__version__', '1.2.3'),
    ):
        with pytest.raises(SystemExit) as result:
            build_parser().parse_args(['--version'])
        assert result.value.code == 0
    return stream.getvalue()


def _render_lifecycle(stream: io.StringIO) -> str:
    action = SimpleNamespace(
        bytes=128,
        kind="backup",
        path="C:/tmp/stale.backup",
        reason="superseded",
        size_known=True,
    )
    report = {"deleted": 1, "skipped": 0, "bytes_reclaimed": 128}
    with (
        mock.patch.object(prune_commands.sys, "stdout", stream),
        mock.patch.object(prune_commands, "home", return_value=Path("C:/tmp/home")),
        mock.patch.object(prune_commands, "plan_prune", return_value=PrunePlan([action])),
        mock.patch.object(prune_commands, "execute_prune", return_value=report),
    ):
        assert prune_commands.cmd_prune(SimpleNamespace(apply=True)) == 0
    return stream.getvalue()


def _render_machine(stream: io.StringIO) -> str:
    with (
        mock.patch.object(sys, "stdout", stream),
        mock.patch(
            "daecore.reconcile.plan_current", return_value=(),
        ),
        mock.patch(
            "daecore.config.load_config",
            return_value=SimpleNamespace(),
        ),
    ):
        assert drift_commands.cmd_drift_plan(SimpleNamespace()) == 0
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
