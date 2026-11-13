"""Representative real-handler evidence for each CLI output grammar."""
from __future__ import annotations

import io
import json
import os
import sys
from types import SimpleNamespace
from unittest import mock

import pytest

from daecore import term
from daecore.cli.commands import drift as drift_commands
from daecore.cli.parser.builder import build_parser
from tests.term.shape import closing_verdicts, terminal_screen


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
    from daecore.cli.commands.models import cmd_models_prepare
    from daecore.config import ResourcesConfig
    from daecore.inference.model_preparation import PreparePlan

    config = SimpleNamespace(embedder_model="org/embed", reranker_model="org/rerank", resources=ResourcesConfig(),
                             index_path='index.db')
    with (
        mock.patch.object(sys, "stdout", stream),
        mock.patch("daecore.storage.index.model_policy.check_model_allowed"),
        mock.patch(
            "daecore.inference.model_preparation.preparation_plan",
            return_value=PreparePlan(transfers=(), free_disk_bytes=1 << 40),
        ),
        mock.patch(
            "daecore.inference.model_preparation.prepare_models",
            return_value=SimpleNamespace(roles=(), cache=None),
        ),
        mock.patch("daecore.inference.model_progress.model_preparation_observer"),
    ):
        assert cmd_models_prepare(SimpleNamespace(), config_override=config) == 0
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
    screen = terminal_screen(rendered)
    # The stages ran in the live row; the finished screen keeps the title and verdict.
    assert "Resolving model bundles" in plain and "Verifying registered artifacts" in plain
    assert screen[0] == "Checking the local models" and screen[1].startswith("✓ Complete")
    assert "[0.0s]" not in plain


def test_lifecycle_real_handler_captured():
    rendered = _render_lifecycle(_Captured())
    assert "Checking the local models" in rendered
    assert "resolved: Resolving model bundles" not in rendered
    assert "preflight: Verifying registered artifacts" not in rendered
    assert any(row.startswith('Complete — Models verified in') for row in closing_verdicts(rendered))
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
