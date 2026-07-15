"""Real-handler evidence for the CLI output grammars.

The state matrix classifies each output variant as flat human chrome,
long-lived service streaming, conditional lifecycle chrome, plain human data,
or machine data.  These tests
exercise one real command handler for every grammar on both terminal tiers.
Per-leaf behavior is covered separately by the matrix's state-dimension
evidence; the AST boundary test prevents handlers from bypassing these shared
renderers with direct stdout/stderr writes.
"""
from __future__ import annotations

import io
import json
import os
import sys
from types import SimpleNamespace
from unittest import mock

from daecore import term
from daecore.cli import (
    align_commands,
    daemon_commands,
    info_commands,
    prune_commands,
    ui_commands,
)
from daecore.cli import retrieval_commands as retrieval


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
        mock.patch(
            "daecore.daemon.auto_update.read_update_history",
            return_value=[],
        ),
    ):
        assert daemon_commands.cmd_version(SimpleNamespace(limit=5)) == 0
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


def _render_streaming(stream: io.StringIO) -> str:
    import uvicorn

    import daecore.ui as ui

    args = SimpleNamespace(
        host='127.0.0.1',
        port=7423,
        allow_remote=False,
        demo=False,
        dev=False,
        no_open=True,
    )
    with (
        mock.patch.object(ui_commands.sys, 'stderr', stream),
        mock.patch.object(ui, 'create_app', return_value=object()),
        mock.patch.object(uvicorn, 'run', return_value=None),
    ):
        assert ui_commands.cmd_ui(args) == 0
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
        assert retrieval.cmd_routing_report(SimpleNamespace(days=0)) == 0
    return stream.getvalue()


def _render_machine(stream: io.StringIO) -> str:
    report = SimpleNamespace(
        to_dict=lambda: {"checked": 0, "drifted": 0, "changed": 0, "hosts": []},
        changed=0,
        drifted=0,
    )
    with (
        mock.patch.object(sys, "stdout", stream),
        mock.patch.object(align_commands, "default_host_config_paths", return_value=[]),
        mock.patch.object(align_commands, "align_hosts", return_value=report),
    ):
        assert align_commands.cmd_hosts(
            SimpleNamespace(host_configs=[], apply=False, format="json")
        ) == 0
    return stream.getvalue()


def _render_report_info(stream: io.StringIO) -> str:
    snapshot = {
        "version": "1.2.3",
        "home": "C:/tmp/home",
        "classifier_available": True,
        "modes": {
            "oci_rank": "on",
            "facet_weight": 0.2,
            "rerank": "off",
            "paraphrase_route": False,
        },
        "embedder": "test/embedder",
        "reranker": "test/reranker",
        "index": None,
    }
    with (
        mock.patch.object(info_commands.sys, "stdout", stream),
        mock.patch.object(info_commands, "_gather", return_value=snapshot),
    ):
        assert info_commands.cmd_info(SimpleNamespace(json=False)) == 0
    return stream.getvalue()


def test_flat_real_handler_tty():
    out = _Utf8Tty()
    with mock.patch.dict(os.environ, {"FORCE_COLOR": "1", "NO_COLOR": ""}):
        rendered = _render_flat(out)
    plain = term._ANSI_RE.sub("", rendered)
    assert "daecore version" in plain and "installed" in plain
    assert "lifecycle:" not in plain
    assert not any(glyph in plain for glyph in ("┌", "◇", "◆", "●", "└"))


def test_flat_real_handler_captured():
    rendered = _render_flat(_Captured())
    assert "daecore version" in rendered and "installed" in rendered
    assert "\x1b[" not in rendered and "lifecycle:" not in rendered


def test_streaming_real_handler_tty_has_start_event_without_fake_verdict():
    rendered = term._ANSI_RE.sub('', _render_streaming(_Utf8Tty()))
    assert 'starting Daecore Console' in rendered
    assert 'lifecycle:' not in rendered
    assert 'complete' not in rendered.lower()
    assert '0.0s' not in rendered


def test_streaming_real_handler_captured_has_start_event_without_fake_verdict():
    rendered = _render_streaming(_Captured())
    assert 'starting Daecore Console' in rendered
    assert '\x1b[' not in rendered
    assert 'lifecycle:' not in rendered
    assert 'complete' not in rendered.lower()
    assert '0.0s' not in rendered


def test_report_info_flat_tty_closes_with_timed_verdict():
    rendered = term._ANSI_RE.sub("", _render_report_info(_Utf8Tty()))
    assert "daecore report info" in rendered
    assert "capability report ready" in rendered
    assert "0.0s" in rendered


def test_report_info_flat_captured_closes_with_timed_verdict():
    rendered = _render_report_info(_Captured())
    assert "capability report ready" in rendered
    assert "0.0s" in rendered
    assert "\x1b[" not in rendered


def test_lifecycle_real_handler_tty():
    out = _Utf8Tty()
    with mock.patch.dict(os.environ, {"FORCE_COLOR": "1", "NO_COLOR": ""}):
        rendered = _render_lifecycle(out)
    plain = term._ANSI_RE.sub("", rendered)
    assert "┌" in plain and "└" in plain
    assert "Resolve prune plan" in plain and "Delete superseded artifacts" in plain
    assert "Success!" in plain and "[0.0s]" not in plain


def test_lifecycle_real_handler_captured():
    rendered = _render_lifecycle(_Captured())
    assert "lifecycle: daecore store prune" in rendered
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
    assert json.loads(rendered) == {
        "checked": 0,
        "drifted": 0,
        "changed": 0,
        "hosts": [],
    }
    assert "\x1b[" not in rendered


def test_machine_real_handler_captured():
    rendered = _render_machine(_Captured())
    assert json.loads(rendered)["hosts"] == []
    assert "\x1b[" not in rendered
