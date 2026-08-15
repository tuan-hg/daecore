from __future__ import annotations

import sys
from contextlib import contextmanager

import pytest

from daecore.cli import parser as cli_parser
from daecore.cli import setup_commands
from daecore.cli.parser import dispatch as parser_dispatch
from daecore.operations.contract import Initiator


def test_dispatch_admits_before_autonomous_preambles_and_handler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    order: list[str] = []

    @contextmanager
    def _scope(operation_type, *, initiator, **_kwargs):
        assert operation_type == "daecore.cli.version"
        assert initiator is Initiator.CLI
        order.append("admit")
        yield object()

    monkeypatch.setattr(sys, "argv", ["daecore", "version"])
    monkeypatch.setattr("daecore.operations.runtime.operation_scope", _scope)
    monkeypatch.setattr(
        parser_dispatch,
        "_maybe_release_notice",
        lambda _args: order.append("release"),
    )
    monkeypatch.setattr(
        cli_parser,
        "_maybe_autonomous_forget_sweep",
        lambda _args: order.append("forget"),
    )
    monkeypatch.setattr(
        cli_parser,
        "_maybe_capture_drift",
        lambda _args: order.append("drift"),
    )
    handlers = cli_parser._build_command_handlers()
    handlers["version"] = lambda _args: order.append("handler") or 0
    monkeypatch.setattr(cli_parser, "_build_command_handlers", lambda: handlers)

    assert cli_parser._dispatch() == 0
    assert order == ["admit", "release", "forget", "drift", "handler"]


def test_delegated_dispatch_is_admitted_before_forget_sweep(monkeypatch: pytest.MonkeyPatch) -> None:
    order: list[str] = []

    @contextmanager
    def _scope(operation_type, *, initiator, **_kwargs):
        assert operation_type == "daecore.cli.setup"
        assert initiator is Initiator.CLI
        order.append("admit")
        yield object()

    monkeypatch.setattr(sys, "argv", ["daecore", "setup"])
    monkeypatch.setattr("daecore.operations.runtime.operation_scope", _scope)
    monkeypatch.setattr(
        parser_dispatch,
        "_maybe_release_notice",
        lambda _args: order.append("release"),
    )
    monkeypatch.setattr(
        cli_parser, "_maybe_autonomous_forget_sweep",
        lambda _args: order.append("forget"),
    )
    monkeypatch.setattr(setup_commands, "cmd_setup", lambda _args: order.append("handler") or 0)

    assert cli_parser._dispatch() == 0
    assert order == ["admit", "release", "forget", "handler"]
