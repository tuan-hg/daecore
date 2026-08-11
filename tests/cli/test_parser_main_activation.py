"""`parser.main()` activation and current `update` contract regression pins.

`setup` and `install` are daecore activities, so they must fire the
autonomous due-forget sweep like every other verb. They reach the dispatcher
through a delegated early-return (their own argparse surface lives in
`daecore.setup.*`), which previously skipped the sweep — a forget that came due
while the daemon was down would then wait for the next non-bootstrap command.

`daecore update` help must not promise an index rebuild. Reconciliation owns
schema drift and dispatches the explicit refresh action when required.
"""
from __future__ import annotations

import argparse
import sys
from unittest import mock

import pytest

from daecore.cli import parser as _parser
from daecore.cli.parser import dispatch as _dispatch


class _TTY:
    def __init__(self, *, interactive: bool = True) -> None:
        self._interactive = interactive

    def isatty(self) -> bool:
        return self._interactive


@pytest.mark.parametrize(
    "verb, handler", [("setup", "cmd_setup"), ("install", "cmd_install")]
)
def test_delegated_verb_fires_forget_sweep(verb, handler, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["daecore", verb])
    with mock.patch.object(_parser, "_maybe_autonomous_forget_sweep") as sweep, \
         mock.patch(f"daecore.cli.setup_commands.{handler}", return_value=0) as cmd:
        with pytest.raises(SystemExit) as exc:
            _parser.main()
    assert exc.value.code == 0  # main always exits with the handler's rc
    cmd.assert_called_once()
    sweep.assert_called_once()  # the delegated early-return must NOT skip it


def test_update_help_does_not_advertise_a_rebuild(capsys):
    parser = _parser.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["update", "--help"])
    out = capsys.readouterr().out.lower()
    # The lie removed: update never reindexes/rebuilds; it hints `refresh`.
    assert "reindex" not in out
    assert "refresh" in out


def test_update_rejects_retired_no_refresh_flag():
    parser = _parser.build_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["update", "--no-refresh"])
    assert exc.value.code == 2


def test_update_exposes_one_direct_operator_surface():
    parser = _parser.build_parser()
    subparsers = next(
        action
        for action in parser._actions
        if isinstance(action, argparse._SubParsersAction)
    )
    update_parser = subparsers.choices["update"]
    visible_options = {
        option
        for action in update_parser._actions
        if action.help != argparse.SUPPRESS
        for option in action.option_strings
    }

    assert visible_options == {
        "-h",
        "--help",
        "--source",
        "--accelerator",
        "--no-restart",
        "--skip-warm",
        "--verbose",
    }
    for retired in ("--auto", "--check", "--json", "--full", "--project-root"):
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(["update", retired])
        assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["update", "--config", "daecore.toml"])
    assert exc.value.code == 2


def test_update_rejects_prefix_config_before_running(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["daecore", "--config", "daecore.toml", "update"],
    )
    with pytest.raises(SystemExit) as exc:
        _parser.main()
    assert exc.value.code == 2


def test_interactive_command_renders_only_a_precomputed_release_notice(monkeypatch):
    monkeypatch.setattr(_dispatch.sys, "stdout", _TTY())
    args = argparse.Namespace(cmd="status", json=False, format=None)

    with mock.patch(
        "daecore.daemon.update.claim_human_release_notice",
        return_value="Daecore 1.2.0 is available.",
    ) as claim, mock.patch("daecore.term.state_notice") as notice:
        _dispatch._maybe_release_notice(args)

    claim.assert_called_once_with()
    notice.assert_called_once_with(
        "Daecore update available",
        detail="Daecore 1.2.0 is available.",
        action_label="update",
        action="daecore update",
        stream=_dispatch.sys.stderr,
    )


@pytest.mark.parametrize(
    "args, interactive",
    [
        (argparse.Namespace(cmd="update", json=False, format=None), True),
        (argparse.Namespace(cmd="status", json=True, format=None), True),
        (argparse.Namespace(cmd="status", json=False, format="json"), True),
        (argparse.Namespace(cmd="status", json=False, format=None), False),
    ],
)
def test_release_notice_never_touches_update_machine_output_or_pipes(
    args, interactive, monkeypatch,
):
    monkeypatch.setattr(_dispatch.sys, "stdout", _TTY(interactive=interactive))
    with mock.patch(
        "daecore.daemon.update.claim_human_release_notice",
    ) as claim:
        _dispatch._maybe_release_notice(args)
    claim.assert_not_called()
