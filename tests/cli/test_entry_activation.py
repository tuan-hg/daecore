"""`cli.entry.main()` activation and current `update` contract regression pins.

`setup` and `install` reach the dispatcher through a delegated early-return
because their argparse surface lives in `daecore.setup.*`. The dispatcher must
still admit and invoke the selected handler exactly once.

`daecore update` help must not promise an index rebuild. Reconciliation owns
schema drift and dispatches the explicit refresh action when required.
"""
from __future__ import annotations

import argparse
import sys
from unittest import mock

import pytest

import daecore.cli.entry as cli_entry
import daecore.cli.parser.builder as parser_builder
from daecore.cli import dispatch as _dispatch


class _TTY:
    def __init__(self, *, interactive: bool = True) -> None:
        self._interactive = interactive

    def isatty(self) -> bool:
        return self._interactive


@pytest.mark.parametrize(
    "verb, handler", [("setup", "cmd_setup")]
)
def test_delegated_verb_runs_its_handler_once(verb, handler, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["daecore", verb])
    with mock.patch(
        f"daecore.cli.commands.setup.{handler}", return_value=0,
    ) as cmd:
        with pytest.raises(SystemExit) as exc:
            cli_entry.main()
    assert exc.value.code == 0  # main always exits with the handler's rc
    cmd.assert_called_once()


def test_update_help_does_not_advertise_a_rebuild(capsys):
    parser = parser_builder.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["update", "--help"])
    out = capsys.readouterr().out.lower()
    # The lie removed: update never reindexes/rebuilds; it hints `refresh`.
    assert "reindex" not in out
    assert "refresh" in out


def test_update_rejects_retired_no_refresh_flag():
    parser = parser_builder.build_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["update", "--no-refresh"])
    assert exc.value.code == 2


def _visible_update_options(parser):
    subparsers = next(
        action
        for action in parser._actions
        if isinstance(action, argparse._SubParsersAction)
    )
    return {
        option
        for action in subparsers.choices["update"]._actions
        if action.help != argparse.SUPPRESS
        for option in action.option_strings
    }


def test_update_exposes_one_direct_operator_surface():
    parser = parser_builder.build_parser()
    # The optional classifier's switch stays out of help until it is installed,
    # but still works when typed.
    assert _visible_update_options(parser) == {"-h", "--help", "--source", "--models"}
    assert _visible_update_options(parser_builder.build_parser(classifier_installed=True)) == {
        "-h", "--help", "--source", "--models", "--classifier", "--yes",
    }
    typed = parser.parse_args(["update", "--models", "--classifier", "remove", "--yes"])
    assert (typed.classifier, typed.yes) == ("remove", True)
    for retired in ("--auto", "--check", "--json", "--full", "--project-root", "--no-restart", "--skip-models"):
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(["update", retired])
        assert exc.value.code == 2


def test_interactive_command_renders_only_a_precomputed_release_notice(monkeypatch, capsys):
    from daecore.daemon import release_notices

    monkeypatch.setattr(_dispatch.sys, "stdout", _TTY())
    monkeypatch.setattr("daecore.daemon.runtime.detect_seed_drift", lambda: None)
    args = argparse.Namespace(cmd="status", json=False, format=None)
    notice = release_notices.ReleaseNotice("1.2.0", False, "1.1.0", "daecore update")

    with mock.patch(
        "daecore.daemon.release_notices.claim_human_release_notice", return_value=notice,
    ) as claim:
        _dispatch._maybe_release_notice(args)

    claim.assert_called_once_with()
    assert capsys.readouterr().err == (
        "Newest version available: v1.2.0, current version v1.1.0 \u2192 run daecore update\n"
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
        "daecore.daemon.release_notices.claim_human_release_notice",
    ) as claim:
        _dispatch._maybe_release_notice(args)
    claim.assert_not_called()
