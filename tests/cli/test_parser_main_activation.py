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

import sys
from unittest import mock

import pytest

from daecore.cli import parser as _parser


@pytest.mark.parametrize(
    "verb, handler", [("setup", "cmd_setup"), ("install", "cmd_install")]
)
def test_delegated_verb_fires_forget_sweep(verb, handler, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["daecore", verb])
    with mock.patch.object(_parser, "_maybe_autonomous_forget_sweep") as sweep, \
         mock.patch(f"daecore.cli.{handler}", return_value=0) as cmd:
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
