"""Lifecycle-gate posture for the hidden model recovery route."""
from __future__ import annotations

import pytest

from daecore.cli import exit_codes
from daecore.cli import parser as cli_parser
from tests.cli.test_cli_disabled_gate import _run


@pytest.fixture
def disabled_home(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    home.mkdir()
    (home / 'disabled').write_text('{}', encoding='utf-8')
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(home))
    monkeypatch.chdir(workspace)
    return home


def test_models_prepare_remains_reachable_while_disabled(disabled_home, monkeypatch):
    reached = []
    handlers = cli_parser._build_command_handlers()
    handlers['models'] = lambda _args: reached.append('prepare') or exit_codes.OK
    assert _run(
        ['daecore', 'models', 'prepare'], monkeypatch, handlers=handlers,
    ) == exit_codes.OK
    assert reached == ['prepare']
