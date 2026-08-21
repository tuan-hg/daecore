"""Cross-surface honesty edges for the managed-model CLI."""
from __future__ import annotations

import argparse
from contextlib import ExitStack

import pytest

from daecore.cli import exit_codes
from daecore.cli import parser as cli_parser
from daecore.cli.models_commands import cmd_models_status
from daecore.inference.model.status import RoleStatus
from tests.cli.test_cli_disabled_gate import _run
from tests.cli.test_models_commands import (
    _CONFIG,
    _not_applicable,
    _status_patches,
    _verified,
)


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


def test_status_returns_ok_only_when_every_applicable_role_is_ready(capsys):
    records = (
        _verified('embedder', _CONFIG.embedder_model),
        _not_applicable('reranker', _CONFIG.reranker_model),
        _verified('classifier', 'daecore/classifier'),
    )
    with ExitStack() as stack:
        _status_patches(stack, records)
        rc = cmd_models_status(argparse.Namespace(json=False))
    assert rc == exit_codes.OK
    assert 'fix:' not in capsys.readouterr().out


def test_status_does_not_claim_a_zero_byte_download_for_missing_metadata(capsys):
    incomplete = RoleStatus(
        role='embedder', model_id=_CONFIG.embedder_model, posture='managed',
        ready=False, state='incomplete', location='C:/models/embedder',
        expected_download_bytes=150_000_000, expected_installed_bytes=150_000_000,
        missing_download_bytes=0,
    )
    records = (
        incomplete,
        _not_applicable('reranker', _CONFIG.reranker_model),
        _verified('classifier', 'daecore/classifier'),
    )
    with ExitStack() as stack:
        _status_patches(stack, records)
        rc = cmd_models_status(argparse.Namespace(json=False))
    out = capsys.readouterr().out
    assert rc == exit_codes.DRIFT
    assert 'verification metadata incomplete' in out
    assert '0 MiB to download' not in out


def test_status_renders_a_verification_race_without_a_fake_download(capsys):
    unstable = RoleStatus(
        role='embedder', model_id=_CONFIG.embedder_model, posture='managed',
        ready=False, state='unstable', location='C:/models/embedder',
        missing_download_bytes=0,
    )
    records = (
        unstable,
        _not_applicable('reranker', _CONFIG.reranker_model),
        _verified('classifier', 'daecore/classifier'),
    )
    with ExitStack() as stack:
        _status_patches(stack, records)
        rc = cmd_models_status(argparse.Namespace(json=False))
    out = capsys.readouterr().out
    assert rc == exit_codes.DRIFT
    assert 'changed during verification' in out
    assert 'to download' not in out


def test_models_status_stays_reachable_while_disabled(
    disabled_home, monkeypatch,
):
    reached = []
    handlers = cli_parser._build_command_handlers()
    handlers['models'] = lambda _args: reached.append('status') or exit_codes.OK
    assert _run(
        ['daecore', 'models', 'status'], monkeypatch, handlers=handlers,
    ) == exit_codes.OK
    assert reached == ['status']


def test_models_prepare_is_fenced_unless_explicitly_overridden(
    disabled_home, monkeypatch,
):
    reached = []
    handlers = cli_parser._build_command_handlers()
    handlers['models'] = lambda _args: reached.append('prepare') or exit_codes.OK
    assert _run(
        ['daecore', 'models', 'prepare'], monkeypatch, handlers=handlers,
    ) == exit_codes.DISABLED
    assert not reached
    assert _run(
        ['daecore', 'models', 'prepare', '--while-disabled'],
        monkeypatch,
        handlers=handlers,
    ) == exit_codes.OK
    assert reached == ['prepare']
