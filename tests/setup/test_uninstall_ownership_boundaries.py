"""What `daecore uninstall` must refuse to touch.

Daecore owns its sentinel-marked payload and nothing else. Each test plants
content that sits at, or looks like, a managed target without carrying the
expected ownership evidence, and proves the removal leaves it alone.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from daecore.setup.uninstall import apply_uninstall, build_uninstall_plan


@pytest.fixture(autouse=True)
def _ambient_operation_authority():
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    with operation_scope('daecore.cli.uninstall.system', initiator=Initiator.CLI):
        yield


@pytest.fixture
def fake_home(monkeypatch, tmp_path):
    home = tmp_path / '_home'
    home.mkdir()
    monkeypatch.setattr(Path, 'home', classmethod(lambda cls: home))
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.setenv('USERPROFILE', str(home))
    monkeypatch.setenv('CODEX_HOME', str(home / '.codex'))
    monkeypatch.setenv('COPILOT_HOME', str(home / '.copilot'))
    if os.name == 'nt':
        monkeypatch.setenv('LOCALAPPDATA', str(tmp_path / 'local-app-data'))
    else:
        monkeypatch.delenv('XDG_RUNTIME_DIR', raising=False)
        monkeypatch.setenv('XDG_STATE_HOME', str(tmp_path / 'xdg-state'))
    return home


def _unwire():
    return apply_uninstall(build_uninstall_plan(), dry_run=False)


def _report_for(reports, target: Path):
    return next(report for report in reports if report.item.target_path == target)


def test_mcp_entry_without_the_sentinel_is_a_peer_entry(fake_home):
    """An `mcpServers.daecore` entry Daecore did not write — a hand-rolled or
    pre-marker registration — is a peer entry, not evidence of ownership."""
    target = fake_home / '.claude.json'
    payload = {
        'mcpServers': {'daecore': {'command': 'hand-rolled', 'args': []}},
        'projects': {'C:/work': {'allowedTools': []}},
    }
    target.write_text(json.dumps(payload, indent=2), encoding='utf-8')

    _unwire()

    assert json.loads(target.read_text(encoding='utf-8')) == payload


def test_toml_server_table_without_the_owned_comment_survives(fake_home):
    codex = fake_home / '.codex'
    codex.mkdir()
    target = codex / 'config.toml'
    original = (
        '[mcp_servers.daecore]\n'
        "command = 'hand-rolled'\n"
        "args = ['--stdio']\n"
    )
    target.write_text(original, encoding='utf-8')

    _unwire()

    assert target.read_text(encoding='utf-8') == original


def test_removing_an_owned_toml_table_never_moves_its_keys_into_a_neighbour(fake_home):
    """A blank line does not end a TOML table: every key of the owned table goes
    with it, and the servers around it parse exactly as before."""
    import tomllib

    codex = fake_home / '.codex'
    codex.mkdir()
    target = codex / 'config.toml'
    target.write_text(
        '[mcp_servers.other]\n'
        'command = "other-server"\n'
        '\n'
        '# _daecore_owned: codex.mcp_servers.daecore@1\n'
        '[mcp_servers.daecore]\n'
        'command = "daecore-mcp"\n'
        '\n'
        '# kept with the owned table\n'
        'args = [\n'
        '  "--daecore-only-flag",\n'
        ']\n'
        '\n'
        '# preface for the next table\n'
        '[mcp_servers."after"]\n'
        'command = "after-server"\n',
        encoding='utf-8',
    )

    _unwire()

    text = target.read_text(encoding='utf-8')
    assert tomllib.loads(text) == {'mcp_servers': {
        'other': {'command': 'other-server'}, 'after': {'command': 'after-server'},
    }}
    assert '# preface for the next table\n[mcp_servers."after"]' in text


def test_removal_refuses_when_a_marker_inside_the_owned_table_hides_its_keys(fake_home):
    """A malformed marker ends ownership but not the TOML table: deleting the owned
    block would move `args` into the server before it, so nothing changes."""
    codex = fake_home / '.codex'
    codex.mkdir()
    target = codex / 'config.toml'
    original = (
        '[mcp_servers.other]\n'
        'command = "other"\n'
        '\n'
        '# _daecore_owned: codex.mcp_servers.daecore@1\n'
        '[mcp_servers.daecore]\n'
        'command = "py"\n'
        '# _daecore_owned: missing-version\n'
        'args = ["--daecore-only"]\n'
    )
    target.write_text(original, encoding='utf-8')

    _unwire()

    assert target.read_text(encoding='utf-8') == original


def test_markdown_section_under_a_retired_name_is_not_stripped(fake_home):
    """The remover is bound to the continuity section. A leftover section
    from a retired surface is operator-visible content, not Daecore payload
    this uninstall may silently rewrite."""
    codex = fake_home / '.codex'
    codex.mkdir()
    target = codex / 'AGENTS.md'
    original = (
        '# Rules\n\n'
        '<!-- daecore-setup:begin section=daecore-memory-layer -->\n'
        '## Daecore\nlegacy body\n'
        '<!-- daecore-setup:end section=daecore-memory-layer -->\n'
    )
    target.write_text(original, encoding='utf-8')

    reports = _unwire()

    assert target.read_text(encoding='utf-8') == original
    assert _report_for(reports, target).status == 'noop'


@pytest.mark.parametrize('body,reason', [
    ("#!/usr/bin/env node\n'use strict';\n// no sentinel at all\n", 'unowned'),
    ('// _daecore_owned: someone.else@1\nconsole.log(1);\n', 'foreign owner'),
])
def test_delete_file_refuses_a_target_without_its_exact_sentinel(
    fake_home, body, reason,
):
    target = fake_home / '.cursor' / 'hooks' / 'daecore-continuity.js'
    target.parent.mkdir(parents=True)
    target.write_text(body, encoding='utf-8')

    reports = _unwire()

    assert target.read_text(encoding='utf-8') == body, reason
    report = _report_for(reports, target)
    assert report.status == 'skip'
    assert 'sentinel' in report.detail


def test_removal_never_reaches_a_retired_host_surface(fake_home):
    """The rewrite retired the session hooks, project files, and Cursor rules
    file. The one pre-release installation was cleaned before the compatibility
    path was removed; current uninstall must never rediscover those names."""
    leftovers = {
        fake_home / '.claude' / 'settings.json': '{"hooks": {}}\n',
        fake_home / '.claude' / 'CLAUDE.md': '# my rules\n',
        fake_home / '.cursor' / 'rules' / '00-daecore-memory-layer.mdc': 'legacy\n',
        fake_home / '.codex' / 'hooks' / 'daecore-context-bind.js': '// legacy\n',
        fake_home / 'AGENTS.md': '# project agents\n',
    }
    for path, body in leftovers.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding='utf-8')

    planned = {item.target_path for item in build_uninstall_plan()}
    _unwire()

    assert planned.isdisjoint(leftovers)
    for path, body in leftovers.items():
        assert path.read_text(encoding='utf-8') == body, path
