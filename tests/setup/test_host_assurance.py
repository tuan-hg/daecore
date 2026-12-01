"""Doctor's Agent app setup check pins what it judges, never an agent app's own bookkeeping.

Agent apps rewrite their configuration files during ordinary use: Claude Code updates its
usage counts and caches about once a minute. A scan voided by every such write could rarely
finish while an agent app is open.
"""
import json
import os
from pathlib import Path

import pytest

from daecore.setup.assurance_provider import inspect_host_integrations
from tests._helpers.setup import run_host_setup


@pytest.fixture
def _setup_operation():
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    with operation_scope('daecore.cli.setup', initiator=Initiator.CLI):
        yield


def _claude_bookkeeping(wired) -> None:
    path = wired.claude_mcp
    document = json.loads(path.read_text(encoding='utf-8'))
    document['numStartups'] = 41
    document['skillUsage'] = {'grilling': {'usageCount': 3, 'lastUsedAt': 1796133398702}}
    path.write_text(json.dumps(document, indent=2), encoding='utf-8')


def _codex_bookkeeping(wired) -> None:
    # Codex records each folder a person trusts in the same file as Daecore's entry.
    folder = Path(os.environ['DAECORE_HOME']).parent / 'project'
    path = wired.codex_config
    path.write_bytes(path.read_bytes() + f'\n[projects."{folder.as_posix()}"]\ntrust_level = "trusted"\n'.encode())


@pytest.mark.parametrize('host,bookkeeping', [('claude', _claude_bookkeeping), ('codex', _codex_bookkeeping)])
def test_an_agent_apps_own_bookkeeping_leaves_the_pin_unchanged(wired, _setup_operation, host, bookkeeping):
    assert run_host_setup(['--host', host, '--yes']) == 0
    before = inspect_host_integrations()

    bookkeeping(wired)

    after = inspect_host_integrations()
    assert (after.drifted_targets, after.customized_targets) == (before.drifted_targets, before.customized_targets)
    assert after.identity_digest == before.identity_digest


def test_a_hand_edit_of_daecores_own_entry_moves_the_pin(wired, _setup_operation):
    assert run_host_setup(['--host', 'claude', '--yes']) == 0
    before = inspect_host_integrations()
    path = wired.claude_mcp
    document = json.loads(path.read_text(encoding='utf-8'))
    document['mcpServers']['daecore']['command'] = 'C:/elsewhere/python.exe'
    path.write_text(json.dumps(document, indent=2), encoding='utf-8')

    after = inspect_host_integrations()
    # The check now judges a changed entry, so a scan that read the old one cannot stand.
    assert after.drifted_targets + after.customized_targets > before.drifted_targets + before.customized_targets
    assert after.identity_digest != before.identity_digest
