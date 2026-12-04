"""Configured SDK application fixtures inside pytest's isolated home."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path


def close_server(_server=None):
    from daecore.config import pin_daemon_config
    from daecore.server.lifecycle import close_serving

    close_serving()
    pin_daemon_config(None)


def configured_server(toml_text: str, *, live_reindex=None):
    """Serve ``toml_text`` from a fresh home.

    The release fixes the watcher's debounce; ``live_reindex`` shortens it
    for a test by pinning the daemon configuration, as daemon boot does.
    """
    from dataclasses import replace
    from types import SimpleNamespace

    from daecore.agent_use.features import AgentFeatures
    from daecore.config import pin_daemon_config, resolve_daemon_authority
    from daecore.server import application
    from daecore.server.lifecycle import get_context
    from daecore.workspace.registry import WorkspaceEntry
    from tests._helpers.workspace_registry import register_workspace

    close_server()
    fixture_parent = Path.home() / 'server-fixtures'
    fixture_parent.mkdir(parents=True, exist_ok=True)
    test_home = Path(tempfile.mkdtemp(prefix='home-', dir=fixture_parent))
    os.environ['DAECORE_HOME'] = str(test_home)
    workspace = test_home / 'workspace'
    workspace.mkdir()
    register_workspace(WorkspaceEntry(
        workspace_id='ws-test', display_name='test', root_path=str(workspace),
    ))
    authority_path = test_home / 'daecore.toml'
    authority_path.write_text(toml_text, encoding='utf-8')
    if live_reindex is not None:
        pin_daemon_config(replace(resolve_daemon_authority()[0], live_reindex=live_reindex))
    get_context().config()
    return SimpleNamespace(mcp=application.create_application(AgentFeatures(classifier_installed=True)),
                           MCP_INSTRUCTIONS_MAX_BYTES=application.MCP_INSTRUCTIONS_MAX_BYTES), str(authority_path)


_BASIC_TOML = (
    'schema_version = 2\n'
    '[[workspace."ws-test".sources]]\n'
    'name = "lessons"\n'
    'path = "docs/lessons.md"\n'
    '[[workspace."ws-test".sources]]\n'
    'name = "errors"\n'
    'path = "docs/errors.md"\n'
)


def text_of(result) -> str:
    """The readable text of an MCP tool result (typed packets travel beside it)."""
    content = getattr(result, 'content', None)
    if content is None:
        return result
    return '\n'.join(item.text for item in content if getattr(item, 'text', None))
