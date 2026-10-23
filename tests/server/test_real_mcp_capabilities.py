"""Capability discovery against the installed MCP SDK, outside test doubles."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.smoke
def test_real_mcp_registry_publishes_the_compiled_capability_resource(tmp_path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    probe = (
        "import asyncio, json, os\n"
        "import sys\n"
        f"os.environ['DAECORE_HOME'] = {str(home)!r}\n"
        "from daecore.server import application as server\n"
        "assert not [name for name in sys.modules if name.startswith('daecore.cli')], "
        "sorted(name for name in sys.modules if name.startswith('daecore.cli'))\n"
        "resources = {str(item.uri) for item in asyncio.run(server.create_application(server.AgentFeatures(classifier_installed=True)).list_resources())}\n"
        "assert 'daecore://capabilities' in resources, sorted(resources)\n"
        "payload = json.loads(server.resource_capabilities(server.AgentFeatures(classifier_installed=True)))\n"
        "assert payload['catalog_digest'][:16] in server.create_application(server.AgentFeatures(classifier_installed=True)).instructions\n"
        "assert 'daecore://capabilities' in server.create_application(server.AgentFeatures(classifier_installed=True)).instructions\n"
        "assert payload['intent_resolved'] is True\n"
        "assert len(payload['capabilities']) == 11\n"
        "tools = {item.name for item in asyncio.run(server.create_application(server.AgentFeatures(classifier_installed=True)).list_tools())}\n"
        "catalog_tools = {surface['name'] for capability in payload['capabilities'] "
        "for surface in capability['surfaces'] if surface['kind'] == 'mcp'}\n"
        "assert tools == catalog_tools, (sorted(tools), sorted(catalog_tools))\n"
        "print('OK', payload['catalog_digest'])\n"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    result = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    assert result.returncode == 0, (
        f"probe failed: rc={result.returncode}\n"
        f"stdout={result.stdout!r}\nstderr={result.stderr!r}"
    )
    assert result.stdout.startswith("OK ")


def test_catalog_drift_does_not_break_real_server_import(tmp_path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    probe = (
        "import dataclasses, os\n"
        f"os.environ['DAECORE_HOME'] = {str(home)!r}\n"
        "from daecore.assurance_runtime import builtin\n"
        "declarations = builtin.builtin_feature_declarations()\n"
        "broken = dataclasses.replace(declarations[0], agent_capabilities=())\n"
        "builtin.builtin_feature_declarations = lambda: (broken, *declarations[1:])\n"
        "from daecore.server import application as server\n"
        "from daecore.server.tool_inventory import PUBLIC_MCP_TOOL_NAMES\n"
        "assert 'DAECORE CAPABILITY MAP UNAVAILABLE' in server.create_application(server.AgentFeatures(classifier_installed=True)).instructions\n"
        "assert {tool.name for tool in server.create_application(server.AgentFeatures(classifier_installed=True))._tool_manager.list_tools()} == PUBLIC_MCP_TOOL_NAMES\n"
        "print('OK')\n"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    result = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    assert result.returncode == 0, (
        f"probe failed: rc={result.returncode}\n"
        f"stdout={result.stdout!r}\nstderr={result.stderr!r}"
    )
    assert result.stdout.strip() == "OK"
