"""Cross-version update bootstrap regressions."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'


def _probe(code: str, *, env: dict[str, str]) -> subprocess.CompletedProcess:
    child_env = os.environ.copy()
    child_env.update(env)
    return subprocess.run(
        [sys.executable, '-c', code],
        capture_output=True,
        text=True,
        env=child_env,
        timeout=120,
    )


@pytest.mark.smoke
def test_candidate_import_is_config_pure_but_boot_requires_current_authority(tmp_path):
    """Import stays pure; serving never invents missing installation authority."""
    established_home = tmp_path / 'established-home'
    established_home.mkdir()
    (established_home / 'config.toml').write_text(
        'registry_version = 2\n', encoding='utf-8',
    )
    env = {'DAECORE_HOME': str(established_home), 'PYTHONPATH': str(SRC)}

    imported = _probe(
        'from mcp.server.mcpserver import MCPServer; '
        'import daecore.server as server; '
        'import daecore.server.application as application; '
        'assert isinstance(application.mcp, MCPServer); '
        'assert server.mcp is application.mcp; print("OK")',
        env=env,
    )
    assert imported.returncode == 0, imported.stderr
    assert imported.stdout.strip() == 'OK'

    booted = _probe(
        'from daecore.server.lifecycle import get_context; get_context().config()', env=env,
    )
    assert booted.returncode != 0
    assert 'AuthorityMissingError' in booted.stderr
    assert str(established_home / 'daecore.toml') in booted.stderr
