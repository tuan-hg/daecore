"""Real-MCP integration smoke test — guards against FastMCP-stub blind spots.

`tests/conftest.py` installs a fake `mcp.server.fastmcp` module for the
whole pytest process so server registration assertions can introspect
``_tools`` / ``_prompts`` / ``_resources`` lists. The fake covers most
unit-test needs but masks any real-MCP regression — a broken settings
contract, instructions handling, or `streamable_http_app` wrapper would
ship undetected.

These tests spawn fresh subprocesses (clean ``sys.modules``, no conftest
stubs) and assert ``daecore.server`` imports under the real MCP
package, that the registered ``mcp`` instance is the real FastMCP
class, that the streamable HTTP app constructor returns a real ASGI
callable, and that the stdio launcher can auto-start the daemon and
complete ``initialize`` + ``list_tools`` + real tool calls through a
real MCP client.
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
PYTHON = sys.executable


def _run(probe: str, *, timeout: int = 120) -> subprocess.CompletedProcess:
    """Run a ``python -c`` probe in a fresh subprocess with clean DAECORE env."""
    env = os.environ.copy()
    env.pop('DAECORE_CONFIG', None)
    return subprocess.run(
        [PYTHON, '-c', probe],
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout,
    )


class RealMcpImportTests:

    def test_server_constructs_real_fastmcp_instance(self):
        """daecore.server.mcp must be the real FastMCP, not the conftest fake."""
        probe = (
            "import daecore.server as srv; "
            "cls = type(srv.mcp); "
            "assert cls.__name__ == 'FastMCP', f'wrong class name: {cls.__name__}'; "
            "assert cls.__module__.startswith('mcp.server'), "
            "    f'wrong module: {cls.__module__}'; "
            "print('OK', cls.__module__, cls.__name__)"
        )
        result = _run(probe)
        assert result.returncode == 0, (
            f"probe failed: rc={result.returncode}\n"
            f"stdout={result.stdout!r}\nstderr={result.stderr!r}"
        )
        assert result.stdout.startswith('OK '), result.stdout

    def test_server_can_build_streamable_http_app(self):
        """The HTTP transport wrapper must be reachable on the real FastMCP."""
        probe = (
            "import daecore.server as srv; "
            "fm = srv.mcp; "
            # streamable_http_app is the entrypoint used by run_http;
            # if FastMCP's API changes, this catches it before prod.
            "assert hasattr(fm, 'streamable_http_app'), "
            "    f'real FastMCP missing streamable_http_app: {dir(fm)}'; "
            "app = fm.streamable_http_app(); "
            "assert callable(app), f'streamable_http_app returned non-callable: {type(app)}'; "
            "print('OK')"
        )
        result = _run(probe)
        assert result.returncode == 0, (
            f"probe failed: rc={result.returncode}\n"
            f"stdout={result.stdout!r}\nstderr={result.stderr!r}"
        )
        assert result.stdout.strip() == 'OK', result.stdout

    def test_tools_actually_register_on_real_fastmcp(self):
        """Every ``@mcp.tool()`` decorator must produce a live registration.

        Class-identity alone (test above) doesn't catch a regression where
        the real FastMCP silently drops registrations — wrong decorator
        signature, async-vs-sync mismatch, version-API drift. Listing the
        registered tools and asserting non-empty closes that class of bug.

        FastMCP's public ``list_tools()`` is async. The probe is multi-line
        because Python's ``python -c`` rejects compound ``if/elif/else``
        statements collapsed onto a single semicolon-separated line.
        """
        probe = (
            "import asyncio\n"
            "import daecore.server as srv\n"
            "if hasattr(srv.mcp, 'list_tools'):\n"
            "    tools = asyncio.run(srv.mcp.list_tools())\n"
            "elif hasattr(srv.mcp, '_tool_manager'):\n"
            "    tools = list(getattr(srv.mcp._tool_manager, '_tools', {}).values())\n"
            "else:\n"
            "    raise AssertionError(f'no listable tool surface on FastMCP {dir(srv.mcp)}')\n"
            "assert len(tools) > 0, f'no tools registered on real FastMCP: {tools}'\n"
            "print('OK', len(tools))\n"
        )
        result = _run(probe)
        assert result.returncode == 0, (
            f"probe failed: rc={result.returncode}\n"
            f"stdout={result.stdout!r}\nstderr={result.stderr!r}"
        )
        assert result.stdout.startswith('OK '), result.stdout
        # Pull the count off the OK line so a regression that drops to zero
        # tools doesn't sneak past the startswith check.
        count = int(result.stdout.split()[1])
        assert count > 0, f"tool count must be positive, got {count}"

    def test_recall_tools_receive_request_context(self):
        probe = (
            "import daecore.server as srv\n"
            "names = ('recall_risks', 'recall_decisions', "
            "'recall_constraints', 'recall_mechanism', 'recall_procedure', "
            "'recall_timeline', 'recall_history')\n"
            "tools = srv.mcp._tool_manager._tools\n"
            "for name in names:\n"
            "    tool = tools[name]\n"
            "    assert tool.context_kwarg == 'ctx', "
            "f'{name} context={tool.context_kwarg!r}'\n"
            "    assert 'ctx' not in (tool.parameters.get('properties') or {}), "
            "f'{name} exposes ctx'\n"
            "print('OK')\n"
        )
        result = _run(probe)
        assert result.returncode == 0, (
            f"probe failed: rc={result.returncode}\n"
            f"stdout={result.stdout!r}\nstderr={result.stderr!r}"
        )
        assert result.stdout.strip() == 'OK', result.stdout

    def test_registered_tools_reject_unknown_arguments(self):
        probe = (
            "import daecore.server as srv\n"
            "from pydantic import ValidationError\n"
            "tools = srv.mcp._tool_manager._tools\n"
            "for name, tool in tools.items():\n"
            "    assert tool.parameters.get('additionalProperties') is False, "
            "f'{name} permits unknown arguments in its schema'\n"
            "health = tools['health']\n"
            "try:\n"
            "    health.fn_metadata.arg_model.model_validate({'unexpected': True})\n"
            "except ValidationError:\n"
            "    pass\n"
            "else:\n"
            "    raise AssertionError('health accepted an unknown argument')\n"
            "print('OK')\n"
        )
        result = _run(probe)
        assert result.returncode == 0, (
            f"probe failed: rc={result.returncode}\n"
            f"stdout={result.stdout!r}\nstderr={result.stderr!r}"
        )
        assert result.stdout.strip() == 'OK', result.stdout

    @pytest.mark.smoke
    def test_launcher_auto_mode_starts_daemon_and_calls_tools(self, tmp_path):
        """Real startup smoke: launcher auto-spawn must support MCP tool calls."""
        home = tmp_path / "home"
        home.mkdir()
        memory_home = tmp_path / "memory"
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        (docs_dir / "lessons.md").write_text(
            "- PATTERN: Real MCP smoke lesson for brief.\n",
            encoding="utf-8",
        )
        # The shared daemon deliberately owns one global config under
        # DAECORE_HOME; a workspace-launch DAECORE_CONFIG is ignored by the
        # server process. Put the fixture at that production-owned path so the
        # smoke proves the real resolution contract instead of accidentally
        # falling back to the production default model.
        config_path = home / "daecore.toml"
        index_path = tmp_path / "index.db"
        config_path.write_text(
            "schema_version = 1\n"
            "[index]\n"
            f"path = '{str(index_path).replace(os.sep, '/')}'\n"
            "[embedder]\n"
            "model = 'BAAI/bge-base-en-v1.5'\n"
            "[fusion]\n"
            "mode = 'rrf'\n"
            "[[sources]]\n"
            "name = 'lessons'\n"
            "path = 'docs/lessons.md'\n",
            encoding="utf-8",
        )

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]

        probe = f"""
import anyio
import json
import os
import signal
import sys
from pathlib import Path
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

home = Path({str(home)!r})
pidfile = home / "daemon.pid"

async def main():
    env = os.environ.copy()
    env.update({{
        "DAECORE_HOME": str(home),
        "DAECORE_CONFIG": {str(config_path)!r},
        "DAECORE_MEMORY_HOME": {str(memory_home)!r},
        "DAECORE_DAEMON_MODE": "auto",
        "DAECORE_DAEMON_PORT": {str(port)!r},
        "DAECORE_DISABLE_MIGRATION": "1",
        "DAECORE_EAGER_LOAD": "0",
        "DAECORE_SPAWN_TIMEOUT": "20",
        "PYTHONPATH": {str(SRC)!r},
    }})
    env.pop("DAECORE_DAEMON_URL", None)
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "daecore.scripts.mcp_launcher"],
        env=env,
        cwd={str(ROOT)!r},
    )
    try:
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                listed = await session.list_tools()
                names = [tool.name for tool in listed.tools]
                assert "health" in names, names
                assert "brief" in names, names
                assert "recall_history" in names, names
                health = await session.call_tool("health", {{}})
                assert not getattr(health, "isError", False), health
                # Exercise a real read tool without making this transport smoke
                # depend on a network model download. Model-backed retrieval is
                # covered by its own integration tests; recall_history has no
                # query embedding and still crosses the full MCP tool boundary.
                history = await session.call_tool("recall_history", {{}})
                assert not getattr(history, "isError", False), history
                print("OK", len(names))
    finally:
        if pidfile.exists():
            try:
                pid = int(json.loads(pidfile.read_text(encoding="utf-8"))["pid"])
            except Exception:
                pid = 0
            if pid > 0:
                try:
                    os.kill(pid, signal.SIGTERM)
                except OSError:
                    pass

anyio.run(main)
"""
        result = subprocess.run(
            [PYTHON, "-c", probe],
            capture_output=True,
            text=True,
            timeout=90,
            env={**{k: v for k, v in os.environ.items() if k != "DAECORE_CONFIG"},
                 # Rerank is default-on; a smoke test must not stage/download the
                 # reranker bundle in its bounded daemon subprocess.
                 "DAECORE_RERANK_MODE": "off"},
        )

        assert result.returncode == 0, (
            f"launcher MCP smoke failed: rc={result.returncode}\n"
            f"stdout={result.stdout!r}\nstderr={result.stderr!r}"
        )
        assert result.stdout.startswith("OK "), result.stdout

    @pytest.mark.smoke
    def test_install_readiness_probe_uses_a_real_http_mcp_session(self, tmp_path):
        """Install readiness must prove initialize + tools/list + health live."""
        home = tmp_path / "install-home"
        home.mkdir()
        memory_home = tmp_path / "install-memory"
        docs_dir = tmp_path / "install-docs"
        docs_dir.mkdir()
        (docs_dir / "lessons.md").write_text(
            "- PATTERN: Live install-readiness probe lesson.\n",
            encoding="utf-8",
        )
        config_path = tmp_path / "install-daecore.toml"
        index_path = tmp_path / "install-index.db"
        config_path.write_text(
            "schema_version = 1\n"
            "[index]\n"
            f"path = '{str(index_path).replace(os.sep, '/')}'\n"
            "[embedder]\n"
            "model = 'BAAI/bge-base-en-v1.5'\n"
            "[fusion]\n"
            "mode = 'rrf'\n"
            "[[sources]]\n"
            "name = 'lessons'\n"
            f"path = '{str(docs_dir / 'lessons.md').replace(os.sep, '/')}'\n",
            encoding="utf-8",
        )

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]

        probe = f"""
import json
import os
import signal
from pathlib import Path
from daecore.setup.install import _ensure_install_daemon, _probe_mcp_readiness

home = Path({str(home)!r})
pidfile = home / "daemon.pid"
os.environ.update({{
    "DAECORE_HOME": str(home),
    "DAECORE_CONFIG": {str(config_path)!r},
    "DAECORE_MEMORY_HOME": {str(memory_home)!r},
    "DAECORE_DAEMON_MODE": "auto",
    "DAECORE_DAEMON_PORT": {str(port)!r},
    "DAECORE_DISABLE_MIGRATION": "1",
    "DAECORE_EAGER_LOAD": "0",
    "DAECORE_SPAWN_TIMEOUT": "20",
}})
os.environ.pop("DAECORE_DAEMON_URL", None)
try:
    url, error = _ensure_install_daemon()
    assert url is not None, error
    result = _probe_mcp_readiness(url)
    assert result.verified, result
    assert "health" in result.tool_names, result.tool_names
    print("OK", len(result.tool_names))
finally:
    if pidfile.exists():
        try:
            pid = int(json.loads(pidfile.read_text(encoding="utf-8"))["pid"])
        except Exception:
            pid = 0
        if pid > 0:
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
"""
        result = subprocess.run(
            [PYTHON, "-c", probe],
            capture_output=True,
            text=True,
            timeout=90,
            env={
                **{k: v for k, v in os.environ.items() if k != "DAECORE_CONFIG"},
                "DAECORE_RERANK_MODE": "off",
            },
        )

        assert result.returncode == 0, (
            f"install MCP readiness probe failed: rc={result.returncode}\n"
            f"stdout={result.stdout!r}\nstderr={result.stderr!r}"
        )
        assert result.stdout.startswith("OK "), result.stdout
