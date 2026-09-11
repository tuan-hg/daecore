"""Real-MCP integration smoke test — guards against MCPServer-stub blind spots.

`tests/conftest.py` installs a fake `mcp.server.mcpserver` module for the
whole pytest process so server registration assertions can introspect
``_tools`` / ``_prompts`` / ``_resources`` lists. The fake covers most
unit-test needs but masks any real-MCP regression — a broken settings
contract, instructions handling, or `streamable_http_app` wrapper would
ship undetected.

These tests spawn fresh subprocesses (clean ``sys.modules``, no conftest
stubs) and assert ``daecore.server`` imports under the real MCP
package, that the registered ``mcp`` instance is the real MCPServer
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
    return subprocess.run(
        [PYTHON, '-c', probe],
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout,
    )


class RealMcpImportTests:

    def test_server_constructs_real_mcpserver_instance(self):
        """daecore.server.mcp must be the real MCPServer, not the test fake."""
        probe = (
            "import daecore.server as srv; "
            "cls = type(srv.mcp); "
            "assert cls.__name__ == 'MCPServer', f'wrong class name: {cls.__name__}'; "
            "assert cls.__module__ == 'mcp.server.mcpserver.server', "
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
        """The HTTP transport wrapper must be reachable on the real MCPServer."""
        probe = (
            "import daecore.server as srv; "
            "fm = srv.mcp; "
            # streamable_http_app is the entrypoint used by run_http;
            # if MCPServer's API changes, this catches it before prod.
            "assert hasattr(fm, 'streamable_http_app'), "
            "    f'real MCPServer missing streamable_http_app: {dir(fm)}'; "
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

    def test_tools_actually_register_on_real_mcpserver(self):
        """Every ``@mcp.tool()`` decorator must produce a live registration.

        Class-identity alone (test above) doesn't catch a regression where
        the real MCPServer silently drops registrations — wrong decorator
        signature, async-vs-sync mismatch, version-API drift. Listing the
        registered tools and asserting non-empty closes that class of bug.

        MCPServer's public ``list_tools()`` is async. The probe is multi-line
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
            "    raise AssertionError(f'no listable tool surface on MCPServer {dir(srv.mcp)}')\n"
            "assert len(tools) > 0, f'no tools registered on real MCPServer: {tools}'\n"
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
            "names = ('recall', 'recall_timeline', 'recent_context', "
            "'inspect_memory')\n"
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
            "remember = tools['remember']\n"
            "assert set(remember.parameters['properties']) == {'content'}, "
            "remember.parameters\n"
            "try:\n"
            "    remember.fn_metadata.arg_model.model_validate("
            "{'content': 'valid', 'origin': 'forged'})\n"
            "except ValidationError:\n"
            "    pass\n"
            "else:\n"
            "    raise AssertionError('remember accepted forged provenance')\n"
            "annotate = tools['annotate_memory']\n"
            "assert set(annotate.parameters['properties']) == "
            "{'target_memory_id', 'content', 'evidence_refs'}, annotate.parameters\n"
            "try:\n"
            "    annotate.fn_metadata.arg_model.model_validate({"
            "'target_memory_id': 'mem_' + 'a' * 64, 'content': 'note', "
            "'annotation_class': 'confirmed'})\n"
            "except ValidationError:\n"
            "    pass\n"
            "else:\n"
            "    raise AssertionError('annotate accepted the retired class field')\n"
            "print('OK')\n"
        )
        result = _run(probe)
        assert result.returncode == 0, (
            f"probe failed: rc={result.returncode}\n"
            f"stdout={result.stdout!r}\nstderr={result.stderr!r}"
        )
        assert result.stdout.strip() == 'OK', result.stdout

    def test_registered_remember_stamps_fallback_host_provenance(self):
        """The real registered call has one content-only trusted interface."""
        probe = (
            "import asyncio, os, tempfile\n"
            "from pathlib import Path\n"
            "with tempfile.TemporaryDirectory(dir=r'C:\\\\tmp') as raw:\n"
            "    os.environ['DAECORE_HOME'] = str(Path(raw) / 'home')\n"
            "    os.environ['DAECORE_MODELS_HOME'] = str(Path(raw) / 'models')\n"
            "    os.environ['DAECORE_MODELS_READ_ONLY'] = '1'\n"
            "    os.environ['DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK'] = '1'\n"
            "    import daecore.server as srv\n"
            "    from daecore.memory import engine\n"
            "    engine._get_write_classifier = lambda: None\n"
            "    tool = srv.mcp._tool_manager._tools['remember']\n"
            "    assert set(tool.parameters['properties']) == {'content'}\n"
            "    result = asyncio.run(tool.run(\n"
            "        {'content': 'Registered fallback provenance proof'}, None\n"
            "    ))\n"
            "    body = result.content[0].text\n"
            "    assert 'disposition: created' in body, body\n"
            "    assert 'source: host-agent' in body, body\n"
            "    assert result.structured_content['origin_subtype'] == 'host-agent', result\n"
            "    assert result.structured_content['outcome'] == 'created', result\n"
            "    record = srv._get_memory_store().list_records()[0]\n"
            "    assert record.origin_subtype == 'host-agent'\n"
            "    drainer = srv._state._outbox_drainer\n"
            "    if drainer is not None:\n"
            "        drainer.stop()\n"
            "    srv._get_memory_store().close()\n"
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
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        (docs_dir / "lessons.md").write_text(
            "- PATTERN: Real MCP smoke lesson for brief.\n",
            encoding="utf-8",
        )
        # The shared daemon owns one configuration authority under DAECORE_HOME.
        # Put the fixture at that production-owned path so the smoke proves
        # the real resolution contract instead of accidentally falling back
        # to the production default model. (Corpus sources live in workspace
        # stanzas; this transport smoke registers none.)
        config_path = home / "daecore.toml"
        index_path = tmp_path / "index.db"
        config_path.write_text(
            "schema_version = 2\n"
            "[index]\n"
            f"path = '{str(index_path).replace(os.sep, '/')}'\n",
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
        "DAECORE_DAEMON_MODE": "auto",
        "DAECORE_DAEMON_PORT": {str(port)!r},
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
                initialized = await session.initialize()
                assert initialized.instructions is not None
                assert "DAECORE CAPABILITY MAP" in initialized.instructions
                assert "daecore://capabilities" in initialized.instructions
                listed = await session.list_tools()
                names = [tool.name for tool in listed.tools]
                for tool in listed.tools:
                    schema = tool.output_schema or {{}}
                    assert schema.get('type') == 'object', (tool.name, schema)
                    assert {{'tool', 'ok', 'outcome', 'code', 'error', 'retryable'}} <= set(
                        schema.get('required') or ()), (tool.name, schema)
                assert set(names) == {{
                    "annotate_memory",
                    "health",
                    "inspect_memory",
                    "merge_memories",
                    "recall",
                    "recent_context",
                    "recall_timeline",
                    "remember",
                    "revert_correction",
                    "supersede_memory",
                }}, names
                resources = await session.list_resources()
                resource_uris = {{str(resource.uri) for resource in resources.resources}}
                assert "daecore://capabilities" in resource_uris, resource_uris
                capability_result = await session.read_resource("daecore://capabilities")
                capability_payload = json.loads(capability_result.contents[0].text)
                assert capability_payload["catalog_digest"][:16] in initialized.instructions
                assert capability_payload["intent_resolved"] is True
                health = await session.call_tool("health", {{}})
                assert not getattr(health, "isError", False), health
                assert health.structured_content["tool"] == "health", health.structured_content
                assert health.structured_content["ok"] is True, health.structured_content
                # Exercise a real read tool without making this transport smoke
                # depend on a network model download. Model-backed retrieval is
                # covered by its own integration tests; recent_context has no
                # query embedding and still crosses the full MCP tool boundary.
                history = await session.call_tool("recent_context", {{}})
                assert not getattr(history, "isError", False), history
                assert history.structured_content["tool"] == "recent_context", history.structured_content
                assert history.structured_content["ok"] is True, history.structured_content
                assert history.content[0].text.startswith('Recent context:'), history.content
                assert all('text' not in item and 'excerpt' not in item
                           for item in history.structured_content['items'])
                remembered = await session.call_tool(
                    "remember",
                    {{"content": "Real registered MCP remember path preserves durable rights."}},
                )
                assert not getattr(remembered, "isError", False), remembered
                remembered_text = "\\n".join(
                    getattr(block, "text", "") for block in remembered.content
                )
                assert "disposition: created" in remembered_text, remembered_text
                assert "mem_" in remembered_text, remembered_text
                packet = remembered.structured_content
                assert packet["tool"] == "remember" and packet["outcome"] == "created", packet
                assert packet["memory_id"].startswith("mem_") and packet["committed"] is True, packet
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
            env={**os.environ,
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
        config_path = home / "daecore.toml"
        index_path = tmp_path / "install-index.db"
        config_path.write_text(
            "schema_version = 2\n"
            "[index]\n"
            f"path = '{str(index_path).replace(os.sep, '/')}'\n",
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
    "DAECORE_DAEMON_MODE": "auto",
    "DAECORE_DAEMON_PORT": {str(port)!r},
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
                **os.environ,
                "DAECORE_RERANK_MODE": "off",
            },
        )

        assert result.returncode == 0, (
            f"install MCP readiness probe failed: rc={result.returncode}\n"
            f"stdout={result.stdout!r}\nstderr={result.stderr!r}"
        )
        assert result.stdout.startswith("OK "), result.stdout
