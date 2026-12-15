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

from tests._helpers.daemon_boot_log import boot_log_on_failure
from tests._helpers.memory_revisions import ABSENT_REVISION
from tests._helpers.processes import PROCESS_START

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
PYTHON = sys.executable


def _run(probe: str, *, timeout: int = 120) -> subprocess.CompletedProcess:
    """Run a ``python -c`` probe in a fresh subprocess with clean DAECORE env."""
    env = os.environ.copy()
    return subprocess.run(
        [PYTHON, '-c', PROCESS_START + probe],
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout,
    )


class RealMcpImportTests:

    def test_server_constructs_real_mcpserver_instance(self):
        """Application construction must return the real MCPServer."""
        probe = (
            "import daecore.server.application as srv; "
            "from mcp.server.mcpserver import MCPServer; "
            "cls = type(srv.create_application(srv.AgentFeatures(classifier_installed=True))); "
            "assert isinstance(srv.create_application(srv.AgentFeatures(classifier_installed=True)), MCPServer), f'wrong server: {cls}'; "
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
            "import daecore.server.application as srv; "
            "fm = srv.create_application(srv.AgentFeatures(classifier_installed=True)); "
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
        """The application must register tools on the real server.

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
            "import daecore.server.application as srv\n"
            "tools = asyncio.run(srv.create_application(srv.AgentFeatures(classifier_installed=True)).list_tools())\n"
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
            "import daecore.server.application as srv\n"
            "names = ('recall', 'browse', 'recent_context', "
            "'inspect')\n"
            "tools = srv.create_application(srv.AgentFeatures(classifier_installed=True))._tool_manager._tools\n"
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
            "import daecore.server.application as srv\n"
            "from pydantic import ValidationError\n"
            "tools = srv.create_application(srv.AgentFeatures(classifier_installed=True))._tool_manager._tools\n"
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
            "assert set(remember.parameters['properties']) == {'content', 'model', 'citations', 'readopt'}, "
            "remember.parameters\n"
            "try:\n"
            "    remember.fn_metadata.arg_model.model_validate("
            "{'content': 'valid', 'model': None, 'origin': 'forged'})\n"
            "except ValidationError:\n"
            "    pass\n"
            "else:\n"
            "    raise AssertionError('remember accepted forged provenance')\n"
            "annotate = tools['annotate_memory']\n"
            "assert set(annotate.parameters['properties']) == "
            "{'id', 'content', 'model', 'memory_revision', 'operation', 'note_id', "
            "'references'}, annotate.parameters\n"
            "try:\n"
            "    annotate.fn_metadata.arg_model.model_validate({"
            "'id': 'mem_' + 'a' * 64, 'content': 'note', "
            f"'model': None, 'memory_revision': {ABSENT_REVISION!r}, 'annotation_class': 'confirmed'}})\n"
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

    def test_registered_remember_stamps_fallback_host_provenance(self, tmp_path):
        """The registered call keeps declared model separate from trusted host provenance."""
        probe = (
            "import asyncio, json, os, tempfile\n"
            "from pathlib import Path\n"
            f"with tempfile.TemporaryDirectory(dir={str(tmp_path)!r}) as raw:\n"
            "    os.environ['DAECORE_HOME'] = str(Path(raw) / 'home')\n"
            "    os.environ['DAECORE_MODELS_HOME'] = str(Path(raw) / 'models')\n"
            "    os.environ['DAECORE_MODELS_READ_ONLY'] = '1'\n"
            "    os.environ['DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK'] = '1'\n"
            "    from daecore.memory.records import schema\n"
            "    from tests._helpers.memory_text import offline_memory_text_window\n"
            "    schema.memory_text_window = offline_memory_text_window  # this home prepares no models\n"
            "    import daecore.server.application as srv\n"
            "    tool = srv.create_application(srv.AgentFeatures(classifier_installed=True))._tool_manager._tools['remember']\n"
            "    assert set(tool.parameters['properties']) == {'content', 'model', 'citations', 'readopt'}\n"
            "    result = asyncio.run(tool.run(\n"
            "        {'content': 'Registered fallback provenance proof', 'model': None}, None\n"
            "    ))\n"
            "    body = result.content[0].text\n"
            "    assert json.loads(result.content[0].text)['outcome'] == 'created', result\n"
            "    from daecore.server.lifecycle import get_context, close_serving\n"
            "    record = get_context().memory_store().list_records()[0]\n"
            "    assert record.origin_subtype == 'host-agent'\n"
            "    close_serving()\n"
            "print('OK')\n"
        )
        result = _run(probe)
        assert result.returncode == 0, (
            f"probe failed: rc={result.returncode}\n"
            f"stdout={result.stdout!r}\nstderr={result.stderr!r}"
        )
        assert result.stdout.strip() == 'OK', result.stdout

    @pytest.mark.smoke
    def test_launcher_auto_mode_starts_daemon_and_calls_tools(
        self, tmp_path, monkeypatch, runtime_replacement_authority,
    ):
        """Real startup smoke: launcher auto-spawn must support MCP tool calls."""
        home = tmp_path / "home"
        home.mkdir()
        monkeypatch.setenv('DAECORE_HOME', str(home))
        interpreter = _managed_connection(home)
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
        config_path.write_text("schema_version = 2\n", encoding="utf-8")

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
        command={interpreter!r},
        args=["-I", "-m", "daecore.scripts.mcp_launcher"],
        env=env,
        cwd={str(ROOT)!r},
    )
    try:
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                initialized = await session.initialize()
                instructions = initialized.instructions
                assert instructions is not None
                assert "DAECORE CAPABILITY MAP" in instructions, instructions
                assert "daecore://capabilities" in instructions, instructions
                listed = await session.list_tools()
                names = [tool.name for tool in listed.tools]
                for tool in listed.tools:
                    assert tool.output_schema is None, tool.name
                assert set(names) == {{
                    "annotate_memory",
                    "browse",
                    "correct_memory",
                    "explore_link",
                    "fetch_stats",
                    "health",
                    "inspect",
                    "recall",
                    "recent_context",
                    "remember",
                    "revert_correction",
                    "update_citations",
                }}, names
                resources = await session.list_resources()
                resource_uris = {{str(resource.uri) for resource in resources.resources}}
                assert "daecore://capabilities" in resource_uris, resource_uris
                capability_result = await session.read_resource("daecore://capabilities")
                capability_payload = json.loads(capability_result.contents[0].text)
                assert capability_payload["catalog_digest"][:16] in instructions
                assert capability_payload["intent_resolved"] is True
                invalid_walk = await session.call_tool("explore_link", {{"root": ""}})
                assert invalid_walk.is_error, invalid_walk
                assert len(invalid_walk.content) == 1 and invalid_walk.structured_content is None
                refused_walk = json.loads(invalid_walk.content[0].text)
                assert refused_walk['error']['code'] == 'invalid_request', refused_walk
                assert not {{'tool', 'ok'}} & refused_walk.keys(), refused_walk
                health = await session.call_tool("health", {{}})
                assert not health.is_error, health
                assert not {{"tool", "ok"}} & json.loads(health.content[0].text).keys(), health
                # Exercise a real read tool without making this transport smoke
                # depend on a network model download. Model-backed retrieval is
                # covered by its own integration tests; recent_context has no
                # query embedding and still crosses the full MCP tool boundary.
                history = await session.call_tool("recent_context", {{}})
                assert not history.is_error, history
                assert not {{"tool", "ok"}} & json.loads(history.content[0].text).keys(), history
                assert len(history.content) == 1 and history.structured_content is None
                assert all(isinstance(item['content'], str) and item['content']
                           for item in json.loads(history.content[0].text).get('items', []))

                # This home prepares no models, so the real path cannot measure new text and says how to fix it.
                remembered = await session.call_tool(
                    "remember",
                    {{"content": "Real registered MCP remember path preserves durable rights.", "model": "claude-test"}},
                )
                assert remembered.is_error and len(remembered.content) == 1, remembered
                refusal = json.loads(remembered.content[0].text)
                assert refusal["error"]["code"] == "invalid_request", refusal
                assert "`daecore setup`" in refusal["error"]["message"], refusal
                assert not {{"tool", "ok"}} & refusal.keys(), refusal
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
        with boot_log_on_failure(home):
            result = subprocess.run(
                [PYTHON, "-c", PROCESS_START + probe],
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


def _managed_connection(home):
    """Run the launcher and its service from one disposable, selected runtime."""
    import shutil
    import sysconfig
    import venv

    from daecore.daemon import runtime
    from tests._helpers.relay_install import bundled_runtime
    from tests._helpers.runtime_targets import entry_python, make_runtime_target, site_packages
    from tests.relay.contract._native import source_command

    command = source_command()
    target = make_runtime_target(home)
    # POSIX venv leaves an existing bin/python alone. Remove only the
    # structural fixture's empty placeholder before creating a real one.
    stub = Path(entry_python(target))
    assert stub.is_relative_to(home) and stub.stat().st_size == 0
    stub.unlink()
    venv.EnvBuilder(with_pip=False).create(target)
    bundled_runtime(target, program=Path(command[0]).read_bytes(),
                    helper=Path(command[-1]).read_bytes(), notices=b'test')
    site = site_packages(target)
    shutil.copytree(SRC / 'daecore', site / 'daecore', dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copyfile(SRC / '_daecore_entry.py', site / '_daecore_entry.py')
    # Reuse the test runner's installed dependencies, including pywin32's
    # site initialization. Neither child depends on an inherited PYTHONPATH.
    (site / 'dependencies.pth').write_text(
        f"import site; site.addsitedir({sysconfig.get_path('purelib')!r})\n", encoding='utf-8',
    )
    runtime.publish_relay(target)
    runtime.flip_to(target)
    assert runtime.selected_native_relay().runtime == target
    return entry_python(target)
