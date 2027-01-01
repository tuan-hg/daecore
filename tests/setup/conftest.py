"""Real installer state with controlled command and daemon I/O boundaries."""

from __future__ import annotations

import io
import logging
from contextlib import asynccontextmanager
from dataclasses import replace
from types import SimpleNamespace

import pytest

from daecore.setup import render as render_mod
from tests._helpers.setup import allow_source_checkout_setup
from tests.setup._rendering import interpreter_layout


@pytest.fixture(autouse=True)
def _setup_from_this_checkout(monkeypatch):
    """Setup tests run setup from this checkout; the refusal's own tests point the check back at it."""
    allow_source_checkout_setup(monkeypatch)


@pytest.fixture
def relay_renderer(tmp_path, monkeypatch):
    """A stable base interpreter for host rendering; no process is launched."""
    from pathlib import Path

    runtime = interpreter_layout(monkeypatch, tmp_path)
    base = Path(runtime.base_prefix)
    return base / ('pythonw.exe' if runtime.platform == 'win32' else 'python')


@pytest.fixture
def wired(tmp_path, monkeypatch, relay_renderer):
    """An isolated user environment with every host root redirected.

    Every host writes under the user home, %APPDATA% or one of the two
    host-home overrides, so redirecting those roots is the whole isolation.
    """
    home = tmp_path / 'home'
    home.mkdir()
    codex = tmp_path / 'codex'
    copilot = tmp_path / 'copilot'
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.setenv('USERPROFILE', str(home))
    monkeypatch.setenv('APPDATA', str(home / 'AppData' / 'Roaming'))
    monkeypatch.setenv('CODEX_HOME', str(codex))
    monkeypatch.setenv('COPILOT_HOME', str(copilot))
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'daecore-home'))
    monkeypatch.chdir(tmp_path)
    # The relay fixture pins the base interpreter; public CLI hooks stay stable.
    monkeypatch.setattr(render_mod, 'find_executable', lambda name: f'C:/bin/{name}.exe')
    return SimpleNamespace(
        home=home,
        codex=codex,
        copilot=copilot,
        claude_rule=home / '.claude' / 'rules' / 'daecore-continuity.md',
        claude_mcp=home / '.claude.json',
        cursor_mcp=home / '.cursor' / 'mcp.json',
        codex_config=codex / 'config.toml',
        codex_agents=codex / 'AGENTS.md',
        copilot_mcp=copilot / 'mcp-config.json',
    )


@pytest.fixture
def no_detected_hosts(wired, monkeypatch):
    """Setup finds no agent app, so it writes only the files that every installation gets."""
    from daecore.setup.hosts import HOST_KEYS

    monkeypatch.setattr('daecore.setup.detection.detect_all', lambda: {
        host: SimpleNamespace(detected=False) for host in HOST_KEYS
    })
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    with operation_scope('daecore.cli.setup', initiator=Initiator.CLI):
        yield wired


@pytest.fixture
def install_project(tmp_path, monkeypatch):
    user = tmp_path / "user"
    codex = user / ".codex"
    codex.mkdir(parents=True)
    for name, path in {
        "HOME": user,
        "USERPROFILE": user,
        "CODEX_HOME": codex,
        "COPILOT_HOME": user / ".copilot",
        "DAECORE_HOME": user / ".daecore",
    }.items():
        monkeypatch.setenv(name, str(path))
    project = tmp_path / "workspace"
    project.mkdir()
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    with operation_scope("daecore.cli.install", initiator=Initiator.CLI):
        yield project


@pytest.fixture(autouse=True)
def setup_hardware(monkeypatch):
    """Setup examples use a CPU-only machine unless a test supplies hardware."""
    from daecore.inference.profile import HardwareSnapshot

    monkeypatch.setattr('daecore.inference.profile.probe_hardware',
                        lambda: HardwareSnapshot(platform='win32', machine='AMD64',
                                                 gpu_detected=False, gpu_detail='no GPU', gpu_vendor=None))


@pytest.fixture
def setup_passage_geometry(monkeypatch):
    """One passage geometry for setup's builds and imports, as the product uses one: the build helper's."""
    from daecore.inference import passage_geometry
    from tests._helpers.chunk_geometry import character_geometry

    monkeypatch.setattr(passage_geometry, 'passage_geometry_for_config', lambda *_args, **_kwargs: character_geometry())


@pytest.fixture
def install_commands(monkeypatch, setup_passage_geometry):
    """Replace costly external work, keeping plan construction and application real.

    Tests choose command faults and SDK responses at their public boundaries.
    Setup file writes, workspace registration, consent, frozen source validation,
    operation admission, result classification, and ordering all still execute.
    """
    import sys
    from pathlib import Path

    from mcp import types

    from daecore.doctor.contracts import DoctorVerdict
    from daecore.health_readiness import HEALTH_READINESS_META_KEY, HealthReadiness
    from daecore.server.tool_inventory import PUBLIC_MCP_TOOL_NAMES
    from daecore.setup.bootstrap.types import InstallCommands
    from tests._helpers.doctor import doctor_result

    monkeypatch.setattr("daecore.daemon.runtime.current_target", lambda: Path(sys.prefix))
    calls = []
    state = {
        "calls": calls,
        "models": 0,
        "refresh": 0,
        "doctor": 0,
        "health": types.CallToolResult(
            content=[types.TextContent(type="text", text="unrelated health wording")],
            _meta={
                HEALTH_READINESS_META_KEY: HealthReadiness(
                    memory="ready", index="ready", chunk_count=7
                ).as_metadata()
            },
        ),
        "tools": tuple(sorted(PUBLIC_MCP_TOOL_NAMES)),
        "result": doctor_result(),
        "rendered": [],
        "reconciliations": (),
    }

    def command(name):
        def run(args, **kwargs):
            calls.append((name, args, kwargs))
            outcome = state[name]
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        return run

    def campaign(**kwargs):
        calls.append(("doctor", None, kwargs))
        return doctor_result(DoctorVerdict.FAILED) if state['doctor'] else state['result']

    state["commands"] = InstallCommands(
        prepare_models=command("models"), refresh=command("refresh"),
    )
    monkeypatch.setattr("daecore.doctor.session.run_doctor", campaign)
    # The simulated daemon never creates its health record, so setup would wait
    # out the whole limit. test_install_doctor.py covers the wait itself.
    monkeypatch.setattr('daecore.setup.bootstrap.doctor.await_health_record', lambda _config: None)
    monkeypatch.setattr('daecore.doctor.render.render_human', lambda result, **_kw: state['rendered'].append(result))
    monkeypatch.setattr(
        "daecore.inference.accelerator.verify_runtime_provider", lambda *_a, **_kw: (True, "CPU")
    )
    monkeypatch.setattr(
        "daecore.inference.hardware.inspect_runtime_identity",
        lambda *_a: ("cpu", "test-runtime"),
    )
    monkeypatch.setattr("daecore.reconcile.plan_current", lambda *_a: state["reconciliations"])
    monkeypatch.setattr("daecore.daemon.trust.daemon_trusted", lambda *_a, **_kw: True)
    from tests._helpers.daemon_tls import fixture_certificate

    # The simulated daemon has no socket; construct the real pinned SDK client
    # with a valid public certificate before the controlled transport takes over.
    monkeypatch.setattr('daecore.relay_support.identity.endpoint_identity',
                        lambda *_a, **_kw: (fixture_certificate(), 'test-daemon-secret'))

    @asynccontextmanager
    async def transport(*_args, **_kwargs):
        calls.append(("connect", None, {}))
        yield None, None

    class Session:
        def __init__(self, *_args):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            pass

        async def initialize(self):
            calls.append(("initialize", None, {}))

        async def list_tools(self):
            calls.append(("tools", None, {}))
            return types.ListToolsResult(
                tools=[
                    types.Tool(name=name, inputSchema={"type": "object"}) for name in state["tools"]
                ]
            )

        async def call_tool(self, name, args):
            calls.append((name, args, {}))
            # Noise suppression is observed inside the actual installer probe.
            logging.getLogger("mcp.client.streamable_http").info("test SDK handshake noise")
            outcome = state["health"]
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

    monkeypatch.setattr("mcp.client.streamable_http.streamable_http_client", transport)
    monkeypatch.setattr("mcp.ClientSession", Session)
    return state


@pytest.fixture
def apply_install_plan(install_project, request):
    from daecore import term
    from daecore.setup import bootstrap as install
    from daecore.setup.bootstrap.types import InstallOptions

    def run(*, on_step=None, **changes):
        # Resolved at the first run, so a test may restore real transports
        # after the command fakes are installed and before planning.
        commands = request.getfixturevalue("install_commands")["commands"]
        options = replace(
            InstallOptions(
                skip=frozenset(),
                yes=True,
                refresh_templates=False,
                host=("codex",),
                commands=commands,
            ),
            **changes,
        )
        with term.lifecycle("install test", stream=io.StringIO()) as flow:
            plan = install.prepare_install(options, flow=flow)
            try:
                return plan, install.apply_install(plan, flow=flow, on_step=on_step)
            finally:
                plan.close()

    return run


@pytest.fixture
def corpus(install_project):
    from daecore.config import authority_config_path
    from daecore.workspace.registry import WorkspaceEntry
    from tests._helpers.workspace_registry import register_workspace

    docs = install_project / "docs"
    docs.mkdir()
    (docs / "guide.md").write_text(
        "# Project guide\n\n" + "The project stores documents and their durable decisions.\n" * 20
    )
    register_workspace(
        WorkspaceEntry(
            workspace_id="ws-install", display_name="install", root_path=str(install_project)
        )
    )
    path = authority_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        'schema_version = 2\n[workspace."ws-install".discovery]\nenabled = false\n'
        '[[workspace."ws-install".sources]]\nname = "docs"\npath = "docs"\nfiles = ["/*.md"]\n'
    )
    return install_project


@pytest.fixture
def indexed_corpus(corpus, monkeypatch):
    from daecore.config import load_config
    from daecore.retrieval.rebuild import build_global_index
    from daecore.workspace.registry import load_registry
    from tests._helpers.model_stubs import model_free_release_stack

    with model_free_release_stack(monkeypatch=monkeypatch):
        config = load_config()
        build_global_index(config, load_registry())
        yield corpus, config
