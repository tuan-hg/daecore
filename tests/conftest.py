"""Pytest conftest -- working-tree sys.path bootstrap + zero-collection guard.

## sys.path bootstrap

The suite must exercise `src/daecore`, not the non-editable runtime snapshot
installed in the developer venv for MCP host use. Prepending src/ to sys.path
forces the working tree to win in tests while keeping normal daemon/consumer
commands decoupled from live source edits. The bootstrap is harmless when a
developer deliberately uses an editable install -- sys.path order doesn't
change what the editable .pth file points at.

After bootstrap, assert daecore.__file__ resolves under this repo's src/
so a misconfigured CI environment fails fast instead of silently testing
a stale installed copy.

## Zero-collection guard

Both `*Tests` (repo convention) and `Test*` (pytest default) are valid class
patterns per pyproject.toml. This guard catches files that match neither --
usually a class-name typo or a forgotten test prefix.

The guard only activates on full-suite runs (where config.args matches
testpaths). Targeted single-file runs are skipped to avoid false positives.

## Host-independent residency probe

Any test that drives a real index build consults a residency decision that
probes live VRAM/RAM. On a real host that shells out to nvidia-smi/pynvml and
yields a host-dependent verdict: a roomy reading proceeds, a constrained or
unknown one escalates to the offline maintenance path and raises. That verdict
is almost never what such a test means to exercise, so an autouse fixture pins
a roomy in-memory snapshot for the whole suite.

It lives here rather than per-directory because build-driving tests are spread
across at least ten directories and each new one silently reintroduced the
host dependence. Pinning at the root closes the class instead of tracking the
set by hand.

Three seams, because independent decisions bind `probe_memory_snapshot` in
their own module namespaces: the build kernel's gate (`retrieval.indexer`,
`retrieval.build.pipeline`) and the daemon's pre-build decision
(`operations.resource_posture`). Pinning one does not cover the others.

`DAECORE_RESIDENCY` is cleared rather than set: a forced mode is honored
verbatim and would bypass the memory legs entirely, masking the real
`decide()` this pin means to run on roomy inputs.

Tests that fake these seams themselves still win -- their patches apply after
this fixture -- and probe-level tests that call
`accelerator.probe_memory_snapshot` directly are untouched by these bindings.
"""
from __future__ import annotations

import os
import sys
import threading
from pathlib import Path

import pytest

from daecore.inference.accelerator import MemorySnapshot

# Large enough that decide() reads CORESIDENT with headroom to spare.
ROOMY_SNAPSHOT = MemorySnapshot(
    vram_total_mb=49152.0,
    vram_free_mb=40960.0,
    vram_source="test-roomy",
    ram_total_mb=65536.0,
    ram_available_mb=49152.0,
    ram_source="test-roomy",
)


@pytest.fixture(autouse=True)
def _isolated_rolling_windows(monkeypatch):
    """No test inherits process-wide calls or faults recorded by another."""
    from daecore.observability import rolling

    for name in ('MCP_CALLS', 'RECALLS', 'RERANK_ATTEMPTS'):
        monkeypatch.setattr(rolling, name, rolling.RollingWindow())
    monkeypatch.setattr(rolling, 'FAULTS', rolling.FaultWindow())


@pytest.fixture(autouse=True)
def _allow_deterministic_test_key(monkeypatch):
    """Keep encrypted-storage tests independent of the host's key providers.

    Encryption remains mandatory. The suite opts into the documented
    machine-derived development key so an isolated temporary database does not
    depend on the OS credential store, sealed-file state, or a developer's
    shell environment. Emptying the provisioning order is what makes that
    reachable: with no supported provider offered, provisioning lands on the
    override instead of writing real sealed files or credential entries for
    every temporary home.

    Tests that exercise provider selection itself re-patch the order, and
    security-posture tests clear the variable to exercise the production
    refusal.
    """
    from daecore.security import key_material

    monkeypatch.setenv("DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK", "1")
    monkeypatch.setattr(key_material, "provisioning_order", tuple)


@pytest.fixture(autouse=True)
def _fence_home_activation(monkeypatch):
    """No test may write the developer's real persistent DAECORE_HOME.

    Relocation activation writes user-scoped state outside any temporary
    directory: the Windows per-user environment key, or the shell profiles
    under ``Path.home()``. A test that reaches it repoints every future shell
    at a pytest temp directory that is deleted moments later. The writers are
    replaced with a loud failure rather than a no-op, so a test that means to
    exercise activation must say so by patching it deliberately.
    """
    from daecore.cli import relocate_commands
    from daecore.cli.relocate_commands import activation, move

    def _refuse(*_args, **_kwargs):
        raise AssertionError(
            'a test reached the real DAECORE_HOME activation writer. Patch '
            'apply_activation/restore_activation in the test that needs it.'
        )

    monkeypatch.setattr(activation, 'apply_activation', _refuse)
    monkeypatch.setattr(activation, 'restore_activation', _refuse)
    # Every module that binds the writer at import time needs its own
    # rebinding: patching the owning module does not reach a name another
    # module already copied. ``move`` is the only live caller; the package
    # re-exports both names, so a future test reaching them through the
    # package must hit the fence too.
    monkeypatch.setattr(move, 'apply_activation', _refuse)
    monkeypatch.setattr(relocate_commands, 'apply_activation', _refuse)
    monkeypatch.setattr(relocate_commands, 'restore_activation', _refuse)


@pytest.fixture(autouse=True)
def _pin_roomy_residency_probe(monkeypatch):
    """Pin every residency probe seam to a roomy snapshot (host-independent)."""
    from daecore.operations import resource_posture
    from daecore.retrieval import indexer
    from daecore.retrieval.build import pipeline

    monkeypatch.delenv("DAECORE_RESIDENCY", raising=False)
    monkeypatch.setattr(indexer, "probe_memory_snapshot", lambda **_k: ROOMY_SNAPSHOT)
    monkeypatch.setattr(pipeline, "probe_memory_snapshot", lambda **_k: ROOMY_SNAPSHOT)
    monkeypatch.setattr(
        resource_posture, "probe_memory_snapshot", lambda **_k: ROOMY_SNAPSHOT,
    )
    yield


@pytest.fixture
def canonical_store_authority():
    """Run a storage-focused test under one admitted direct coordinator."""
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    with operation_scope(
        INTERNAL_OPERATION_TYPES['canonical-store-mutation'],
        initiator=Initiator.INTERNAL,
    ):
        yield


@pytest.fixture
def generation_publication_authority():
    """Run generation publication tests under the registered refresh policy."""
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    with operation_scope(
        'daecore.cli.refresh',
        initiator=Initiator.INTERNAL,
    ):
        yield


@pytest.fixture
def absorb_authority():
    """Run workspace-intake tests under the registered absorb authority."""
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    with operation_scope(
        'daecore.cli.absorb',
        initiator=Initiator.CLI,
    ):
        yield


@pytest.fixture
def runtime_replacement_authority():
    """Run runtime-pointer tests under the registered update authority."""
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    with operation_scope(
        'daecore.cli.update',
        initiator=Initiator.CLI,
    ):
        yield


@pytest.fixture
def key_material_provision_authority():
    """Run keystore mutation tests under explicit provisioning authority."""
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    with operation_scope(
        INTERNAL_OPERATION_TYPES['key-material-provision'],
        initiator=Initiator.INTERNAL,
    ):
        yield


@pytest.fixture
def key_material_management_authority():
    """Run platform key-management tests under destructive authority."""
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    with operation_scope(
        INTERNAL_OPERATION_TYPES['key-material-management'],
        initiator=Initiator.INTERNAL,
    ):
        yield


@pytest.fixture
def host_configuration_authority():
    """Run host-integration writer tests under explicit authority."""
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    with operation_scope(
        INTERNAL_OPERATION_TYPES['host-configuration-mutation'],
        initiator=Initiator.INTERNAL,
    ):
        yield


@pytest.fixture
def configuration_authority():
    """Run configuration-writer tests under explicit authority."""
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    with operation_scope(
        INTERNAL_OPERATION_TYPES['configuration-mutation'],
        initiator=Initiator.INTERNAL,
    ):
        yield


@pytest.fixture
def artifact_prune_authority():
    """Run janitor execution tests under the registered scheduler policy."""
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    with operation_scope(
        BACKGROUND_ENTRYPOINT_OPERATION_TYPES['artifact-prune'],
        initiator=Initiator.SCHEDULER,
    ):
        yield


@pytest.fixture
def daemon_scheduler_authority():
    """Run scheduler-state tests under the registered scheduler policy."""
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    with operation_scope(
        BACKGROUND_ENTRYPOINT_OPERATION_TYPES['daemon-scheduler'],
        initiator=Initiator.SCHEDULER,
    ):
        yield


@pytest.fixture
def control_plane_authority():
    """Run lifecycle-control writer tests under explicit authority."""
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    with operation_scope(
        'daecore.cli.disable',
        initiator=Initiator.CLI,
    ):
        yield


@pytest.fixture
def index_and_store_write_authority():
    """Run index-build tests that also seed store rows under one registered
    policy. The projection-outbox background operation is the production
    surface that both mutates the canonical store and replaces index
    generations, so its claims are the exact superset these tests need."""
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    with operation_scope(
        BACKGROUND_ENTRYPOINT_OPERATION_TYPES['projection-outbox'],
        initiator=Initiator.SCHEDULER,
    ):
        yield


@pytest.fixture
def forget_executor_authority():
    """Run erasure-executor tests under the registered sweep capability.

    Due erasure executes only as the admitted `due-forget-sweep` background
    operation, whose canonical-store mutation claim is the exact production
    capability the executor and its guarded writes run under.
    """
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    with operation_scope(
        'daecore.background.due_forget_sweep',
        initiator=Initiator.SCHEDULER,
    ):
        yield


@pytest.fixture
def offline_store_replacement_authority():
    """Give low-level migration tests an explicit fenced-phase capability."""
    from daecore.operations.admission import admit_operation
    from daecore.operations.context import activate_operation_context
    from daecore.operations.contract import Initiator
    from daecore.operations.lease import acquire_operation_admission_lease

    context = admit_operation(
        'daecore.cli.store.restore',
        initiator=Initiator.CLI,
    )
    lease = acquire_operation_admission_lease(exclusive=True)
    assert lease is not None
    context.bind_admission_lease(lease)
    context._set_offline_phase('cutover')
    try:
        with activate_operation_context(context):
            yield
    finally:
        context.close()


@pytest.fixture(autouse=True)
def _isolate_external_control_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep lifecycle and operation-control artifacts out of the live profile."""
    external = tmp_path.parent / f'{tmp_path.name}-external-control'
    # A staged model in the operator's real profile must never leak into a
    # unit test that merely unsets an explicit bundle override. Besides making
    # outcomes machine-dependent, semantic-contract sealing would hash the
    # multi-gigabyte live bundle on every test build.
    monkeypatch.setenv('DAECORE_MODELS_HOME', str(external / 'models'))
    if os.name == 'nt':
        monkeypatch.setenv('LOCALAPPDATA', str(external / 'local-app-data'))
    else:
        monkeypatch.delenv('XDG_RUNTIME_DIR', raising=False)
        monkeypatch.setenv('XDG_STATE_HOME', str(external / 'xdg-state'))


@pytest.fixture(autouse=True)
def _reset_execution_profile_process_state():
    """Clear execution-profile process globals around every test.

    The circuit breaker (`profile.circuit`) and the profile-state stat memo
    are process-wide by design — a serving daemon wants exactly that — but a
    test that latches a role (five reranker failures) or seeds a temp-home
    record would otherwise leak into every later test in the process: an
    order-dependent failure no per-test home isolation can prevent. Both
    resets are dictionary clears, so the whole-suite cost is negligible."""
    from daecore.inference.profile import circuit, invalidate_cache

    circuit.reset_all_for_tests()
    invalidate_cache()
    yield
    circuit.reset_all_for_tests()
    invalidate_cache()


@pytest.fixture(autouse=True)
def _reset_loaded_daemon_process_state():
    """Keep daemon boot singletons from leaking between pytest examples.

    The reset is deliberately lazy: importing these modules from the root
    conftest would defeat parser and packaging tests that prove heavy daemon
    owners remain unloaded.  Once a test imports and arms one, both sides of
    the test boundary use its documented reset seam.
    """

    def _reset() -> None:
        for module_name, reset_name in (
            ('daecore.inference.model.assets', 'reset_read_only_model_home_for_tests'),
            ('daecore.daemon.attachments', 'reset_registry_for_tests'),
            ('daecore.daemon.drain', 'reset_controller_for_tests'),
            (
                'daecore.daemon.maintenance.quiescence',
                'reset_quiescence_controller_for_tests',
            ),
            ('daecore.server.transport', 'reset_transport_for_tests'),
            ('daecore.server.readiness', 'reset_coordinator_for_tests'),
            ('daecore.server.rate_limit', 'reset_rate_limiters_for_tests'),
            ('daecore.server.tool_runtime', '_reset_tool_runtime_for_tests'),
        ):
            module = sys.modules.get(module_name)
            reset = None if module is None else getattr(module, reset_name, None)
            if reset is not None:
                reset()

    _reset()
    yield
    _reset()


_ROOT = Path(__file__).resolve().parents[1]
_SRC = str(_ROOT / 'src')
if _SRC in sys.path:
    sys.path.remove(_SRC)
sys.path.insert(0, _SRC)

# Hermetic-suite guard: explicit operator model/provider overrides must not
# leak into collection. The per-test fixture above also isolates the staged
# model root before test bodies run.
for _ambient in ('DAECORE_CLASSIFIER_DIR', 'DAECORE_USE_GPU'):
    os.environ.pop(_ambient, None)

# Collection-time hermetic home: test modules that import ``daecore.server``
# run module-level config resolution during collection, before any fixture
# isolates the environment. The configuration authority fails closed on an
# established installation whose ``daecore.toml`` is missing or invalid, so
# collection must never resolve against the operator's real home (or any
# ambient DAECORE_HOME). The per-test isolation fixture below still owns
# test-body state — it removes DAECORE_HOME and sandboxes HOME/USERPROFILE
# for every test.
import tempfile as _tempfile  # noqa: E402

os.environ['DAECORE_HOME'] = _tempfile.mkdtemp(prefix='daecore-collect-home-')

# Fail fast if the bootstrap landed on a stale installed copy.
import daecore as _daecore_bootstrap_probe  # noqa: E402

_daecore_file = Path(_daecore_bootstrap_probe.__file__ or '').resolve()
_expected_prefix = (_ROOT / 'src' / 'daecore').resolve()
if not str(_daecore_file).startswith(str(_expected_prefix)):
    raise RuntimeError(
        f"conftest.py bootstrap failed: daecore resolved to {_daecore_file}, "
        f"not under {_expected_prefix}. Tests would exercise an installed "
        f"package instead of the working tree. Check sys.path bootstrap."
    )
del _daecore_bootstrap_probe


# Pre-load an MCPServer stub into sys.modules['mcp.server.mcpserver'] so test_server.py
# (which asserts on `server.mcp._tools` — a stub-only attribute) can run AFTER
# any other test file that triggers a real `mcp.server.mcpserver` import. Without
# this preload, the first file to import wins: if a non-server test causes
# daecore.server to be loaded under the real MCPServer, `server.mcp._tools`
# AttributeError fires throughout test_server.py's registration assertions.
#
# The stub mirrors _server_test_helpers.py:_FakeMCPServer so reload-driven
# re-registration produces the expected _tools/_prompts/_resources lists.
import types as _types  # noqa: E402

if 'mcp.server.mcpserver' not in sys.modules:
    _mcpserver = _types.ModuleType('mcp.server.mcpserver')

    class _FakeMCPServer:
        def __init__(self, *_args, **_kwargs):
            self._tools: list = []
            self._prompts: list = []
            self._resources: list = []
            self.middleware = list(_kwargs.get('middleware', ()))

        def tool(self, name=None, *, structured_output=None):
            def _decorator(fn):
                self._tools.append(name or fn.__name__)
                return fn
            return _decorator

        def prompt(self, name=None, **_kwargs):
            def _decorator(fn):
                self._prompts.append(name or fn.__name__)
                return fn
            return _decorator

        def resource(self, uri, **_kwargs):
            def _decorator(fn):
                self._resources.append(uri)
                return fn
            return _decorator

        def run(self, transport='stdio', **_kwargs):
            pass

    class _FakeContext:
        session = None
        request_context = None

    _mcpserver.MCPServer = _FakeMCPServer
    _mcpserver.Context = _FakeContext
    _ms = _types.ModuleType('mcp.server')
    _ms.mcpserver = _mcpserver
    _m = _types.ModuleType('mcp')
    _m.server = _ms
    sys.modules['mcp'] = _m
    sys.modules['mcp.server'] = _ms
    sys.modules['mcp.server.mcpserver'] = _mcpserver


def _load_real_mcp_protocol_types() -> None:
    """File-load the REAL mcp.types / mcp.shared.message next to the stub.

    The relay (mcp_launcher) and its tests construct genuine JSON-RPC frames.
    Importing these normally would execute mcp/__init__, which pulls in the
    real MCP server stack and defeats the stub above; loading the submodule
    FILES skips the package __init__ entirely. Dependency order matters:
    mcp.types first, so mcp.shared.message's `from mcp.types import ...`
    resolves through sys.modules instead of the stubbed package path.
    """
    import importlib.util as ilu
    from pathlib import Path as _Path

    saved = {
        name: sys.modules.pop(name)
        for name in list(sys.modules)
        if name == 'mcp' or name.startswith('mcp.')
    }
    try:
        spec = ilu.find_spec('mcp')
    finally:
        sys.modules.update(saved)
    if spec is None or not spec.submodule_search_locations:
        return
    pkg_dir = _Path(next(iter(spec.submodule_search_locations)))
    for dotted, relative, is_package in (
        ('mcp.types', 'types/__init__.py', True),
        ('mcp.shared', 'shared/__init__.py', True),
        ('mcp.shared.message', 'shared/message.py', False),
    ):
        if dotted in sys.modules:
            continue
        source = pkg_dir / relative
        if not source.exists():
            return
        sub_spec = ilu.spec_from_file_location(
            dotted,
            source,
            submodule_search_locations=[str(source.parent)] if is_package else None,
        )
        if sub_spec is None or sub_spec.loader is None:
            return
        module = ilu.module_from_spec(sub_spec)
        sys.modules[dotted] = module
        sub_spec.loader.exec_module(module)


_load_real_mcp_protocol_types()


@pytest.fixture(autouse=True)
def _daecore_env_isolation(tmp_path):
    """Isolate Daecore/user-home paths per test; restore on teardown.

    Tests must never write to the operator's real ``~/.daecore``. Server and
    memory tests exercise real logging/import paths, so sandbox the process
    home and sidecar logs unless an individual test intentionally overrides
    them. Keep ``DAECORE_HOME`` and native-memory host overrides unset here:
    several tests validate fallback through ``Path.home()`` and should not be
    masked by a global override.
    Snapshotting still matters because several legacy unittest-style tests
    mutate ``os.environ`` directly instead of using pytest's monkeypatch.
    """
    managed_non_daecore = {
        'HOME',
        'USERPROFILE',
        'CODEX_HOME',
        'COPILOT_HOME',
        'CLAUDE_CONFIG_DIR',
        'LOCALAPPDATA',
        'XDG_RUNTIME_DIR',
        'XDG_STATE_HOME',
    }
    snapshot = {
        k: v for k, v in os.environ.items()
        if k.startswith('DAECORE_') or k in managed_non_daecore
    }
    # Generated home/log state must not live inside a test workspace. Several
    # discovery tests intentionally scan the whole tmp_path; delayed worker
    # events would otherwise become accidental corpus candidates.
    isolated = tmp_path.parent / 'daecore-env' / tmp_path.name
    isolated_home = isolated / 'user-home'
    # The production control plane must remain outside every removable home.
    # Some tests deliberately model the whole ``tmp_path`` as DAECORE_HOME, so
    # place the per-test platform control base in a sibling, not beneath it.
    isolated_control = tmp_path.parent / 'daecore-control' / tmp_path.name
    for key in (
        'DAECORE_HOME',
        'DAECORE_MEMORY_HOME',
        'DAECORE_CONFIG',
        'DAECORE_INDEX',
        'DAECORE_PROFILE_LOG_PATH',
        'DAECORE_SEED_VENV',
        'CODEX_HOME',
        'COPILOT_HOME',
        'CLAUDE_CONFIG_DIR',
    ):
        os.environ.pop(key, None)
    os.environ.update({
        'HOME': str(isolated_home),
        'USERPROFILE': str(isolated_home),
        # The uninstall/startup control plane is intentionally independent of
        # DAECORE_HOME. Tests must isolate the platform base explicitly so a
        # real user-wide lifecycle or transaction record is never observed.
        'LOCALAPPDATA': str(isolated_control / 'local-app-data'),
        'XDG_STATE_HOME': str(isolated_control / 'xdg-state'),
        'DAECORE_QUERY_LOG_PATH': str(isolated / 'queries.jsonl'),
        'DAECORE_REINDEX_LOG_PATH': str(isolated / 'reindex_events.jsonl'),
    })
    os.environ.pop('XDG_RUNTIME_DIR', None)
    try:
        yield
    finally:
        # Server singleton workers resolve DAECORE_HOME when each operation is
        # recorded, not only when the thread starts. A drainer left alive by
        # one test can therefore write into the next test's sandbox while that
        # sandbox is being removed. Stop and drop the paired store singleton
        # before restoring the environment so every test owns all of its
        # background writes.
        server_state = sys.modules.get('daecore.server._state')
        if server_state is not None:
            drainer = getattr(server_state, '_outbox_drainer', None)
            if drainer is not None:
                drainer.stop()
            server_state._outbox_drainer = None
            server_state._memory_store = None
        # Telemetry sealing caches its key per process; a test that pinned an
        # explicit key (or explicit unavailability) must not leak that state
        # into the next test's lazy resolution.
        seal = sys.modules.get('daecore.observability.telemetry_seal')
        if seal is not None:
            seal.reset_telemetry_key()
        # Remove keys added during the test.
        for k in [k for k in os.environ if k.startswith('DAECORE_')]:
            if k not in snapshot:
                del os.environ[k]
        for k in managed_non_daecore:
            if k not in snapshot:
                os.environ.pop(k, None)
        # Restore values that existed before the test.
        for k, v in snapshot.items():
            os.environ[k] = v


@pytest.fixture(autouse=True)
def _disarm_mcp_tool_watchdog(_daecore_env_isolation, monkeypatch):
    """Zero the MCP tool deadline so no in-process test arms the watchdog.

    ``mcp_tool_guard`` resolves the deadline per call; at ``<= 0`` it runs the
    tool body inline — no worker thread, no ``daecore-timeout-hard-exit-*``
    watchdog whose ``os._exit(124)`` would kill the whole pytest session with
    no report. Timeout-behavior tests set their own value via monkeypatch,
    which applies after this fixture and wins.
    """
    monkeypatch.setenv('DAECORE_MCP_TOOL_TIMEOUT_SEC', '0')


@pytest.fixture(autouse=True)
def _no_abandoned_index_writers(_daecore_env_isolation):
    """Charge abandoned index writers to the test that abandoned them.

    Depends on ``_daecore_env_isolation`` so this teardown runs BEFORE the
    environment restore: server workers resolve home paths late, so a worker
    abandoned by this test must finish inside the sandbox it was spawned
    under, never against the restored environment or a later test's sandbox.
    """
    from tests._server_test_helpers import quiesce_abandoned_index_writers

    quiesce_abandoned_index_writers()
    yield
    quiesce_abandoned_index_writers()


_visited_test_files: set[str] = set()


def pytest_collect_file(parent, file_path):
    """Track every test_*.py file the collector visits (absolute path)."""
    if file_path.name.startswith("test_") and file_path.suffix == ".py":
        _visited_test_files.add(str(file_path.resolve()))


def _is_full_suite_selection(config) -> bool:
    """Treat equivalent spellings of the configured test root as one selection."""
    testpaths = list(config.getini("testpaths"))
    cli_args = list(config.args) or testpaths

    def _resolve(raw: str) -> str:
        if "::" in raw:
            return raw  # a node id is necessarily a targeted run
        path = Path(raw.replace("\\", "/"))
        if not path.is_absolute():
            path = config.rootpath / path
        return os.path.normcase(str(path.resolve()))

    return sorted(map(_resolve, cli_args)) == sorted(map(_resolve, testpaths))


def pytest_collection_modifyitems(config, items):
    """Fail loudly if a visited test file collects zero tests.

    Only runs on full-suite invocations (args == testpaths). Targeted runs
    like `pytest tests/test_foo.py` are intentionally skipped.
    """
    if not _is_full_suite_selection(config):
        return

    # Use item.path (pathlib.Path, pytest >= 7) for absolute resolved paths.
    collected_abs = {str(item.path.resolve()) for item in items}
    rootpath = config.rootpath.resolve()
    empty_files = []
    for abs_path in sorted(_visited_test_files):
        if abs_path not in collected_abs:
            try:
                from pathlib import Path
                rel = str(Path(abs_path).relative_to(rootpath)).replace("\\", "/")
            except ValueError:
                rel = abs_path
            empty_files.append(rel)
    if empty_files:
        raise RuntimeError(
            f"{len(empty_files)} test file(s) collected ZERO tests -- likely a "
            f"class-name typo or missing pattern: {empty_files}"
        )


@pytest.fixture
def native_text_searcher(tmp_path):
    from daecore import storage
    from daecore.retrieval.searcher import SemanticSearcher

    path = tmp_path / 'index.db'
    conn = storage.open_db(path)
    storage.init_schema(conn, embed_dim=3)
    instance = SemanticSearcher.__new__(SemanticSearcher)
    instance._reranker_lock = threading.RLock()
    instance._reranker_active = 0
    instance.conn = conn
    instance.resolved_db_path = str(path)
    instance._drift = None
    instance._reranker = None
    instance._init_reranker = lambda: None
    yield instance
    instance.close()

@pytest.fixture
def controlled_embedder_assets(tmp_path, monkeypatch):
    """Controlled model inputs for builds that supply their own embedding double.

    Publication and residency still run normally. Real asset staging and passage
    geometry have separate integration coverage.
    """
    from tests._helpers.build_contract import install_controlled_embedder_assets

    return install_controlled_embedder_assets(tmp_path, monkeypatch)


@pytest.fixture
def controlled_embedder(controlled_embedder_assets, monkeypatch):
    """Real build and publication plumbing with deterministic model inputs."""
    from daecore.retrieval import indexer
    from tests._helpers.embedders import FakeEmbedder

    embedder = FakeEmbedder(dim=768)
    monkeypatch.setattr(indexer, 'make_embedder', lambda *_args, **_kwargs: embedder)
    return embedder
