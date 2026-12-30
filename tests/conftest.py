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

## Host-independent build capacity

A root fixture pins the shared build-planning capture to explicit roomy
capacities and model needs. Native inference and memory-owner tests keep their
own probe seams. Tests exercising planning replace the capture after this
fixture; no ambient device or host load can select their operation posture.

## Operation hooks

Every Daecore process installs the daemon side's operation hooks when it
starts: the reader of the installation barriers, the recovery adapters and
the event log. Without them admission refuses work that must respect
maintenance, recovery refuses, and operation events are dropped. The test
process installs them once, as a process entry does.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
from hypothesis import settings as hypothesis_settings

# Importing numpy reserves an OpenBLAS buffer per CPU thread, hundreds of MB
# of commit charge on a many-core host, and parallel workers already occupy
# every core. Set before anything imports numpy; an explicit value wins.
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

# Property tests check what holds for every generated input, not how fast one
# example runs: a loaded machine stretches an example past any fixed limit, and
# Hypothesis reports that as a failure. Test modules set only the example count.
hypothesis_settings.register_profile('daecore', deadline=None)
hypothesis_settings.load_profile('daecore')


@pytest.fixture(autouse=True, scope='session')
def _operation_hooks():
    from daecore.daemon import operation_hooks

    operation_hooks.install()


@pytest.fixture(autouse=True)
def _isolated_handoff_capture(monkeypatch):
    from daecore.relay_support import environment

    monkeypatch.setattr(environment, '_CAPTURED_HANDOFFS', None)
    if (seed := sys.modules.get('_daecore_entry')) is not None:
        monkeypatch.setattr(seed, '_CAPTURED_HANDOFFS', None)


@pytest.fixture(autouse=True)
def _isolated_rolling_windows(monkeypatch):
    """No test inherits process-wide calls or faults recorded by another."""
    from daecore.observability import rolling

    for name in ('MCP_CALLS', 'RECALLS', 'RERANK_ATTEMPTS'):
        monkeypatch.setattr(rolling, name, rolling.RollingWindow())
    monkeypatch.setattr(rolling, 'FAULTS', rolling.FaultWindow())
    monkeypatch.setattr(rolling, 'SEARCH_TIMEOUTS', rolling.TimeoutStreak())


@pytest.fixture(autouse=True)
def _pinned_calendar(monkeypatch):
    """Agent replies show times and select dates in UTC, whatever this machine's zone.

    The provider otherwise reads the machine's zone, so replies would differ
    between hosts. The pin is a local calendar over UTC, the path production
    takes; a test of another zone pins its own through the same provider.
    """
    from datetime import UTC

    from daecore import local_zone, time_utils

    pinned = time_utils.LocalCalendar(local_zone.tzinfo_zone(UTC, 'UTC'))
    monkeypatch.setattr(time_utils, 'calendar', lambda: pinned)


@pytest.fixture
def set_clock():
    """Set the date and time Daecore reads until the test ends: ``set_clock(at)``."""
    from contextlib import ExitStack

    from tests._helpers.clock import fixed_clock

    with ExitStack() as clocks:
        yield lambda at: clocks.enter_context(fixed_clock(at))


@pytest.fixture(autouse=True)
def _immediate_loader(monkeypatch):
    """Live rows and bars draw at once, so a test reads them without waiting.

    Production holds the loader back for a wait's first second, so quick work
    shows only its result; the tests of that hold set their own delay.
    """
    from daecore.term import loader

    monkeypatch.setattr(loader, 'DELAY', 0.0)


@pytest.fixture(autouse=True)
def _allow_deterministic_test_key(_daecore_env_isolation, monkeypatch):
    """Keep encrypted-storage tests independent of the host's key providers.

    Encryption remains mandatory. The suite opts into the documented
    machine-derived development key so an isolated temporary database does not
    depend on the OS credential store, sealed-file state, or a developer's
    shell environment. Emptying the provisioning order is what makes that
    reachable: with no supported provider offered, provisioning lands on the
    override instead of writing real sealed files or credential entries for
    every temporary home. Children cannot inherit that Python patch, so their
    keyring database is disabled through its process environment as well.

    Tests that exercise provider selection itself re-patch the order, and
    security-posture tests clear the variable to exercise the production
    refusal.
    """
    from daecore.security.key_material import _bootstrap

    monkeypatch.setenv("DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK", "1")
    monkeypatch.setenv('PYTHON_KEYRING_BACKEND', 'keyring.backends.null.Keyring')
    monkeypatch.setattr(_bootstrap, "provisioning_order", tuple)


@pytest.fixture(autouse=True)
def _no_saved_home_override(monkeypatch):
    """Status and Doctor compare the home with the account's saved ``DAECORE_HOME``.

    No test reads the developer's own registry: one that needs a saved value patches it.
    """
    from daecore import home_pointer

    monkeypatch.setattr(home_pointer, 'saved_variable', lambda _name: None)


@pytest.fixture(autouse=True)
def _pin_roomy_residency_probe(monkeypatch):
    """Pin build planning only; native capacity tests exercise the real owner."""
    from daecore.retrieval.build import residency as build_residency
    from tests._helpers.memory_capacity import roomy_build_memory

    monkeypatch.delenv('DAECORE_RESIDENCY', raising=False)
    monkeypatch.setattr(build_residency, 'capture_build_memory', roomy_build_memory)
    yield


@pytest.fixture
def moves_copy(monkeypatch):
    """Make a home move copy even on one drive, for tests about the copy and the old folder it leaves.

    Every test folder sits on one drive, where a move renames the folder unless told otherwise.
    """
    from daecore.daemon.relocation import planning

    monkeypatch.setattr(planning, 'rename_route', lambda *_args: None)


@pytest.fixture
def scanner(monkeypatch):
    """Another program that opens files, and lets go of them once Daecore waits."""
    from daecore import lock_wait
    from tests._helpers.scanner import Scanner

    scanner = Scanner()
    monkeypatch.setattr(lock_wait, 'time', scanner)
    yield scanner
    scanner.close()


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
def offline_restore_transport(monkeypatch):
    """Restore exercises the offline fence without contacting a service on the host."""
    from daecore.relay_support import identity

    monkeypatch.setattr(identity, 'tcp_alive', lambda *_args, **_kwargs: False)


@pytest.fixture
def isolated_daecore_home(tmp_path, monkeypatch):
    """A fresh DAECORE_HOME under the test's own temporary directory."""
    home = tmp_path / 'home'
    monkeypatch.setenv('DAECORE_HOME', str(home))
    return home


@pytest.fixture
def isolated_control(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An installation home and platform state directory of the test's own, for code that
    takes the control-plane locks and records. Returns the control-plane directory they live in."""
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "system-home"))
    if os.name == "nt":
        base = tmp_path / "local-app-data"
        monkeypatch.setenv("LOCALAPPDATA", str(base))
        return base / "DaecoreControl" / "control"
    base = tmp_path / "xdg-state"
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    monkeypatch.setenv("XDG_STATE_HOME", str(base))
    return base / "daecore-control" / "control"


@pytest.fixture
def model_free_release(monkeypatch):
    """Release identities with model I/O and inference replaced (see tests/_helpers/model_stubs)."""
    from tests._helpers.model_stubs import model_free_release_stack

    with model_free_release_stack(monkeypatch=monkeypatch):
        yield


@pytest.fixture
def offline_passage_geometry(monkeypatch):
    """Offline subword-scale passage geometry for import tests that do not stage model files."""
    from daecore.inference import passage_geometry
    from tests._helpers.chunk_geometry import subword_geometry

    monkeypatch.setattr(
        passage_geometry,
        'passage_geometry_for_config',
        lambda *_args, **_kwargs: subword_geometry(),
    )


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
    _daecore_env_isolation,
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
        # Where the private Python and stable agent command live.
        monkeypatch.setenv('XDG_DATA_HOME', str(external / 'xdg-data'))


@pytest.fixture(autouse=True)
def _offline_memory_text_window(request, monkeypatch):
    """Test homes prepare no models, so in-process tests measure new memory text with the offline subword
    counter at the release passage window. A test marked `real_memory_text_window` uses the prepared tokenizers."""
    if request.node.get_closest_marker('real_memory_text_window'):
        return
    from daecore.memory.records import schema
    from tests._helpers.memory_text import offline_memory_text_window

    monkeypatch.setattr(schema, 'memory_text_window', offline_memory_text_window)


@pytest.fixture(autouse=True)
def _no_real_reranker_download(monkeypatch):
    """Every profile serves a reranker, the CPU floor that tests select by
    default included, so a real searcher would otherwise download the release
    reranker into each test home. A test that needs ranking supplies its own
    session; staging tests replace the download with their own fixture bytes."""
    import huggingface_hub

    from daecore.inference.roles.reranker_bundle import RERANK_BUNDLE_SPECS

    repositories = {spec.hf_repo for spec in RERANK_BUNDLE_SPECS.values()}
    download = huggingface_hub.hf_hub_download

    def refuse_reranker(*args, **kwargs):
        repository = kwargs.get('repo_id', args[0] if args else None)
        if repository in repositories:
            raise RuntimeError(f'tests never download the release reranker {repository}; supply a session')
        return download(*args, **kwargs)

    monkeypatch.setattr(huggingface_hub, 'hf_hub_download', refuse_reranker)


@pytest.fixture(autouse=True)
def _reset_execution_profile_process_state():
    """Clear execution-profile process globals around every test.

    The circuit breaker, live role evidence and the profile-state stat memo
    are process-wide by design — a serving daemon wants exactly that — but a
    test that latches a role (five reranker failures) or seeds a temp-home
    record would otherwise leak into every later test in the process: an
    order-dependent failure no per-test home isolation can prevent. All three
    resets are dictionary clears, so the whole-suite cost is negligible."""
    from daecore.inference.profile import invalidate_cache, reset_breakers_for_tests
    from daecore.inference.role_health import ROLE_HEALTH

    reset_breakers_for_tests()
    ROLE_HEALTH.reset_for_tests()
    invalidate_cache()
    yield
    reset_breakers_for_tests()
    ROLE_HEALTH.reset_for_tests()
    invalidate_cache()


@pytest.fixture(autouse=True)
def _reset_loaded_daemon_process_state():
    """Keep daemon boot singletons from leaking between pytest examples.

    The reset is deliberately lazy: importing these modules from the root
    conftest would defeat parser and packaging tests that prove heavy daemon
    owners remain unloaded.  Once a test imports and arms one, both sides of
    the test boundary use its documented reset seam. A model worker keeps the
    environment it was started with, including the per-test control directory
    that holds the model queue, so each test stops the workers it started.
    """

    def _reset() -> None:
        for module_name, reset_name in (
            ('daecore.inference.sessions.model_worker', 'restart_model_workers'),
            ('daecore.inference.model.assets', 'reset_read_only_model_opens_for_tests'),
            ('daecore.daemon.attachments', 'reset_registry_for_tests'),
            ('daecore.daemon.drain', 'reset_controller_for_tests'),
            (
                'daecore.daemon.quiescence',
                'reset_quiescence_controller_for_tests',
            ),
        ):
            module = sys.modules.get(module_name)
            reset = None if module is None else getattr(module, reset_name, None)
            if reset is not None:
                reset()
        maintenance = sys.modules.get('daecore.server.maintenance')
        if maintenance is not None:
            maintenance.set_pidfile_path(None)
        config = sys.modules.get('daecore.config')
        if config is not None:
            config.pin_daemon_config(None)
        memory_budget = sys.modules.get('daecore.inference.memory_budget')
        if memory_budget is not None:
            memory_budget.pin_gpu_reserve_mb(None)

    _reset()
    yield
    _reset()


_ROOT = Path(__file__).resolve().parents[1]
_SRC = str(_ROOT / 'src')
if _SRC in sys.path:
    sys.path.remove(_SRC)
sys.path.insert(0, _SRC)

import atexit as _atexit  # noqa: E402
import shutil as _shutil  # noqa: E402
import tempfile as _tempfile  # noqa: E402


def _sandbox_user_dirs(home: Path, control: Path) -> None:
    """Point every user-scoped directory at a sandbox instead of the operator's."""
    os.environ.update({
        'HOME': str(home),
        'USERPROFILE': str(home),
        # Devin's user configuration lives here on Windows, outside the home.
        'APPDATA': str(home / 'AppData' / 'Roaming'),
        # The uninstall/startup control plane is intentionally independent of
        # DAECORE_HOME. Tests must isolate the platform base explicitly so a
        # real user-wide lifecycle or transaction record is never observed.
        'LOCALAPPDATA': str(control / 'local-app-data'),
        'XDG_STATE_HOME': str(control / 'xdg-state'),
        'XDG_DATA_HOME': str(control / 'xdg-data'),
    })
    for key in ('CODEX_HOME', 'COPILOT_HOME', 'CLAUDE_CONFIG_DIR', 'HERMES_HOME', 'XDG_RUNTIME_DIR'):
        os.environ.pop(key, None)
    # Discovery reads git's global config and excludes file under the home.
    os.environ.pop('XDG_CONFIG_HOME', None)
    # Windows Terminal, where a developer may run these tests, gets a code of its own beside every running row.
    os.environ.pop('WT_SESSION', None)


# Collection, class and module setup, and session fixtures run outside every
# test body, where the per-test isolation below does not reach. One session
# sandbox covers them before anything imports Daecore: test modules that import
# ``daecore.server`` resolve configuration during collection, and the
# configuration authority fails closed on an established installation whose
# ``daecore.toml`` is missing or invalid. The per-test fixture restores these
# values after every test, so the operator's real home, profile and control
# directory stay out of reach at every scope.
_session = Path(_tempfile.mkdtemp(prefix='daecore-test-session-'))
_atexit.register(_shutil.rmtree, _session, True)
_sandbox_user_dirs(_session / 'user-home', _session / 'control')

# Registered operator settings must not affect collection or test defaults.
# Tests of environment precedence install their own values after isolation.
from daecore.envconf import REGISTRY as _DAECORE_ENV_REGISTRY  # noqa: E402

for _ambient in _DAECORE_ENV_REGISTRY:
    os.environ.pop(_ambient, None)

_collect_home = _session / 'daecore-home'
_collect_home.mkdir()
os.environ['DAECORE_HOME'] = str(_collect_home)

from daecore.testing.launch import activate as _activate_test_launch  # noqa: E402

_test_launch = _activate_test_launch(_session)
_test_admission = _test_launch.__enter__()
os.environ.update(_test_admission)
_atexit.register(_test_launch.__exit__, None, None, None)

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


@pytest.fixture(autouse=True)
def _daecore_env_isolation(tmp_path):
    """Isolate registered settings and user-home paths; restore on teardown.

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
        'HERMES_HOME',
        'APPDATA',
        'LOCALAPPDATA',
        'XDG_CONFIG_HOME',
        'XDG_RUNTIME_DIR',
        'XDG_STATE_HOME',
        'XDG_DATA_HOME',
        'TEMP',
        'TMP',
        'TMPDIR',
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
    isolated_temp = isolated / 'temp'
    isolated_temp.mkdir(parents=True, exist_ok=True)
    previous_tempdir = _tempfile.tempdir
    _tempfile.tempdir = str(isolated_temp)
    # The production control plane must remain outside every removable home.
    # Some tests deliberately model the whole ``tmp_path`` as DAECORE_HOME, so
    # place the per-test platform control base in a sibling, not beneath it.
    isolated_control = tmp_path.parent / 'daecore-control' / tmp_path.name
    for key in (*_DAECORE_ENV_REGISTRY, 'DAECORE_CONFIG', 'DAECORE_INDEX'):
        os.environ.pop(key, None)
    _sandbox_user_dirs(isolated_home, isolated_control)
    os.environ.update({
        **_test_admission,
        'TEMP': str(isolated_temp),
        'TMP': str(isolated_temp),
        'TMPDIR': str(isolated_temp),
        'DAECORE_QUERY_LOG_PATH': str(isolated / 'queries.jsonl'),
        'DAECORE_REINDEX_LOG_PATH': str(isolated / 'reindex_events.jsonl'),
    })
    from daecore.filesystem_walk import resolved_logical_path
    from daecore.relay_support import home_location

    resolve_home = home_location.daecore_home
    sandbox = resolved_logical_path(tmp_path.parent)
    escaped_homes = set()

    def checked_home():
        selected = resolve_home()
        resolved = resolved_logical_path(selected)
        if not resolved.is_relative_to(sandbox):
            detail = f'{selected} resolves to {resolved}, outside {sandbox}'
            escaped_homes.add(detail)
            raise AssertionError(f'Daecore home escaped the test sandbox: {detail}')
        return selected

    def refuse_account_lookup(folder_id):
        # The sandbox selects the control directory and the profile through the environment. A test
        # that clears those would otherwise read the operator's real home pointer.
        raise AssertionError(f'a test asked Windows for the real account folder {folder_id}; '
                             'patch home_location.windows_known_folder in the test that needs it')

    home_guard = pytest.MonkeyPatch()
    home_guard.setattr(home_location, 'daecore_home', checked_home)
    home_guard.setattr(home_location, 'windows_known_folder', refuse_account_lookup)
    try:
        yield
    finally:
        # Server singleton workers resolve DAECORE_HOME when each operation is
        # recorded, not only when the thread starts. A drainer left alive by
        # one test can therefore write into the next test's sandbox while that
        # sandbox is being removed. Stop and drop the paired store singleton
        # before restoring the environment so every test owns all of its
        # background writes.
        lifecycle = sys.modules.get('daecore.server.lifecycle')
        if lifecycle is not None:
            lifecycle.close_serving()
        # Telemetry sealing caches its key per process; a test that pinned an
        # explicit key (or explicit unavailability) must not leak that state
        # into the next test's lazy resolution.
        seal = sys.modules.get('daecore.observability.telemetry_seal')
        if seal is not None:
            seal.reset_telemetry_key()
        home_guard.undo()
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
        _tempfile.tempdir = previous_tempdir
        # Telemetry is best-effort in production and may catch the immediate
        # refusal. Such a catch must never make an unsafe test appear to pass.
        assert not escaped_homes, f'Daecore home escaped the test sandbox: {sorted(escaped_homes)}'


@pytest.fixture(autouse=True)
def _disarm_mcp_tool_watchdog(_daecore_env_isolation, monkeypatch):
    """Give in-process tool calls an hour, so no test reaches the watchdog.

    The guard runs every tool body on a timed worker, and only an expired
    deadline arms the ``daecore-timeout-hard-exit-*`` watchdog, whose
    ``os._exit(124)`` would end the whole pytest session with no report.
    Timeout-behavior tests set their own deadline via monkeypatch, which
    applies after this fixture and wins.
    """
    from daecore.relay_support import protocol

    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 3600.0)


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
def native_text_searcher(tmp_path, request):
    from daecore.retrieval.searcher import SemanticSearcher
    from daecore.storage.index import chunk_projection, connections

    path = tmp_path / 'index.db'
    # Construct the real owner before installing the synthetic vector index,
    # three dimensions wide unless a test asks for another width. No model is
    # loaded, and this fixture deliberately has no production embedding
    # geometry to validate.
    instance = SemanticSearcher(path)
    conn = connections.open_db(path)
    chunk_projection.init_schema(conn, embed_dim=getattr(request, 'param', 3))
    instance.conn = conn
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
    from daecore.retrieval import embedders
    from tests._helpers.embedders import FakeEmbedder

    embedder = FakeEmbedder(dim=768)
    monkeypatch.setattr(embedders, 'make_embedder', lambda *_args, **_kwargs: embedder)
    return embedder


@pytest.fixture
def index(tmp_path):
    """An open connection to a serving index created under ``tmp_path``."""
    from contextlib import closing

    from daecore.storage.index import connections
    from tests._helpers.serving_index import create_index

    path = tmp_path / 'index.db'
    create_index(path)
    with closing(connections.open_db(path)) as conn:
        yield conn


@pytest.fixture
def instance_index_path(request, tmp_path):
    """Give a class-based test ``self.db_path``, an index path under its ``tmp_path``."""
    if request.instance is not None:
        request.instance.db_path = tmp_path / 'index.db'


@pytest.fixture
def isolated_daemon_endpoint(monkeypatch):
    """Report the daemon endpoint as down, so a test never reaches the operator's daemon."""
    from daecore.relay_support import identity

    monkeypatch.setattr(identity, 'tcp_alive', lambda *_args, **_kwargs: False)


@pytest.fixture
def checked_daecore_home(monkeypatch, tmp_path):
    """Redirect DAECORE_HOME to a per-test directory and prove the redirect held.

    The assertion is the load-bearing part: if ``paths.home()`` ever cached its
    result at import time, defeating the redirect, this fails loud instead of
    writing to the operator's live install.
    """
    from daecore import paths

    home = tmp_path / 'daecore_home'
    home.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(home))
    resolved = paths.home()
    assert paths.paths_equal(resolved, home), (
        f'DAECORE_HOME isolation failed: paths.home() resolved to {resolved!r}, '
        f'expected {home!r}. A test would have touched the live install.'
    )
    yield home


@pytest.fixture
def held_decoder(tmp_path):
    from tests._helpers.decoder_program import held_program

    with held_program(tmp_path) as program:
        yield program
