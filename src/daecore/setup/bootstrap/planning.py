"""One setup's plan: what is on this device, what a person chose, and the order of the work."""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import daecore.setup.bootstrap._device_plan as device_plan
import daecore.setup.bootstrap._index_plan as index_plan
import daecore.setup.bootstrap._settings_plan as settings_plan
import daecore.setup.bootstrap.fs_safety as fs_safety
import daecore.setup.bootstrap.native_memory as native_memory
from daecore import file_probe, term
from daecore.setup import STEP_NAMES
from daecore.setup.bootstrap.types import (
    InstallBack,
    InstallOptions,
    InstallPlan,
    InstallPreparationError,
    RuntimeConfigPlan,
    SetupRefused,
    StepResult,
)
from daecore.setup.bootstrap.words import planned_downloads

# The models are part of Daecore: no agent is connected and no agent memory
# is synced until they pass their check, so an agent never reaches a Daecore
# that cannot search. An installation with an execution-profile record has
# passed that check before, so there a later setup keeps working on the
# agents' files whatever this run's check finds.
_FIRST_MODELS_GATE = ('setup', 'native-memory')
_INSTALL_NODE_DEPENDENCIES: dict[str, tuple[str, ...]] = {
    'filesystem': (),
    'native-memory': ('filesystem', 'models'),
    'models': ('filesystem',),
    'setup': ('filesystem', 'models'),
    'refresh': ('models',),
    'daemon+mcp': ('models', 'setup', 'refresh', 'native-memory'),
    'doctor': ('daemon+mcp',),
}


def _freeze_dependencies(nodes: tuple[str, ...], *, models_proven: bool) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Freeze only edges whose endpoints exist in this selected plan."""
    def needed(node: str, earlier: str) -> bool:
        return earlier in nodes and not (models_proven and (earlier, node) in waived)

    waived = {('models', node) for node in _FIRST_MODELS_GATE}
    return tuple((node, tuple(earlier for earlier in _INSTALL_NODE_DEPENDENCIES.get(node, ()) if needed(node, earlier)))
                 for node in nodes)


def blocked_dependencies(plan: InstallPlan, node: str, results: list[StepResult]) -> tuple[str, ...]:
    """Return selected prerequisites that did not complete successfully."""
    observed = {result.name: result.status for result in results}
    return tuple(earlier for earlier in plan.dependency_map.get(node, ())
                 if observed.get(earlier) not in {'ok', 'advisory', 'unfinished'})


def refuse_user_site_install() -> bool:
    """Refuse, before any change, a package from pip's per-user folder with no managed runtime.

    pip falls back there when the interpreter's own folder is not writable.
    Setup builds the managed runtime from an interpreter's own installation,
    so it cannot start from that copy. Returns whether setup must stop.
    """
    import site

    import daecore
    from daecore.daemon import runtime

    if not site.ENABLE_USER_SITE or runtime.current_target() is not None:
        return False
    if not Path(daecore.__file__).resolve().is_relative_to(Path(site.getusersitepackages()).resolve()):
        return False
    term.step(
        'fail',
        "Daecore was installed into Python's per-user folder",
        detail='setup cannot build its managed runtime from there',
        fix=('run `pip uninstall daecore daecore-core`, then reinstall with `pipx install daecore` '
             'or `uv tool install daecore`'),
        stream=sys.stderr,
    )
    return True


def prepare_install(opts: InstallOptions, *, flow, wizard=None) -> InstallPlan:
    """Inspect and freeze one complete plan before any new approved mutation.

    Prior uninstall recovery belongs to the command before this interface.
    The returned source copies remain leased until application or plan.close().
    """
    if refuse_user_site_install():
        raise InstallPreparationError(1)
    try:
        return _Preparation(opts, flow, wizard).plan()
    except SetupRefused as refused:
        term.step('fail', refused.problem, detail=refused.cause, fix=refused.fix, stream=sys.stderr)
        raise InstallPreparationError(refused.exit_code) from refused


class _Preparation:
    """What setup reads and asks before it plans anything, in that order. A refusal leaves everything as it was."""

    def __init__(self, opts: InstallOptions, flow, wizard) -> None:
        self.opts, self.flow, self.wizard = opts, flow, wizard

    def _checking(self, label: str) -> None:
        self.flow.stage('preflight', label)

    def plan(self) -> InstallPlan:
        from daecore.inference.profile import active_profile
        from daecore.setup.record import record_path

        self._refuse_retained_elsewhere()
        storage = self._storage()
        retained, notice = self._saved_memories()
        settings = self._settings()
        device, memory, downloads = self._device(settings.config, notice)
        agents = self._agents()
        hosts = agents.selected_hosts if agents is not None else ()
        registry = index_plan.registered()
        sources = native_memory._resolve_native_memory_plan(
            self.opts, registry=registry, **({'select_sources': self.wizard.memory} if self.wizard is not None else {}))
        self._checking('Checking your workspaces')
        indexes = None if 'refresh' in self.opts.skip else index_plan.resolve_indexes(settings, registry)
        chosen = tuple(name for name in STEP_NAMES if name not in self.opts.skip)
        nodes = ('filesystem', 'native-memory', *(name for name in chosen if name != 'doctor'), 'daemon+mcp',
                 *(name for name in chosen if name == 'doctor'))
        # The record is written only once the models pass their check.
        models_proven = active_profile().provenance == 'record'
        return InstallPlan(
            options=replace(self.opts, host=hosts), fs=storage, runtime_config=settings, accelerator=device,
            native_memory=sources, orphan_manifest=retained, setup=agents, setup_hosts=hosts, refresh=indexes, nodes=nodes,
            dependencies=_freeze_dependencies(nodes, models_proven=models_proven),
            existing_setup=file_probe.path_is_file(record_path()) and retained is None,
            models_proven=models_proven, model_memory=memory, downloads=downloads,
        )

    def _refuse_retained_elsewhere(self) -> None:
        from daecore.daemon.uninstall_barrier import retained_home_conflict
        from daecore.daemon.uninstall_transaction import (
            TransactionIntegrityError,
            read_uninstall_transaction,
        )
        from daecore.paths import home

        self._checking('Checking for saved memories')
        try:
            previous = read_uninstall_transaction()
            elsewhere = retained_home_conflict(previous, home())
        except (OSError, TransactionIntegrityError) as exc:
            raise SetupRefused('Setup could not verify the earlier uninstall', term.reason(exc)) from exc
        if elsewhere:
            raise SetupRefused('A previous uninstall kept memory in another folder',
                               fix=f"Run daecore setup with DAECORE_HOME set to {previous.intent['system_home']}")

    def _storage(self):
        self._checking('Checking local storage')
        storage = fs_safety._resolve_fs_install_plan(self.opts)
        if refusal := storage.refusal:
            raise SetupRefused(refusal.problem, refusal.reason, fix=refusal.fix)
        return storage

    def _saved_memories(self):
        """The memories an uninstall left here, adopted BEFORE provisioning, and what the first page says of any others.
        Discovery is not proof of completed recovery."""
        self._checking('Checking for saved memories')
        try:
            retained = native_memory._adopt_orphaned_bundle()
        except (OSError, ValueError, RecursionError) as exc:
            raise SetupRefused('Setup could not verify orphaned.json', term.reason(exc),
                               fix='Restore access to the original orphaned.json and run daecore setup again') from exc
        try:
            return retained, native_memory._detect_and_report_memory_store(quiet=retained is not None)
        except Exception as exc:  # noqa: BLE001 - safety preflight fails closed
            raise SetupRefused('Daecore could not check for an existing memory store', term.reason(exc)) from exc

    def _settings(self) -> RuntimeConfigPlan:
        from daecore.inference.memory_budget import pin_gpu_reserve_mb

        self._checking('Checking the settings')
        settings = settings_plan.resolve_settings()
        if settings.refusal:
            raise SetupRefused("Daecore's settings could not be used", settings.refusal)
        pin_gpu_reserve_mb(settings.config.resources.gpu_reserve_mb)
        return settings

    def _device(self, config, notice: str):
        """The device for searches, what its models need in memory and what is still to download, on the first page."""
        from daecore.inference.profile import PROFILE_STATE_REPAIR

        self._checking('Choosing how models run')
        device = device_plan.resolve_device()
        if device.action == 'refused':
            raise SetupRefused('Requested accelerator is not supported on this device', device.notice or None,
                               fix=PROFILE_STATE_REPAIR, exit_code=2)
        self._checking('Checking memory for the models')
        memory = device_plan.measure_memory(config, device)
        device_plan.check_memory(memory)
        downloads = planned_downloads(config, device)

        def measure_again():
            # The page's own key: read the device again, keeping the newest reading for the plan.
            nonlocal memory
            memory = device_plan.measure_memory(config, device)
            return memory

        if self.wizard is not None:
            self.wizard.system(device, notice, memory, remeasure=measure_again, downloads=downloads)
        return device, memory, downloads

    def _agents(self):
        """Freeze install-time setup targets, payloads, and relay actions."""
        if 'setup' in self.opts.skip:
            return None
        self._checking('Preparing agent connections')
        try:
            from daecore.config import build_setup_config, load_authority
            from daecore.setup.cli import CliOptions, resolve_setup_plan

            resolved = resolve_setup_plan(
                CliOptions(
                    hosts=self.opts.host,
                    plan_file=self.opts.plan_file,
                    yes=True,
                    refresh_templates=self.opts.refresh_templates,
                    check=False,
                    interactive=self.opts.interactive_host_selection,
                    prompt_on_tty=False,
                ),
                connected=True,
                setup_config=build_setup_config(load_authority('install').raw.get('setup') or {}),
                select_hosts=self.wizard.hosts if self.wizard is not None else None,
            )
        except InstallBack:
            raise
        except Exception as exc:  # noqa: BLE001 - preflight becomes a refusal
            raise SetupRefused('Agent connections could not be planned', term.reason(exc)) from exc
        if isinstance(resolved, int):
            # Planning has already said why it stopped.
            raise InstallPreparationError(130 if resolved == 130 else 1)
        return resolved


__all__ = ['blocked_dependencies', 'prepare_install', 'refuse_user_site_install']
