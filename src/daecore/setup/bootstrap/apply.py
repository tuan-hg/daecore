"""Install plan application: step runners and per-step apply functions."""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field, replace

import daecore.setup.bootstrap.fs_safety as fs_safety
import daecore.setup.bootstrap.native_memory as native_memory
import daecore.setup.bootstrap.readiness as readiness_steps
from daecore import exit_codes, term
from daecore.setup import STEP_NAMES
from daecore.setup.bootstrap._index_plan import workspaces_changed
from daecore.setup.bootstrap._settings_plan import settings_changed
from daecore.setup.bootstrap.planning import blocked_dependencies
from daecore.setup.bootstrap.types import (
    BLOCKED_BY_PREREQUISITE,
    BLOCKED_BY_READINESS,
    InstallPlan,
    InstallReadiness,
    InstallResult,
    StepResult,
)
from daecore.setup.bootstrap.words import STEPS, step_name
from daecore.setup.review import joined
from daecore.time_utils import utc_now

from . import _acceleration as acceleration
from . import _plan_actions as plan_actions
from ._activation_receipts import build_receipts
from .receipt import UNFINISHED, close_unchanged


def apply_install(plan: InstallPlan, *, flow, on_step=None) -> InstallResult:
    """Apply this exact approved plan, verify it, and release its input copies."""
    try:
        return _InstallApplication(plan, flow, on_step).run()
    finally:
        plan.close()


@dataclass
class _StepOutcome:
    rc: int = 1
    # Each failed model's outcome, with its cause and the change that clears it.
    failures: list = field(default_factory=list)


class _InstallApplication:
    """One approved install's ordered effects and accumulated readiness facts."""

    def __init__(self, plan: InstallPlan, flow, on_step):
        self.plan, self.opts, self.flow = plan, plan.options, flow
        self.on_step = on_step
        self.results: list[StepResult] = []
        self._began: dict[str, float] = {}
        self.prepare_in_candidate = (
            plan.accelerator.action == 'activate'
            and not plan.native_memory.selected
            and (plan.refresh is None or plan.refresh.action == 'no-work')
        )
        self.activated_during_models = False
        self.runtime_changed = False
        # Why searches do not run on the planned device, once that is known.
        self.device_note: str | None = None
        # An activation that did not finish before the models, recorded once they pass.
        self.deferred_unfinished: list[str] = []
        # What clears a failed model check, when its cause names one.
        self.failure_remedy: str | None = None

    def run(self) -> InstallResult:
        # A profile record written before this time is an earlier setup's.
        self.started_at = utc_now()
        if self._changed_since_review():
            close_unchanged(self.flow)
            return InstallResult(1)
        problem = self._prepare()
        if problem is not None:
            self.flow.finish('failed', title=UNFINISHED, detail=problem)
            return InstallResult(1, steps=tuple(self.results))
        from daecore.decoder_activation import enroll_reader

        with enroll_reader():
            self._apply_steps()
            self._apply_native_memory()
        self._activate_after_preparation()
        transaction_id, tombstone_error = readiness_steps._install_tombstone_for_readiness()
        self._mark_readiness_prerequisites(tombstone_error)
        readiness = self._verify_service(transaction_id, tombstone_error)
        if 'doctor' not in self.opts.skip:
            readiness = self._verify_doctor(readiness)
        readiness = self._finalize(readiness, transaction_id)
        return self._finish(readiness)

    def _start(self, name: str) -> None:
        self._began[name] = time.monotonic()
        self.flow.stage('apply', STEPS[name].running)
        self._announce(name)

    def _announce(self, name: str, *result: StepResult) -> None:
        """Tell Setup's screen which step starts, or how it ended. A step with nothing to do is not shown."""
        if self.on_step is not None and name in self.plan.shown_steps:
            self.on_step(name, *result)

    def _record(self, step: StepResult, *, told: bool = False) -> None:
        """Keep one step's result with the time it took, and show it."""
        if step.name in self._began:
            step.seconds = time.monotonic() - self._began[step.name]
        self.results.append(step)
        if step.status not in {'skipped', 'blocked'}:
            self._announce(step.name, step)
        self._settle(step, told=told)

    def _blockers(self, name: str) -> str | None:
        """The earlier steps ``name`` needs that did not finish, as its note says them."""
        blockers = blocked_dependencies(self.plan, name, self.results)
        return f'{BLOCKED_BY_PREREQUISITE}: {", ".join(blockers)}' if blockers else None

    def _changed_since_review(self) -> bool:
        """Tell the first thing that is no longer as it was reviewed, if anything is."""
        config_stale = settings_changed(self.plan.runtime_config)
        if config_stale:
            term.step('fail', plan_actions.SETTINGS_CHANGED, detail=config_stale, stream=sys.stderr)
            return True
        filesystem_stale = fs_safety._validate_fs_install_plan(self.plan.fs, self.opts)
        if filesystem_stale:
            fs_safety.refuse(filesystem_stale)
            return True
        if workspaces_changed(self.plan.refresh):
            term.step('fail', plan_actions.WORKSPACES_CHANGED, stream=sys.stderr)
            return True
        setup_stale = self._stale_agent_files()
        if setup_stale:
            term.step('fail', 'Agent files changed after the review', detail=setup_stale, stream=sys.stderr)
        return bool(setup_stale)

    def _stale_agent_files(self) -> str | None:
        if self.plan.setup is None:
            return None
        from daecore.setup.cli import validate_setup_plan

        return validate_setup_plan(self.plan.setup)

    def _prepare(self) -> str | None:
        """Save where Daecore lives, its settings and the storage choice. Returns what stopped it."""
        self._start('filesystem')
        if plan_actions.record_location() != 0:
            return "Daecore's location was not recorded; nothing else changed"
        if plan_actions.apply_authority(self.plan.runtime_config) != 0:
            return "Daecore's settings were not saved"
        # The notice is already on the preflight stage and in the printed plan;
        # install applies nothing here, so a third rendering says nothing new.
        fs_rc = fs_safety._apply_fs_install_plan(self.plan.fs)
        # A failure here ends setup with a verdict that names it.
        self._record(StepResult('filesystem', 'ok' if fs_rc is None else 'failed', fs_rc or 0), told=True)
        return None if fs_rc is None else 'the storage acknowledgement was not saved'

    def _execute_step(self, name: str) -> tuple[StepResult, bool]:
        """Run one step: its result, and whether the step's own rows already told its problem."""
        self._start(name)
        outcome = _StepOutcome()
        try:
            if name == 'doctor':
                from daecore.setup.bootstrap.doctor import verify
                # Doctor's rows, or the final check's own refusal row, tell its problems.
                with readiness_steps.keep_daemon_running():
                    return verify(self.plan.runtime_config), True
            self._run_step(name, outcome)
        except SystemExit as exc:
            outcome.rc = int(exc.code) if isinstance(exc.code, int) else 1
        except Exception as exc:  # noqa: BLE001 — surface anything as a step failure
            return StepResult(name=name, status='failed', rc=1, note=str(exc)), False
        result = self._step_result(name, outcome)
        # A command that exits non-zero has shown why; the model step also shows a degraded model.
        return result, outcome.rc != 0 or result.status == 'advisory'

    def _run_step(self, name: str, outcome: _StepOutcome) -> None:
        if name == 'models':
            self._run_models(outcome)
        elif name == 'setup':
            outcome.rc = self._run_host_setup()
        elif name == 'refresh':
            outcome.rc = plan_actions.apply_refresh(self.plan.refresh, replace(self.opts, yes=True))
        else:
            raise ValueError(f'unknown install step {name!r}')

    def _settle(self, step: StepResult, *, told: bool = False) -> None:
        """Show a settled step in plain output as the receipt shows it: a quiet row when it passed, its problem
        when it did not. Steps blocked by an earlier one wait for the receipt's one row, the wizard shows its own
        rows, and ``told`` marks a problem already on the screen."""
        from daecore.setup.bootstrap.receipt import show_step

        repeated = told and step.status != 'ok'
        if self.on_step is None and not repeated:
            show_step(self.plan, step, stream=sys.stdout)

    def _step_result(self, name: str, outcome: _StepOutcome) -> StepResult:
        if outcome.rc == 0:
            return (_unmet_agent_files(self.plan.setup) if name == 'setup' else None) or StepResult(name, 'ok')
        if (name, outcome.rc) == ('models', exit_codes.PARTIAL):
            # PARTIAL (4) is the preparation command's documented supported degradation (no reranker accelerator):
            # search serves fusion order. The embedder, which later steps need, passed.
            return StepResult('models', 'advisory', note='degraded: a documented model fallback is in effect')
        if not outcome.failures:
            return StepResult(name, 'failed', outcome.rc)
        # The verdict gives the one fix for every failed model; their own rows carry none.
        remedies = dict.fromkeys(failure.remedy for failure in outcome.failures if failure.remedy)
        self.failure_remedy = '; '.join(remedies) or None
        return StepResult(name, 'failed', outcome.rc, outcome.failures[0].detail)

    def _run_models(self, outcome: _StepOutcome):
        # An empty first install needs no inference in this interpreter.
        # The transaction proves models in the runtime that will serve
        # agents. Source work and selected imports still need the seed's
        # models: activation cannot replace this running Python process.
        if self.prepare_in_candidate:
            self._activate_before_models()
        if self._proven_by_the_new_runtime():
            outcome.rc = 0
        else:
            # A failed activation retains the existing safe profile.
            # Its models must actually prepare before readiness proceeds.
            outcome.rc = plan_actions.apply_models(self.plan.runtime_config, self.opts.commands,
                                                   memory_wait=self._memory_wait(),
                                                   on_failure=outcome.failures.append)
        if outcome.rc not in _MODELS_USABLE:
            return
        if self.deferred_unfinished:
            # Only now may a record say the models passed on the safe profile.
            self.device_note = acceleration.record_unfinished(self.plan.accelerator, self.deferred_unfinished[-1])
        if self.plan.accelerator.action not in ('activate', 'unfinished'):
            self.device_note = acceleration.apply_plan(self.plan.accelerator)

    def _proven_by_the_new_runtime(self) -> bool:
        return self.prepare_in_candidate and self.runtime_changed and (
            self.device_note is None or acceleration.plan_settled(self.plan.accelerator))

    def _memory_wait(self):
        """How long a model check refused for memory may wait. On a first
        setup a person at the terminal sees the wait and can stop it, so it
        has no limit. An unattended run keeps the bounded default and ends by
        itself, and so does a setup of an installation whose models already
        passed: its running service can hold the memory the check needs, and
        that never frees by waiting."""
        from daecore.inference.model_preparation import MemoryWait

        attended_first_setup = not self.opts.yes and sys.stdin.isatty() and not self.plan.models_proven
        return MemoryWait(seconds=None) if attended_first_setup else MemoryWait()

    def _activate_before_models(self):
        stale = settings_changed(self.plan.runtime_config)
        if stale:
            raise ValueError(f'{plan_actions.SETTINGS_CHANGED}: {stale}')
        if workspaces_changed(self.plan.refresh):
            raise ValueError(plan_actions.WORKSPACES_CHANGED)
        stale = self._stale_agent_files()
        if stale:
            raise ValueError(f'Agent files changed after the review: {stale}')
        # The runtime transaction seals a recovery checkpoint before
        # the daemon starts. Establish durable key custody first;
        # later daemon bootstrap must resolve that same key.
        from daecore.security.key_material import bootstrap_master
        bootstrap_master(config=self.plan.runtime_config.config)
        self.activated_during_models = True
        # Only a runtime that changed in this run proved the models: a GPU timing can keep the runtime as it was.
        before = acceleration.current_runtime()
        self.device_note = acceleration.apply_plan(self.plan.accelerator, defer_unfinished=self.deferred_unfinished)
        self.runtime_changed = acceleration.current_runtime() != before

    def _run_host_setup(self):
        setup_plan = self.plan.setup
        if self.runtime_changed:
            setup_plan = acceleration.after_runtime_switch(setup_plan)
        return plan_actions.apply_hosts(setup_plan, allow_completed_uninstall=True)

    def _apply_steps(self):
        # Doctor is deliberately delayed until after the daemon + MCP proof so it
        # checks the final live topology rather than a pre-start intermediate state.
        for name in STEP_NAMES:
            if name != 'doctor':
                self._apply_step(name)

    def _apply_step(self, name: str) -> None:
        if name in self.opts.skip:
            self._record(StepResult(name, 'skipped', note='skipped'))
            return
        blockers = self._blockers(name)
        if blockers is not None:
            self.results.append(StepResult(name, 'blocked', 1, blockers))
            return
        result, told = self._execute_step(name)
        self._record(result, told=told)
        chose_the_device = name == 'models' and self._device_settled()
        if chose_the_device and result.status != 'failed':
            self._record_device()

    def _device_settled(self) -> bool:
        """Whether the model step also decided what searches run on. A change of device waits for work that needs the
        models of the runtime that Setup runs in."""
        return self.activated_during_models or self.plan.accelerator.action not in ('activate', 'unfinished')

    def _apply_native_memory(self):
        blockers = self._blockers('native-memory')
        if blockers is not None:
            self.results.append(StepResult('native-memory', 'blocked', 1, blockers))
            return
        self._start('native-memory')
        outcome = native_memory._apply_native_memory_plan(self.plan.native_memory, config=self.plan.runtime_config.config)
        self._record(StepResult('native-memory', 'ok' if outcome.ok else 'failed', int(not outcome.ok), outcome.detail))

    def _activate_after_preparation(self):
        if self._device_settled() or any(result.status in {'failed', 'blocked'} for result in self.results):
            return
        self._start('acceleration')
        self.device_note = acceleration.apply_plan(self.plan.accelerator)
        self._record_device()

    def _record_device(self) -> None:
        # The CPU floor serves when the planned device does not, so an unfinished one stops no later step. Setup then
        # ends in part, which automation can tell from a fully ready accelerated installation.
        self._record(StepResult('acceleration', 'ok') if self.device_note is None
                     else StepResult('acceleration', 'unfinished', note=self.device_note))

    def _mark_readiness_prerequisites(self, tombstone_error):
        doctor_skipped = 'doctor' in self.opts.skip
        skipped = [result.name for result in self.results if result.status == 'skipped']
        skipped += ['doctor'] if doctor_skipped else []
        reasons = [self._blockers('daemon+mcp')]
        if skipped:
            reasons.append('not started, because you skipped ' + joined(map(step_name, skipped)))
        if tombstone_error is not None:
            reasons.append('blocked by uninstall recovery')
        reasons = list(filter(None, reasons))
        if reasons:
            self._record(StepResult('daemon+mcp', 'blocked', 1, '; '.join(reasons)))
        if doctor_skipped:
            self._record(StepResult('doctor', 'skipped', note='skipped'))

    def _verify_service(self, install_transaction_id, tombstone_error) -> InstallReadiness:
        self._start('daemon+mcp')
        if tombstone_error is not None:
            readiness = self._not_ready(tombstone_error)
        else:
            readiness = readiness_steps._verify_install_readiness(
                self.opts,
                self.results,
                corpus_applicable=self.plan.refresh.corpus_applicable if self.plan.refresh is not None else None,
                runtime_config=self.plan.runtime_config,
                install_transaction_id=install_transaction_id,
                started_at=self.started_at,
            )
        held_back = next((result for result in self.results if result.name == 'daemon+mcp'), None)
        if held_back is None:
            service = _service_result(readiness)
            # A failed readiness check closed its own row with the cause.
            self._record(service, told=service.status == 'failed')
        else:
            self._announce('daemon+mcp', held_back)
        return self._with_remedy(readiness)

    def _with_remedy(self, readiness: InstallReadiness) -> InstallReadiness:
        """The fix addresses what failed a model before it names the command to run again."""
        again = readiness.retry_command if readiness.status == 'failed' else None
        if not (self.failure_remedy and again):
            return readiness
        return replace(readiness, retry_command=f'{self.failure_remedy}, then run {again}')

    def _not_ready(self, detail: str, *, verified: bool = False) -> InstallReadiness:
        return InstallReadiness('failed', verified, 1, detail, readiness_steps._install_retry_command(self.opts))

    def _verify_doctor(self, readiness: InstallReadiness) -> InstallReadiness:
        blocked = self._blockers('doctor') if readiness.verified else f'{BLOCKED_BY_READINESS}: {readiness.status}'
        result = self._execute_step('doctor')[0] if blocked is None else StepResult('doctor', 'blocked', 1, blocked)
        # Doctor's own rows tell its problems.
        self._record(result, told=True)
        if result.status != 'failed':
            return readiness
        return InstallReadiness('failed', False, 1, f'doctor exited {result.rc}; readiness not established', 'daecore doctor')

    def _finalize(self, readiness, install_transaction_id):
        finalization = native_memory._finalize_orphaned_bundle(self.plan.orphan_manifest, readiness)
        if finalization is not None and not finalization.ok:
            readiness = self._not_ready(f'live readiness verified, but {finalization.detail}', verified=readiness.verified)
        if install_transaction_id is None:
            return readiness
        # A verified installation that only optional acceleration kept from finishing
        # may start again; the block stays after any failed proof or skipped step.
        if readiness.core_proven:
            tombstone_error = readiness_steps._release_uninstall_tombstone_after_readiness(install_transaction_id)
            return (readiness if tombstone_error is None
                    else self._not_ready(tombstone_error, verified=readiness.verified))
        if readiness.status == 'partial':
            # Set up in part, the block stays: a restart would find Daecore off with nothing having said so.
            return replace(readiness, detail=f'{readiness.detail} The earlier uninstall keeps Daecore '
                                             'from starting after a restart until setup finishes.')
        return readiness

    def _finish(self, readiness):
        host_activations = build_receipts(self.plan.setup, self.results)
        result = InstallResult(
            1 if any(result.status == 'failed' for result in self.results) else readiness.exit_code,
            steps=tuple(self.results), readiness=readiness, host_activations=host_activations,
        )
        from daecore.setup.bootstrap.receipt import close_flow, show_not_started

        show_not_started(self.results, stream=sys.stdout)
        close_flow(result, self.flow, stream=sys.stdout)
        return result


# The model step's exits after which later steps can use the models.
_MODELS_USABLE = (0, exit_codes.PARTIAL)


def _unmet_agent_files(setup_plan) -> StepResult | None:
    """The agents' step when some of their files are not as the plan wants them."""
    from daecore.setup.merge.types import MergeAction

    if setup_plan is None:
        return None
    found: dict[MergeAction, list[str]] = {}
    for item in (item for host in setup_plan.host_plans if host.enabled for item in host.items):
        found.setdefault(item.merge_plan.action, []).append(str(item.target_path))
    if refused := found.get(MergeAction.ORPHAN_FILE_NO_MARKER):
        return StepResult('setup', 'failed', 1, f'Daecore cannot prove that it owns {", ".join(refused)}; move aside '
                                                'what you wrote there yourself, then run `daecore setup` again')
    unmet = []
    if (kept := found.get(MergeAction.CUSTOMIZED)) and not setup_plan.options.refresh_templates:
        unmet.append(f'your own edits stay in {", ".join(kept)}; `daecore setup --refresh-templates` replaces them')
    if awaited := found.get(MergeAction.AWAITS_HOST_FILE):
        unmet.append(f'the agent app has not created {", ".join(awaited)}; start the app once, then run `daecore setup` '
                     'again')
    return StepResult('setup', 'skipped', 4, '. '.join(unmet)) if unmet else None


def _service_result(readiness: InstallReadiness) -> StepResult:
    if readiness.verified and readiness.status != 'failed':
        # An unfinished-acceleration partial still carries a COMPLETE
        # daemon + MCP proof (readiness only downgrades the verdict), so
        # the node records the truth: the daemon verified.
        return StepResult('daemon+mcp', 'ok', note=readiness.detail)
    # Live readiness was withheld, not disproven (a requested skip),
    # so the node records the withheld state and the install exits
    # PARTIAL — a 'failed' record here would collapse the
    # automation-visible distinction between partial and a
    # required-stage failure.
    return StepResult('daemon+mcp', 'blocked' if readiness.status == 'partial' else 'failed', 1, readiness.detail)
