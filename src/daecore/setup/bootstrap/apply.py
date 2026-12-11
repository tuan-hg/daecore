"""Install plan application: step runners and per-step apply functions."""
from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass, field, replace

import daecore.setup.bootstrap.fs_safety as fs_safety
import daecore.setup.bootstrap.native_memory as native_memory
import daecore.setup.bootstrap.planning as planning
import daecore.setup.bootstrap.readiness as readiness_steps
from daecore import exit_codes, term
from daecore.setup import STEP_NAMES
from daecore.setup.bootstrap.types import (
    BLOCKED_BY_PREREQUISITE,
    BLOCKED_BY_READINESS,
    STEP_LABELS,
    InstallPlan,
    InstallReadiness,
    InstallResult,
    StepResult,
)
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
    # Keep an acceleration note even if a later command exits via SystemExit.
    rc: int = 1
    acceleration_note: str | None = None
    # Each failed model's outcome, with its cause and the change that clears it.
    failures: list = field(default_factory=list)


class _InstallApplication:
    """One approved install's ordered effects and accumulated readiness facts."""

    def __init__(self, plan: InstallPlan, flow, on_step):
        self.plan = plan
        self.flow = flow
        self.on_step = on_step

    def run(self) -> InstallResult:
        # A profile record written before this time is an earlier setup's.
        self.started_at = utc_now()
        refused = self._prepare()
        if refused is not None:
            return refused
        from daecore.decoder_activation import enroll_reader

        with enroll_reader():
            self._apply_steps()
            self._apply_native_memory()
        self._activate_after_preparation()
        transaction_id, tombstone_error = readiness_steps._install_tombstone_for_readiness()
        self._mark_readiness_prerequisites(tombstone_error)
        readiness = self._verify_service(transaction_id, tombstone_error)
        readiness = self._verify_doctor(readiness)
        readiness = self._finalize(readiness, transaction_id)
        return self._finish(readiness)

    def _validate_approval(self):
        self.opts = self.plan.options
        config_stale = planning._validate_runtime_config_plan(self.plan.runtime_config)
        if config_stale:
            term.step('fail', "Daecore's settings changed after the review", detail=config_stale, stream=sys.stderr)
            close_unchanged(self.flow)
            return InstallResult(1)
        filesystem_stale = fs_safety._validate_fs_install_plan(self.plan.fs, self.opts)
        if filesystem_stale:
            fs_safety.refuse(filesystem_stale)
            close_unchanged(self.flow)
            return InstallResult(1)
        if self.plan.refresh is not None:
            from daecore.workspace.registry import load_registry
            if load_registry() != self.plan.refresh.registry:
                term.step('fail', 'Registered workspaces changed after the review', stream=sys.stderr)
                close_unchanged(self.flow)
                return InstallResult(1)
        if self.plan.setup is not None:
            from daecore.setup.cli import validate_setup_plan

            setup_stale = validate_setup_plan(self.plan.setup)
            if setup_stale:
                term.step('fail', 'Agent files changed after the review', detail=setup_stale, stream=sys.stderr)
                close_unchanged(self.flow)
                return InstallResult(1)
    def _prepare(self):
        refused = self._validate_approval()
        if refused is not None:
            return refused
        self.flow.stage('apply', 'Applying approved plan', detail='reviewed choices')
        if plan_actions.record_location() != 0:
            self.flow.finish('failed', title=UNFINISHED,
                             detail="Daecore's location was not recorded; nothing else changed")
            return InstallResult(1)
        authority_rc = plan_actions.apply_authority(self.plan.runtime_config)
        if authority_rc != 0:
            self.flow.finish('failed', title=UNFINISHED, detail="Daecore's settings were not saved")
            return InstallResult(1)
        # The notice is already on the preflight stage and in the printed plan;
        # install applies nothing here, so a third rendering says nothing new.
        self.results: list[StepResult] = []
        fs_rc = fs_safety._apply_fs_install_plan(self.plan.fs)
        self.results.append(StepResult(
            name='filesystem',
            status='ok' if fs_rc is None else 'failed',
            rc=0 if fs_rc is None else fs_rc,
        ))
        if self.on_step is not None:
            self.on_step('Local storage', self.results[-1])
        # A failure here ends setup with a verdict that names it.
        self._settle(self.results[-1], told=True)
        if fs_rc is not None:
            self.flow.finish('failed', title=UNFINISHED, detail='the storage acknowledgement was not saved')
            return InstallResult(1, steps=tuple(self.results))
        self.approved_opts = replace(self.plan.options, yes=True)

        self.prepare_in_candidate = (
            self.plan.accelerator.action == 'activate'
            and not self.plan.native_memory.selected
            and (self.plan.refresh is None or self.plan.refresh.action == 'no-work')
        )
        self.activated_during_models = False
        self.runtime_changed = False
        # An activation that did not finish before the models, recorded once they pass.
        self.deferred_unfinished: list[str] = []
        # What clears a failed model check, when its cause names one.
        self.failure_remedy: str | None = None

    def _execute_step(self, name: str) -> tuple[StepResult, bool]:
        """Run one step: its result, and whether the step's own rows already told its problem."""
        if self.on_step is not None:
            self.on_step(f'{"Verifying" if name == "doctor" else "Preparing"} {STEP_LABELS[name].lower()}')
        _print_step_header(name)
        outcome = _StepOutcome()
        try:
            if name == 'models':
                self._run_models(outcome)
            elif name == 'setup':
                outcome.rc = self._run_host_setup()
            elif name == 'refresh':
                outcome.rc = plan_actions.apply_refresh(self.plan.refresh, self.approved_opts)
            elif name == 'doctor':
                from daecore.setup.bootstrap.doctor import verify
                # Doctor's rows, or the final check's own refusal row, tell its problems.
                return verify(self.plan.runtime_config), True
            else:
                raise ValueError(f'unknown install step {name!r}')
        except SystemExit as exc:
            outcome.rc = int(exc.code) if isinstance(exc.code, int) else 1
        except Exception as exc:  # noqa: BLE001 — surface anything as a step failure
            return StepResult(name=name, status='failed', rc=1, note=str(exc)), False
        result = self._step_result(name, outcome)
        # A command that exits non-zero has shown why; the model step also shows a degraded model.
        return result, outcome.rc != 0 or result.status == 'advisory'

    def _settle(self, step: StepResult, *, told: bool = False) -> None:
        """Show a settled step in plain output as the receipt shows it: a quiet row when it passed, its problem
        otherwise, unless the step's own rows already told that problem. A step that never started because an
        earlier one did not finish joins one row at the end. The wizard shows its own receipt."""
        from daecore.setup.bootstrap.receipt import show_step_row, step_row

        if self.on_step is None and not (told and step.status != 'ok') and (row := step_row(step)):
            show_step_row(row, stream=sys.stdout)

    def _step_result(self, name: str, outcome: _StepOutcome):
        if name == 'models' and outcome.acceleration_note is not None and outcome.rc in (
            0, exit_codes.PARTIAL,
        ):
            # Core installation completed on the CPU floor, but the resolved
            # accelerated profile did not: the whole install reports partial
            # — automation must be able to distinguish this from a fully
            # ready accelerated installation — and the note names the one
            # exact repair command.
            return StepResult(
                name=name,
                status='unfinished',
                rc=0,
                note=outcome.acceleration_note,
            )
        if name == 'models' and outcome.rc == exit_codes.PARTIAL:
            # PARTIAL (4) is the preparation command's documented supported
            # degradation (no reranker accelerator, classifier unstageable):
            # search serves fusion order and stamping stays deterministic.
            # The embedder — the only bundle later steps require — verified,
            # so dependants proceed and the note carries the honest state.
            return StepResult(
                name=name,
                status='advisory',
                rc=0,
                note='degraded: a documented model fallback is in effect',
            )
        if name == 'setup' and outcome.rc == 0:
            preserved, refused, awaited = planning._install_setup_unmet_postconditions(self.plan.setup)
            if refused:
                return StepResult(
                    name=name,
                    status='failed',
                    rc=1,
                    note=(
                        'selected host targets were refused because ownership '
                        f'could not be proven: {", ".join(refused)}'
                    ),
                )
            unmet = []
            if preserved:
                unmet.append(
                    'approved preservation of customized host content: '
                    f'{", ".join(preserved)}; rerun with --refresh-templates'
                )
            if awaited:
                unmet.append(
                    f'the host has not created {", ".join(awaited)}; '
                    'start the host once, then run daecore setup again'
                )
            if unmet:
                return StepResult(name=name, status='skipped', rc=4, note='. '.join(unmet))
        cause = outcome.failures[0] if outcome.failures and outcome.rc != 0 else None
        if cause is not None:
            # The verdict gives the one fix for every failed model; their own rows carry none.
            remedies = dict.fromkeys(failure.remedy for failure in outcome.failures if failure.remedy)
            self.failure_remedy = '; '.join(remedies) or None
        return StepResult(
            name=name,
            status='ok' if outcome.rc == 0 else 'failed',
            rc=outcome.rc,
            note=cause.detail if cause is not None else '',
        )

    def _run_models(self, outcome: _StepOutcome):
        # An empty first install needs no inference in this interpreter.
        # The transaction proves models in the runtime that will serve
        # agents. Source work and selected imports still need the seed's
        # models: activation cannot replace this running Python process.
        if self.prepare_in_candidate:
            self._activate_before_models(outcome)
        if self.prepare_in_candidate and self.runtime_changed and (
            outcome.acceleration_note is None or acceleration.plan_settled(self.plan.accelerator)
        ):
            outcome.rc = 0
        else:
            # A failed activation retains the existing safe profile.
            # Its models must actually prepare before readiness proceeds.
            outcome.rc = plan_actions.apply_models(self.plan.runtime_config, self.opts.commands,
                                                   memory_wait=self._memory_wait(),
                                                   on_failure=outcome.failures.append)
        if self.deferred_unfinished and outcome.rc in (0, exit_codes.PARTIAL):
            # Only now may a record say the models passed on the safe profile.
            outcome.acceleration_note = acceleration.record_unfinished(self.plan.accelerator,
                                                                       self.deferred_unfinished[-1])
        if (
            self.plan.accelerator.action not in ('activate', 'unfinished')
            and outcome.rc in (0, exit_codes.PARTIAL)
        ):
            outcome.acceleration_note = acceleration.apply_plan(
                self.plan.accelerator,
            )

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

    def _activate_before_models(self, outcome: _StepOutcome):
        stale = planning._validate_runtime_config_plan(self.plan.runtime_config)
        if stale:
            raise ValueError(f'Approved runtime configuration changed: {stale}')
        if self.plan.refresh is not None:
            from daecore.workspace.registry import load_registry
            if load_registry() != self.plan.refresh.registry:
                raise ValueError('Workspace registry changed after install approval')
        if self.plan.setup is not None:
            from daecore.setup.cli import validate_setup_plan
            stale = validate_setup_plan(self.plan.setup)
            if stale:
                raise ValueError(f'Approved host configuration changed: {stale}')
        # The runtime transaction seals a recovery checkpoint before
        # the daemon starts. Establish durable key custody first;
        # later daemon bootstrap must resolve that same key.
        from daecore.security.key_material import bootstrap_master
        bootstrap_master(config=self.plan.runtime_config.config)
        self.activated_during_models = True
        # Only a runtime that changed in this run proved the models: a GPU timing can keep the runtime as it was.
        before = acceleration.current_runtime()
        outcome.acceleration_note = acceleration.apply_plan(self.plan.accelerator,
                                                            defer_unfinished=self.deferred_unfinished)
        self.runtime_changed = acceleration.current_runtime() != before

    def _run_host_setup(self):
        setup_plan = self.plan.setup
        if self.activated_during_models and setup_plan is not None and setup_plan.relay is not None:
            relay = setup_plan.relay
            # Activation can publish the exact relay already approved
            # for host setup. Accept only those bytes as its completed
            # action; keep every host preimage and any differing relay
            # subject to the original frozen-plan guards.
            if relay.payload is not None:
                try:
                    published = relay.destination.read_bytes() == relay.payload
                except FileNotFoundError:
                    published = False
                if published:
                    setup_plan = replace(setup_plan, relay=replace(
                        relay, needs_write=False, destination_exists=True,
                        destination_hash=hashlib.sha256(relay.payload).hexdigest()))
        return plan_actions.apply_hosts(
            setup_plan,
            allow_completed_uninstall=True,
        )

    def _apply_steps(self):
        # Doctor is deliberately delayed until after the daemon + MCP proof so it
        # checks the final live topology rather than a pre-start intermediate state.
        for name in (step for step in STEP_NAMES if step != 'doctor'):
            if name in self.opts.skip:
                self.results.append(StepResult(name=name, status='skipped', note='skipped'))
                self._settle(self.results[-1])
                continue
            blockers = planning._blocked_install_dependencies(self.plan, name, self.results)
            if blockers:
                detail = f'{BLOCKED_BY_PREREQUISITE}: {", ".join(blockers)}'
                self.results.append(StepResult(
                    name=name,
                    status='blocked',
                    rc=1,
                    note=detail,
                ))
                continue
            result, told = self._execute_step(name)
            self.results.append(result)
            if self.on_step is not None:
                self.on_step(STEP_LABELS[name], result)
            self._settle(result, told=told)

    def _apply_native_memory(self):
        blockers = planning._blocked_install_dependencies(self.plan, 'native-memory', self.results)
        if blockers:
            self.results.append(StepResult(name='native-memory', status='blocked', rc=1,
                                           note=f'{BLOCKED_BY_PREREQUISITE}: {", ".join(blockers)}'))
            return
        if self.on_step is not None:
            self.on_step('Connecting agent memory')
        native_outcome = native_memory._apply_native_memory_plan(self.plan.native_memory, config=self.plan.runtime_config.config)
        self.results.append(StepResult(name='native-memory', status='ok' if native_outcome.ok else 'failed',
                                  rc=0 if native_outcome.ok else 1, note=native_outcome.detail))
        if self.on_step is not None:
            self.on_step('Agent memory', self.results[-1])
        self._settle(self.results[-1])

    def _activate_after_preparation(self):
        if not (
            not self.activated_during_models
            and self.plan.accelerator.action in ('activate', 'unfinished')
            and not any(result.status in {'failed', 'blocked'} for result in self.results)
        ):
            return
        if self.on_step is not None:
            self.on_step('Verifying acceleration')
        acceleration_note = acceleration.apply_plan(
            self.plan.accelerator,
        )
        if self.on_step is not None:
            self.on_step('Execution profile', StepResult('acceleration', 'unfinished' if acceleration_note else 'ok',
                                                    note=acceleration_note or ''))
        if acceleration_note is None:
            return
        # The models already showed as passed; what did not finish is the faster profile.
        self._settle(StepResult('acceleration', 'unfinished', note=acceleration_note))
        for index, result in enumerate(self.results):
            if result.name == 'models':
                self.results[index] = StepResult(
                    name='models',
                    status='unfinished',
                    rc=0,
                    note=acceleration_note,
                )
                break

    def _mark_readiness_prerequisites(self, tombstone_error):
        if 'doctor' not in self.opts.skip:
            self.flow.stage(
                'verify',
                'Verifying live readiness',
                detail='Daecore, then MCP, then doctor',
            )

        dependency_blockers = list(
            planning._blocked_install_dependencies(self.plan, 'daemon+mcp', self.results)
        )
        requested_skips = [
            result.name for result in self.results if result.status == 'skipped'
        ]
        if 'doctor' in self.opts.skip:
            requested_skips.append('doctor')
        if dependency_blockers or requested_skips or tombstone_error is not None:
            reasons: list[str] = []
            if dependency_blockers:
                reasons.append(
                    f'{BLOCKED_BY_PREREQUISITE}: '
                    f'{", ".join(dependency_blockers)}'
                )
            if requested_skips:
                reasons.append('not checked, because you skipped '
                               + joined(STEP_LABELS.get(name, name) for name in requested_skips))
            if tombstone_error is not None:
                reasons.append('blocked by uninstall recovery')
            detail = '; '.join(reasons)
            self.results.append(StepResult(
                name='daemon+mcp',
                status='blocked',
                rc=1,
                note=detail,
            ))
            self._settle(self.results[-1])
        if 'doctor' in self.opts.skip:
            self.results.append(StepResult(name='doctor', status='skipped', note='skipped'))
            self._settle(self.results[-1])

    def _verify_service(self, install_transaction_id, tombstone_error):
        if self.on_step is not None:
            self.on_step('Verifying memory service')
        readiness = (
            InstallReadiness(
                'failed',
                False,
                1,
                tombstone_error,
                readiness_steps._install_retry_command(self.plan.options),
            )
            if tombstone_error is not None
            else readiness_steps._verify_install_readiness(
                self.plan.options,
                self.results,
                corpus_applicable=planning._install_corpus_applicability(self.plan),
                runtime_config=self.plan.runtime_config,
                install_transaction_id=install_transaction_id,
                started_at=self.started_at,
            )
        )
        if self.failure_remedy and readiness.retry_command and readiness.status == 'failed':
            # The fix addresses the cause before it names the command to run again.
            readiness = replace(readiness, retry_command=f'{self.failure_remedy}, then run {readiness.retry_command}')
        if not any(result.name == 'daemon+mcp' for result in self.results):
            daemon_ok = (
                readiness.status in {'ready', 'memory-ready'}
                and readiness.verified
                and readiness.exit_code == 0
            )
            if daemon_ok or (readiness.status == 'partial' and readiness.verified):
                # An unfinished-acceleration partial still carries a COMPLETE
                # daemon + MCP proof (readiness only downgrades the verdict), so
                # the node records the truth: the daemon verified.
                daemon_status, daemon_rc = 'ok', 0
            elif readiness.status == 'partial':
                # Live readiness was withheld, not disproven (a requested skip),
                # so the node records the withheld state and the install exits
                # PARTIAL — a 'failed' record here would collapse the
                # automation-visible distinction between partial and a
                # required-stage failure.
                daemon_status, daemon_rc = 'blocked', 1
            else:
                daemon_status, daemon_rc = 'failed', 1
            self.results.append(StepResult(
                name='daemon+mcp',
                status=daemon_status,
                rc=daemon_rc,
                note=readiness.detail,
            ))
            # A failed readiness check closed its own row with the cause.
            self._settle(self.results[-1], told=daemon_status == 'failed')

        if self.on_step is not None:
            service = next(result for result in self.results if result.name == 'daemon+mcp')
            self.on_step('Memory service online' if service.status == 'ok' else 'Memory service', service)
        return readiness

    def _verify_doctor(self, readiness):
        if 'doctor' not in self.opts.skip:
            if readiness.verified:
                doctor_blockers = planning._blocked_install_dependencies(
                    self.plan,
                    'doctor',
                    self.results,
                )
                if doctor_blockers:
                    doctor_result = StepResult(
                        name='doctor',
                        status='blocked',
                        rc=1,
                        note=(
                            f'{BLOCKED_BY_PREREQUISITE}: '
                            f'{", ".join(doctor_blockers)}'
                        ),
                    )
                else:
                    doctor_result, _told = self._execute_step('doctor')
            else:
                doctor_result = StepResult(
                    name='doctor',
                    status='blocked',
                    rc=1,
                    note=f'{BLOCKED_BY_READINESS}: {readiness.status}',
                )
            self.results.append(doctor_result)
            if self.on_step is not None:
                self.on_step('Full diagnostics', doctor_result)
            if doctor_result.status == 'failed':
                readiness = InstallReadiness(
                    'failed',
                    False,
                    1,
                    f'doctor exited {doctor_result.rc}; readiness not established',
                    'daecore doctor',
                )
        return readiness

    def _finalize(self, readiness, install_transaction_id):
        finalization = native_memory._finalize_orphaned_bundle(self.plan.orphan_manifest, readiness)
        if finalization is not None and not finalization.ok:
            readiness = InstallReadiness(
                'failed',
                readiness.verified,
                1,
                f'live readiness verified, but {finalization.detail}',
                readiness_steps._install_retry_command(self.plan.options),
            )
        # A verified installation that only optional acceleration kept from finishing
        # may start again; the block stays after any failed proof or skipped step.
        if install_transaction_id is not None and readiness.core_proven:
            tombstone_error = readiness_steps._release_uninstall_tombstone_after_readiness(
                install_transaction_id,
            )
            if tombstone_error is not None:
                readiness = InstallReadiness(
                    'failed',
                    readiness.verified,
                    1,
                    tombstone_error,
                    readiness_steps._install_retry_command(self.plan.options),
                )
        elif install_transaction_id is not None and readiness.status == 'partial':
            # Set up in part, the block stays: a restart would find Daecore off with nothing having said so.
            readiness = replace(readiness, detail=f'{readiness.detail} The earlier uninstall keeps Daecore '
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
        close_flow(self.plan, result, self.flow, stream=sys.stdout)
        return result


def _print_step_header(name: str) -> None:
    # A lightweight step marker, not a second header: the flow's header owns
    # the one header for the whole command (the house one-header-per-verb
    # style); each step is a `[name]` line above its delegated output. Install
    # deliberately does not use `term.section` — that renders a titled band
    # with a rule, which is for grouping many rows (doctor's checklist), not
    # for introducing a single step's output.
    term.step('info', STEP_LABELS[name], stream=sys.stdout)
