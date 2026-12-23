"""Coordinate refresh selection, publication recovery and live build completion."""
from __future__ import annotations

import sys
import time
from pathlib import Path

from daecore import config as configuration
from daecore import envconf, exit_codes, term
from daecore.retrieval import damaged_index, rebuild
from daecore.retrieval.build.results import PublicationStatus

from . import refresh_offline as offline
from . import refresh_reporting as report
from . import refresh_targets as targets


def _refuse_pending_profile_transition() -> int | None:
    """Refuse to rebuild while an update's profile transition is pending.

    Only the candidate the transition staged may build under it; any other
    process leaves the interrupted transition to ``daecore update``.
    """
    from daecore.inference import profile as execution_profile

    try:
        if execution_profile.active_profile().provenance == 'pending-candidate':
            return None
        record = execution_profile.load_state_strict()
    except execution_profile.ProfileStateError as exc:
        term.step('fail', 'Execution-profile state is unreadable', detail=str(exc), stream=sys.stderr)
        return exit_codes.FAILED
    if record is None or record.pending is None:
        return None
    # Only an interrupted update stages a pending execution profile.
    term.step(
        'fail',
        'An interrupted update is still pending',
        detail='refresh waits until the update finishes',
        stream=sys.stderr,
    )
    term.fix_hint('daecore update', stream=sys.stderr)
    return exit_codes.FAILED


def cmd_refresh(
    args,
    *,
    config_override=None,
    connected: bool = False,
    flow=None,
    workspace_config_overrides=None,
    registry_override=None,
):
    """Rebuild an index with a connected lifecycle on the operator surface."""
    if flow is not None:
        return _cmd_refresh(
            args,
            config_override=config_override,
            connected=True,
            flow=flow,
            finish_flow=False,
            workspace_config_overrides=workspace_config_overrides,
            registry_override=registry_override,
        )
    if connected:
        return _cmd_refresh(
            args,
            config_override=config_override,
            connected=True,
            workspace_config_overrides=workspace_config_overrides,
            registry_override=registry_override,
        )
    with term.lifecycle(targets.title(args), stream=sys.stdout) as flow:
        cold = bool(getattr(args, 'cold', False))
        flow.stage(
            'resolved',
            'Planning the refresh',
            detail=(
                'all registered workspaces · cold'
                if cold and bool(getattr(args, 'rebuild_global', False))
                else 'all registered workspaces'
                if getattr(args, 'rebuild_global', False)
                else 'current registered workspace'
            ),
        )
        rc = _cmd_refresh(
            args,
            config_override=config_override,
            connected=True,
            flow=flow,
            finish_flow=True,
            workspace_config_overrides=workspace_config_overrides,
            registry_override=registry_override,
        )
        if not flow.finished:
            flow.finish(
                'complete' if rc == exit_codes.OK else 'failed',
                detail='refresh did not reach a verified index receipt',
            )
        return rc


def _cmd_refresh(
    args,
    *,
    config_override=None,
    connected: bool = False,
    flow=None,
    finish_flow: bool = False,
    workspace_config_overrides=None,
    registry_override=None,
):
    return _RefreshExecution(
        args, config_override=config_override, connected=connected, flow=flow,
        finish_flow=finish_flow, workspace_config_overrides=workspace_config_overrides,
        registry_override=registry_override,
    ).execute()


class _RefreshExecution:
    """One command's resolved inputs, live build and ordered completion effects."""

    def __init__(self, args, *, config_override, connected, flow, finish_flow,
                 workspace_config_overrides, registry_override):
        self.args = args
        self.config_override = config_override
        self.connected = connected
        self.flow = flow
        self.finish_flow = finish_flow
        self.workspace_config_overrides = workspace_config_overrides
        self.registry_override = registry_override

    def execute(self):
        code = self._resolve_configuration()
        if code is not None:
            return code
        code = self._select_target()
        if code is not None:
            return code
        self._describe_target()
        code = self._bind_registry()
        if code is not None:
            return code
        # Bind the residency decision before any crash-recovery work. Publication
        # completion can rerun admission and vector stages; allowing it
        # to execute here would put model-heavy mutation in the live lane even when
        # dispatch admitted this command only under exclusive maintenance.
        from daecore.inference.residency import ResidencyMode
        self.residency = getattr(self.args, '_daecore_residency_decision', None)
        if self.residency is not None and self.residency.mode is ResidencyMode.OFFLINE_REQUIRED:
            return offline.run(
                self.config,
                self.residency,
                cold=self.cold,
                registry_override=self.registry_override or self.live_registry,
                workspace_config_overrides=self.workspace_config_overrides,
                attempt_publication_recovery=self.refresh_all and not self.cold, refresh_request=self.request,
                connected=self.connected,
                flow=self.flow,
                finish_flow=self.finish_flow,
            )
        # A cold build is slow enough that reading the whole old index first costs little. Any other build looks that
        # closely only when it fails.
        self._replace_damaged_index(every_page=self.cold)
        return damaged_index.build_past_damage(
            self._build_live, lambda: self._replace_damaged_index(every_page=True))

    def _build_live(self):
        recovered = self._recover_publication()
        if recovered is not None:
            return recovered
        return self._run_live()

    def _replace_damaged_index(self, *, every_page: bool) -> bool:
        if not damaged_index.unselect_if_damaged(self.config, every_page=every_page):
            return False
        term.step(
            'warn', 'The search index is damaged',
            detail='building a new one from your files and memories; searches wait until it is ready',
            stream=sys.stderr,
        )
        return True

    def _resolve_configuration(self):
        self.cold = bool(getattr(self.args, 'cold', False))
        if self.cold and not bool(getattr(self.args, 'rebuild_global', False)):
            term.step(
                'fail',
                '--cold requires --all',
                detail='cold mode always rebuilds every registered workspace',
                stream=sys.stderr,
            )
            term.fix_hint('daecore refresh --all --cold', stream=sys.stderr)
            return exit_codes.USAGE
        requested_all = bool(getattr(self.args, 'rebuild_global', False))
        self.request = rebuild.RefreshRequest(None if requested_all else targets.workspace_root(self.args), self.cold)
        self.config = self._load_config()
        from daecore.inference.memory_budget import pin_gpu_reserve_mb

        pin_gpu_reserve_mb(self.config.resources.gpu_reserve_mb)
        pending_rc = _refuse_pending_profile_transition()
        if pending_rc is not None:
            return pending_rc
        # Resolve hard authority drift before the cwd gate. A plain refresh is
        # workspace-scoped only in the ordinary case; applying a model/index
        # geometry change is installation-wide and must work from any directory.
        # Install has already approved one exact workspace, authority revision,
        # registry, and source snapshot, and hands them here as overrides. A missing
        # first generation is expected on that path and must not widen the approved
        # scoped build into an unrelated all-workspace cold refresh.
        self.hard_pending = bool(
            not self.cold
            and self.workspace_config_overrides is None
            and configuration.hard_refresh_required(self.config)
        )
        self.refresh_all = requested_all or self.hard_pending
        return None

    def _load_config(self):
        if self.config_override is not None:
            return self.config_override
        resolved = getattr(self.args, '_daecore_resolved_config', None)
        return configuration.load_config() if resolved is None else resolved

    def _select_target(self):
        self.scoped_entry = None
        code = self._select_every_workspace() if self.refresh_all else self._select_one_workspace()
        if code is None and self.hard_pending:
            self._widen_for_hard_change()
        return code

    def _select_every_workspace(self):
        """Refuse when nothing is registered or enabled. ``--all`` rebuilds what the index holds and registers nothing,
        so it needs no registered current folder. It also owns a memory-only index made before any folder was added,
        once a read-only check shows that no corpus rows could be lost."""
        from daecore.workspace.registry import load_registry

        reg = load_registry()
        if reg is None or not reg.workspaces:
            if reg is None or not rebuild.memory_only_index_exists(self.config):
                report.no_workspace_registered(stream=sys.stderr)
                return exit_codes.FAILED
            return None
        if reg.enabled_workspaces():
            return None
        term.state_notice(
            'Every registered workspace is disabled', detail='nothing to rebuild',
            action_label='enable', action='daecore enable <workspace>', stream=sys.stderr,
        )
        return exit_codes.DISABLED

    def _select_one_workspace(self):
        gate = targets.require_registered(self.args)
        if isinstance(gate, int):
            return gate
        self.scoped_entry = gate
        return None

    def _widen_for_hard_change(self):
        """The ordinary verb selects the minimum *correct* rebuild. A hard authority swap cannot reuse the prior
        generation safely, so it becomes the one clean global build; operators need not know or repeat the flag."""
        self.cold = True
        self.refresh_all = True
        term.step(
            'info', 'Hard configuration change',
            detail='refreshing every workspace without reusable build state', stream=sys.stdout,
        )

    def _describe_target(self):
        # Default `refresh` re-indexes ONLY the current workspace, which the
        # registration gate above already resolved; `--all` rebuilds
        # every registered workspace and leaves the scoped target unset.
        self.sub = (
            'all workspaces · cold' if self.cold
            else 'all workspaces' if self.refresh_all
            else self.scoped_entry.display_name
        )
        if not self.connected:
            term.header('Refresh the index', self.sub, stream=sys.stdout)
        if self.flow is not None:
            self.flow.stage(
                'preflight',
                'Validating refresh target',
                detail=f'{self.sub} · {self.config.index_path}',
            )
        term.step('info', 'Index', detail=str(self.config.index_path), stream=sys.stdout)

    def _bind_registry(self):
        # Resolve the live registry once and refuse a registry that drifted since
        # a refresh was approved. Hoisted out of the
        # build dispatch so the try below wraps only the build core, where a
        # backstop residency escalation can surface.
        from daecore.workspace.registry import load_registry
        self.live_registry = load_registry()
        if self.registry_override is not None and self.live_registry != self.registry_override:
            term.step(
                'fail',
                'Workspace registry changed after refresh approval',
                detail='rerun the approving command',
                stream=sys.stderr,
            )
            return exit_codes.FAILED
        return None

    def _recover_publication(self):
        # Crash-after-flip recovery. A generation whose publication never completed
        # is ALREADY SERVED and strictly fresher than the one it replaced, so the
        # repair is to finish it rather than to build over it. Probing costs one
        # small read of the pointed generation, and only the whole-index path can
        # reach it: scoped builds never attest a publication. Explicit
        # cold mode requests a new clean-room generation, so it bypasses this warm
        # completion shortcut.
        if self.cold or not self.refresh_all:
            return None
        recovery = _complete_interrupted_publication(self.config, self.registry_override or self.live_registry)
        if recovery is None:
            return None
        recovery_rc, note = recovery
        if recovery_rc != exit_codes.OK and self._replace_damaged_index(every_page=True):
            return None
        if self.flow is not None:
            self.flow.stage('verify', 'Completing interrupted publication', detail=note)
        if self.flow is not None and self.finish_flow:
            self.flow.finish('ready' if recovery_rc == exit_codes.OK else 'partial', detail=note)
        return recovery_rc

    def _run_live(self):
        report.preflight(
            self.config,
            cold=self.cold,
            refresh_all=self.refresh_all,
            registry=self.registry_override or self.live_registry,
        )
        if self.flow is not None:
            self.flow.stage(
                'apply',
                'Updating the index',
                detail=self.sub,
            )

        t0 = time.perf_counter()
        from daecore.inference.residency import ResidencyEscalationRequired
        from daecore.storage.index import generations as gens

        def _run_build():
            return rebuild.rebuild_index(
                self.config,
                self.registry_override or self.live_registry,
                workspace_id=None if self.refresh_all else self.scoped_entry.workspace_id,
                cold=self.cold, refresh_request=self.request,
                workspace_config_overrides=self.workspace_config_overrides,
            )

        try:
            # Operator priority: while this fence is up, an in-flight automatic
            # build yields at its next durable batch boundary and the daemon
            # defers new index mutation; removing it (context exit) is the resume
            # signal for automatic synchronization.
            with gens.manual_build_priority('manual refresh'):
                self.result = rebuild.wait_for_manual_build(_run_build, on_wait=report.announce_build_wait)
        except ResidencyEscalationRequired as exc:
            # Backstop for a race: the build core decided it needs the exclusive
            # offline path after this live scope was already admitted. Refuse
            # WITHOUT entering the fence (never fence from a live scope) and tell
            # the operator to rerun — a rerun re-resolves residency and enters
            # offline maintenance automatically.
            if damaged_index.is_damaged(self.config, every_page=True):
                return offline.refuse_damaged_index()  # A rerun could not stop Daecore over a damaged index.
            return report.residency_refusal(exc)
        # A completed global rebuild proves this host had room for the build the
        # daemon may have deferred, so clear any durable residency-skip marker —
        # otherwise doctor/status nag forever on a host that has since recovered.
        # Reached only after the build returned (a failure returned above) and only
        # for the whole-index rebuild the marker tracks.
        if self.refresh_all:
            from daecore.retrieval.resource_posture import clear_daemon_residency_skip
            clear_daemon_residency_skip(self.config)
        self.elapsed = time.perf_counter() - t0
        return self._finish()

    def _finish(self):
        self.publication = PublicationStatus.from_result(self.result)
        report.partial_warnings(self.publication)
        self.chunk_count = report.build_receipt(self.result)
        self._report_empty_sources()
        self._prune_artifacts()
        self._restart_daemon()
        return self._final_receipt()

    def _report_empty_sources(self):
        # Indexed zero chunks usually means a stale path or wrong glob.
        # Surfacing the per-source paths the indexer actually expanded helps
        # the user spot a typo without hunting through the authority stanza.
        if self.chunk_count == 0:
            from daecore.retrieval.workspace_resolution import configured_source_entries

            source_entries = configured_source_entries(self.config)
            term.step(
                'warn', 'No passages indexed',
                detail='configured source paths and files matched nothing',
                stream=sys.stderr,
            )
            term.panel(
                'Configured sources',
                [
                    (
                        f'{entry.workspace_name}:{s.name}',
                        f"path={s.path}, files={list(s.files)!r}",
                    )
                    for entry in source_entries
                    for s in (entry.source,)
                ],
                stream=sys.stderr,
            )
            term.fix_hint('daecore refresh', stream=sys.stderr)

    def _prune_artifacts(self):
        # Artifact-hygiene sweep: every temp/backup file is reusable or
        # auto-pruned. Best-effort — a sweep failure must never
        # fail a refresh that already succeeded. DAECORE_ARTIFACT_PRUNE_DISABLED
        # is the emergency stop.
        try:
            if not envconf.get('DAECORE_ARTIFACT_PRUNE_DISABLED'):
                from daecore.paths import home as _home
                from daecore.storage.janitor import execute_prune, plan_prune
                if self.flow is not None:
                    self.flow.stage(
                        'apply',
                        'Pruning superseded artifacts',
                        detail='best-effort hygiene sweep',
                    )
                _report = execute_prune(plan_prune(_home(), index_paths=(Path(self.config.index_path),)))
                for error in _report.get('errors', ()):
                    term.step('warn', 'Cleanup pending', detail=error, stream=sys.stderr)
                if _report['deleted']:
                    term.step(
                        'info', 'Prune',
                        detail=(
                            f"removed {term.format_bytes(_report['bytes_removed'])} of file data across "
                            f"{term.count(_report['deleted'], 'superseded artifact')}"
                        ),
                        stream=sys.stdout,
                    )
        except Exception as exc:  # noqa: BLE001 — hygiene does not undo a successful refresh
            term.step('warn', 'Cleanup pending', detail=str(exc), stream=sys.stderr)

    def _restart_daemon(self):
        # A running daemon keeps serving the generation (and the embedder) it
        # opened at boot until it reopens; generation-aware daemons reopen on
        # their next request, older runtimes never do, and an embedder swap
        # always needs a model reload. Bounce the daemon after
        # a successful refresh so every runtime serves the fresh index
        # immediately — restart is graceful (drain + spawn) and connected hosts
        # reattach through their relay on the next tool call.
        self.restart_failed = False
        if self.chunk_count == 0 or getattr(self.args, '_skip_daemon_restart', False) or not _daemon_is_running():
            return
        if self.flow is not None:
            self.flow.stage('apply', 'Restarting Daecore', detail='published generation serves immediately')
        try:
            from daecore.cli.commands.restart import cmd_restart

            if cmd_restart(self.args, flow=term.child_flow(stream=sys.stdout)) == exit_codes.OK:
                return
            title, detail = 'Daecore restart deferred', 'Daecore may still serve the previous index'
        except Exception as e:  # noqa: BLE001 — refresh already succeeded
            title, detail = 'Daecore restart failed', f'{term.reason(e)}; Daecore is serving the previous index'
        self.restart_failed = True
        term.step('warn', title, detail=detail, stream=sys.stdout)
        term.fix_hint('daecore restart', stream=sys.stdout)

    def _final_receipt(self):
        if self.flow is not None:
            report.verified_receipt(
                self.flow,
                chunk_count=self.chunk_count,
                restart_failed=self.restart_failed,
                status=self.publication,
                finish=self.finish_flow,
            )
        elif not self.connected:
            term.summary(
                f"Indexed {term.count(self.chunk_count, 'passage')}",
                elapsed=term.fmt_secs(self.elapsed),
                ok=self.chunk_count > 0,
                stream=sys.stdout,
            )
        return report.refresh_exit(self.publication, restart_failed=self.restart_failed)


def _daemon_is_running() -> bool:
    try:
        from daecore.daemon.status import build_snapshot

        return bool(build_snapshot().get('alive'))
    except Exception:  # noqa: BLE001 — liveness probe is best-effort
        return False


def _complete_interrupted_publication(config, registry):
    """Finish an interrupted publication instead of rebuilding over it.

    Returns ``None`` when there is nothing to complete, so the caller runs the
    ordinary rebuild it was asked for. Otherwise ``(exit_code, note)``: the
    code reports whether the served generation completed its handoff. A withheld completion is
    non-success WITHOUT any rollback — the generation keeps serving either way,
    and a rerun retries the completion.
    """
    from daecore.retrieval.rebuild import complete_interrupted_publication

    outcome = complete_interrupted_publication(config, registry)
    if outcome is None:
        return None
    return report.publication_outcome(outcome.complete, outcome.summary)
