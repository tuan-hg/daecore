"""`daecore memory backup` and `daecore memory restore`.

Two halves of one custody contract. A backup is an immutable, installation-
bound encrypted checkpoint written to a destination the operator names; a
restore replaces this installation's complete checkpointed state from one such
checkpoint, and nothing less.

Both render from one typed result, so the polished human view and the stable
``--json`` object can never disagree about what happened.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daecore import exit_codes, term
from daecore._exclusive_lock import lock_fault
from daecore.artifact_observation import (
    ARTIFACT_TIMES,
    MAX_ARTIFACT_OBSERVATIONS,
    ArtifactObservation,
)
from daecore.backup.checkpoint.contracts import CheckpointError
from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
from daecore.backup.core import resolve_encrypted_master_key
from daecore.cli import data
from daecore.cli.common import shown_error
from daecore.config import load_config
from daecore.storage.encrypted_snapshot import BackupRestoreError

# Why Daecore kept a checkpoint, from the last part of its name.
_CHECKPOINT_REASONS = {'m': 'scheduled', 'p': 'before a change'}

EXCLUDED_SURFACES = (
    'derived search indexes',
    'model bundles',
    'query telemetry archives',
    'source files',
    'host configuration',
)
"""What a checkpoint deliberately leaves out. Each is rebuilt from the restored
canonical state, independently retained, or owned by its source."""


@dataclass(frozen=True)
class BackupOutcome:
    """Everything both views of a backup render from."""

    ok: bool
    destination: Path
    detail: str
    checkpoint_id: str | None = None
    created_at: str | None = None
    manifest_digest: str | None = None
    project_count: int = 0
    record_count: int = 0
    key_envelope_count: int = 0
    verified: bool = False
    meta_included: bool = False
    recovery_command: str | None = None
    artifact: ArtifactObservation | None = None

    def to_dict(self) -> dict[str, Any]:
        from daecore.time_utils import calendar, shown_times

        return shown_times({
            'ok': self.ok,
            'destination': str(self.destination),
            'detail': self.detail,
            'checkpoint_id': self.checkpoint_id,
            'created_at': self.created_at,
            'manifest_digest': self.manifest_digest,
            'included': {
                'canonical_meta': self.meta_included,
                'canonical_stores': self.project_count,
                'records': self.record_count,
                'key_envelopes': self.key_envelope_count,
            },
            'excluded': list(EXCLUDED_SURFACES),
            'verified': self.verified,
            'recovery_command': self.recovery_command,
            'artifact': None if self.artifact is None else self.artifact.as_dict(),
        }, (('created_at',), ('artifact', 'created_at'), ('artifact', 'verification', 'at')), calendar())


@dataclass(frozen=True)
class RestoreOutcome:
    """Everything both views of a restore render from."""

    ok: bool
    checkpoint: Path
    detail: str
    approved: bool = False
    replaced_existing: bool = False
    checkpoint_id: str | None = None
    manifest_digest: str | None = None
    project_count: int = 0
    record_count: int = 0
    index_rebuilt: bool = False
    index_chunk_count: int = 0
    erasure_refused_count: int = 0
    meta_restored: bool = False
    recovery_command: str | None = None
    artifact: ArtifactObservation | None = None
    kept_aside: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        from daecore.time_utils import calendar, shown_times

        return shown_times({
            'ok': self.ok,
            'checkpoint': str(self.checkpoint),
            'detail': self.detail,
            'approved': self.approved,
            'replaced_existing': self.replaced_existing,
            'checkpoint_id': self.checkpoint_id,
            'manifest_digest': self.manifest_digest,
            'restored': {
                'canonical_meta': self.meta_restored,
                'canonical_stores': self.project_count,
                'records': self.record_count,
            },
            'index_rebuilt': self.index_rebuilt,
            'index_chunk_count': self.index_chunk_count,
            'erasure_refused_count': self.erasure_refused_count,
            'kept_aside': str(self.kept_aside) if self.kept_aside else None,
            'recovery_command': self.recovery_command,
            'artifact': None if self.artifact is None else self.artifact.as_dict(),
        }, (('artifact', 'created_at'), ('artifact', 'verification', 'at')), calendar())


def _checkpoint_engine(config) -> CanonicalCheckpointEngine:
    from daecore.assurance.access import resolve_assurance_home
    from daecore.security.key_material import encrypted_artifacts_present

    checkpoint_home = resolve_assurance_home(config_override=config)
    master_key = (
        resolve_encrypted_master_key(config)
        if encrypted_artifacts_present(checkpoint_home)
        else None
    )
    if master_key is None:
        from daecore.security.key_material import KeyMaterialUnavailableError, resolve_master

        try:
            master_key = bytes(resolve_master(config=config, home=checkpoint_home).key)
        except KeyMaterialUnavailableError:
            pass  # Restore may recover custody from an authenticated checkpoint.
        except (UnicodeError, ValueError) as exc:
            raise BackupRestoreError(f'live key custody could not be verified: {exc}') from exc
    return CanonicalCheckpointEngine(checkpoint_home, master_key)


# --- backup ------------------------------------------------------------------


def _run_backup(config, destination: Path, *, machine: bool) -> BackupOutcome:
    """Create one checkpoint and describe the outcome, however it ends; ``machine`` for --json."""
    from daecore.backup.checkpoint.inventory import verified_observation
    from daecore.storage.database import StoreFsUnsafeError

    try:
        result = _checkpoint_engine(config).create_explicit(destination)
    except StoreFsUnsafeError as exc:
        return BackupOutcome(
            False, destination, str(exc),
            recovery_command='daecore relocate <folder on a fixed local drive>',
        )
    except (BackupRestoreError, CheckpointError, OSError) as exc:
        return BackupOutcome(
            False, destination, shown_error(exc, machine=machine),
            recovery_command=(
                'daecore memory backup <new-path>  (a checkpoint is immutable; '
                'choose a destination that does not exist)'
            ),
        )
    return BackupOutcome(
        ok=True,
        destination=result.path,
        detail=f'checkpoint written to {result.path}',
        created_at=result.created_at,
        checkpoint_id=result.checkpoint_id,
        manifest_digest=result.manifest_digest,
        project_count=result.project_count,
        record_count=result.record_count,
        key_envelope_count=result.key_envelope_count,
        meta_included=result.meta_included,
        verified=True,
        artifact=verified_observation(result.path, result.manifest_digest, created_at=result.created_at,
                                      scope='Checkpoint contents independently verified at creation; restore revalidates them.'),
    )


def cmd_backup(args) -> int:
    config = load_config()
    destination = Path(args.path)
    as_json = bool(getattr(args, 'json', False))

    if as_json:
        outcome = _run_backup(config, destination, machine=True)
        data.emit_json(outcome.to_dict())
        return exit_codes.OK if outcome.ok else exit_codes.FAILED

    with term.lifecycle(f'Backing up to {destination.absolute()}', stream=sys.stdout,
                        verdicts={'failed': 'Backup did not finish'}) as flow:
        flow.stage('resolved', 'Checking the backup folder', detail=str(destination))
        flow.stage('apply', 'Saving memory and settings', detail='encrypted; search indexes are left out')
        with term.task('Copying memory and settings', stream=sys.stdout) as task:
            outcome = _run_backup(config, destination, machine=False)
            # A failure is told once, on this row, with its fix.
            task.stop('ok' if outcome.ok else 'fail', detail='copied and checked' if outcome.ok else outcome.detail,
                      fix=None if outcome.ok else outcome.recovery_command or 'daecore doctor')
        return _finish_backup(outcome, flow=flow)


def _held(records: int, settings: bool) -> str:
    """What a checkpoint holds, as its plan and verdicts say it."""
    if not records and not settings:
        return 'no memory records or settings'
    return term.count(records, 'memory record') + (' and the settings' if settings else '')


def _finish_backup(outcome: BackupOutcome, *, flow) -> int:
    """Close the backup's flow with what was saved, or that nothing was, and return the exit code."""
    if not outcome.ok:
        flow.finish('failed', detail='no backup was written')
        return exit_codes.FAILED
    held = _held(outcome.record_count, outcome.meta_included)
    flow.finish('complete', title='Backup saved',
                detail=f'{held}; search indexes are left out, since a restore rebuilds them'
                if outcome.record_count or outcome.meta_included else f'it holds {held}')
    return exit_codes.OK


# --- restore -----------------------------------------------------------------


def _restore_review(plan) -> tuple[list[tuple[str, str]], list[str]]:
    """The exact replacement a person is being asked to approve: aligned rows, then each paragraph that
    needs attention.

    The checkpoint's own signed manifest is read here, before the prompt, so
    the approval is informed by what the checkpoint actually holds. An empty
    or near-empty checkpoint is the one case where "replace everything" is
    indistinguishable from "erase everything", and the person approving it
    must be able to see that from the plan rather than from the result.
    """
    # The flow's title names the checkpoint's folder, on one line for copying.
    rows = [
        ('Taken', term.format_when(plan.created_at)),
        ('Holds', _held(plan.record_count, plan.meta_included)),
        ('Installation', str(plan.destination_home)),
        ('Replaces', 'all its memory and settings, as one unit'),
        # Without a store's own erasure record, only the record of erasures keeps erased memory erased.
        ('Erased memory', 'stays erased only if the record of erasures still lists it'
         if _erasure_floor_unknown(plan) else 'stays erased'),
        ('Then', 'rebuilds the search index and checks it; the checkpoint is not changed'),
    ]
    attention = ['This checkpoint holds no memory: restoring it leaves this installation empty.'
                 ] if not plan.record_count else []
    attention.extend(f'{store.path} could not be verified ({store.reason}). What it holds is kept aside, '
                     'not deleted.' + (' Its own erasure record cannot be read either.'
                                       if store.erasure_floor_unknown else '')
                     for store in plan.damaged_live_stores)
    return rows, attention


def _erasure_floor_unknown(plan) -> bool:
    """Whether a damaged store's erasure floor is unreadable, leaving the erasure ledger as the only guard."""
    return any(store.erasure_floor_unknown for store in plan.damaged_live_stores)


def _plan_restore(config, checkpoint: Path):
    engine = _checkpoint_engine(config)
    return engine, engine.plan_explicit_restore(checkpoint)


def _run_restore(config, engine, plan, *, machine: bool) -> RestoreOutcome:
    from daecore.backup.checkpoint.inventory import verified_observation
    from daecore.storage.database import StoreFsUnsafeError

    try:
        result = engine.restore_explicit(config, plan)
    except StoreFsUnsafeError as exc:
        return RestoreOutcome(
            False, plan.path, str(exc), approved=True,
            recovery_command='daecore relocate <folder on a fixed local drive>',
        )
    except (BackupRestoreError, CheckpointError, OSError) as exc:
        if lock_fault(exc) is not None:
            raise  # A lock fault is the operator's to repair; the command boundary reports it.
        return RestoreOutcome(
            False,
            plan.path,
            shown_error(exc, machine=machine),
            approved=True,
            recovery_command='daecore status',
        )
    return RestoreOutcome(
        ok=True,
        checkpoint=plan.path,
        detail=f'restored from {result.path}',
        approved=True,
        replaced_existing=result.replaced_existing,
        checkpoint_id=result.checkpoint_id,
        manifest_digest=result.manifest_digest,
        project_count=result.project_count,
        record_count=result.record_count,
        meta_restored=result.meta_restored,
        index_rebuilt=result.index_rebuilt,
        index_chunk_count=result.index_chunk_count,
        erasure_refused_count=result.erasure_refused_count,
        kept_aside=result.kept_aside,
        artifact=verified_observation(plan.path, result.manifest_digest, created_at=plan.created_at,
                                      scope='Checkpoint verified for this completed restore; later restoration needs a new preview.',
                                      managed=None),
    )


def _resolve_checkpoint(config, name: str) -> Path:
    """A backup folder, or the bare name of a checkpoint Daecore keeps."""
    path = Path(name)
    if path.exists() or len(path.parts) != 1:
        return path
    kept = _checkpoint_engine(config).managed_root / name
    return kept if kept.is_dir() else path


def restore_listing(detail: str, *, artifacts=(), issues=(), selectable=()) -> dict:
    """One current artifact observation, including every unselectable entry."""
    from daecore.time_utils import calendar, shown_times, utc_now

    observation = {'state': 'partial' if issues else 'available', 'observed_at': utc_now().isoformat(),
                   'items': [item.as_dict() for item in artifacts], 'issues': list(issues)}
    return shown_times({
        'ok': False, 'action': 'list', 'detail': detail,
        'artifacts': observation, 'selectable': list(selectable),
    }, tuple(('artifacts', *path) for path in ARTIFACT_TIMES), calendar())


# What leads a retained backup's reason in the restore list; an unsupported
# format's reason already says this version cannot read it.
_EXCLUDED = {'incompatible': 'made by another Daecore version: ', 'unsupported': ''}


def _pick_checkpoint(config, *, as_json: bool) -> Path | int:
    """Offer authenticated current-format entries; disclose everything else."""
    from daecore.backup.checkpoint.inventory import recovery_candidates
    from daecore.resources.artifacts import compatibility_label
    from daecore.time_utils import parse_time

    try:
        engine = _checkpoint_engine(config)
        census = engine.artifact_census(max_entries=MAX_ARTIFACT_OBSERVATIONS)
        artifacts = census.artifacts
        entries = {str(entry.path.absolute()): entry for entry in recovery_candidates(census.entries)}
        issues = (*census.issues, *(f'{item.path.name}: {item.reason}' for item in census.outcomes
                                   if item.status in {'failed', 'deferred'}))
    except (BackupRestoreError, CheckpointError, OSError) as exc:
        artifacts, entries, issues = (), {}, (shown_error(exc, machine=as_json),)
    selectable = [item for item in artifacts if item.path in entries]
    excluded = [item for item in artifacts if item not in selectable]
    failed = not selectable and bool(issues or excluded)
    if as_json:
        data.emit_json(restore_listing(
            'no checkpoint can be selected from this observation' if failed else
            'name a checkpoint or backup folder to restore', artifacts=artifacts, issues=issues,
            selectable=[Path(item.path).name for item in selectable],
        ))
        return exit_codes.FAILED if failed else exit_codes.USAGE
    if excluded:
        # Each row says why: another version's format, or a folder whose ownership is not established.
        term.panel('Not offered for restore', [
            (Path(item.path).name, _EXCLUDED.get(item.compatibility, f'{compatibility_label(item)}: ')
             + item.compatibility_reason)
            for item in excluded], stream=sys.stderr)
    if issues:
        term.step('warn', 'Checkpoint observation is incomplete', detail='; '.join(issues), stream=sys.stderr)
    if failed:
        term.step('fail', 'No selectable checkpoint',
                  fix='daecore memory restore <backup folder>', stream=sys.stderr)
        return exit_codes.FAILED
    if not selectable:
        term.step('warn', 'No checkpoints yet', path=str(engine.managed_root),
                  fix='daecore memory restore <backup folder>', stream=sys.stderr)
        return exit_codes.USAGE
    # Each offered checkpoint is in a format this version restores, so its row says when and why it was taken.
    rows = [(Path(item.path).name,
             f'{term.format_when(parse_time(item.created_at))} {term.glyph("·", sys.stdout)} '
             f'{_CHECKPOINT_REASONS.get(Path(item.path).name.rsplit("-", 1)[-1], "checkpoint")}')
            for item in selectable]
    try:
        name = term.choose("Which checkpoint should replace this installation's memory?", rows)
    except RuntimeError:
        term.panel('Checkpoints', rows, stream=sys.stdout)
        term.fix_hint('daecore memory restore <name>', stream=sys.stdout)
        return exit_codes.USAGE
    return engine.managed_root / name


def cmd_restore(args) -> int:
    from daecore.inference.memory_budget import pin_gpu_reserve_mb
    from daecore.time_utils import calendar, shown_times

    config = load_config()
    pin_gpu_reserve_mb(config.resources.gpu_reserve_mb)
    name = getattr(args, 'path', None)
    checkpoint = None if name is None else Path(name)
    as_json = bool(getattr(args, 'json', False))
    assume_yes = bool(getattr(args, 'yes', False))
    dry_run = bool(getattr(args, 'dry_run', False))

    if dry_run and assume_yes:
        detail = '--dry-run cannot approve a restore; omit --yes'
        if as_json:
            data.emit_json(restore_listing(detail) if checkpoint is None
                           else RestoreOutcome(False, checkpoint, detail).to_dict())
        else:
            from daecore.term.verb_help import render_usage_error

            render_usage_error('daecore memory restore', detail)
        return exit_codes.USAGE
    if name is None:
        picked = _pick_checkpoint(config, as_json=as_json)
        if isinstance(picked, int):
            return picked
        checkpoint = picked
    if as_json and not assume_yes and not dry_run:
        # JSON is non-interactive by construction, so it can never carry an
        # approval for a complete replacement of canonical state.
        data.emit_json(
            RestoreOutcome(
                False,
                checkpoint,
                'restore with --json is non-interactive and requires --yes to '
                'approve the resolved replacement plan',
            ).to_dict()
        )
        return exit_codes.USAGE

    from daecore.backup.checkpoint.verify import checkpoint_access

    try:
        if name is not None:
            checkpoint = _resolve_checkpoint(config, name)
        with checkpoint_access(checkpoint):
            if dry_run:
                _engine, plan = _plan_restore(config, checkpoint)
                if as_json:
                    data.emit_json(shown_times({
                        'ok': True, 'action': 'preview',
                        'approved': False, 'checkpoint': str(plan.path), 'checkpoint_id': plan.checkpoint_id,
                        'manifest_digest': plan.manifest_digest, 'captured_at': plan.created_at,
                        'destination_home': str(plan.destination_home),
                        'contains': {'canonical_meta': plan.meta_included, 'canonical_stores': plan.project_count,
                                     'records': plan.record_count, 'key_envelopes': plan.key_envelope_count},
                        'damaged_live_stores': [{'path': store.path, 'reason': store.reason,
                                                 'erasure_floor_unknown': store.erasure_floor_unknown}
                                                for store in plan.damaged_live_stores],
                        # Unconditional only while every store discloses its erasure floor.
                        'permanent_erasure_preserved': not _erasure_floor_unknown(plan),
                        'index_rebuild_required': True,
                    }, (('captured_at',),), calendar()))
                else:
                    with term.lifecycle(f'Previewing restore from {checkpoint}', stream=sys.stdout) as flow:
                        term.review(*_restore_review(plan), stream=sys.stdout)
                        flow.finish('complete', title='Preview only', detail=_UNCHANGED)
                return exit_codes.OK
            return _restore_approved_checkpoint(config, checkpoint, as_json=as_json, assume_yes=assume_yes)
    except (BackupRestoreError, CheckpointError, OSError) as exc:
        if lock_fault(exc) is not None:
            raise  # A lock fault is the operator's to repair; the command boundary reports it.
        if as_json:
            outcome = RestoreOutcome(False, checkpoint, shown_error(exc, machine=True),
                                     recovery_command='daecore status')
            data.emit_json(outcome.to_dict())
        else:
            term.step('fail', 'Checkpoint unavailable', detail=shown_error(exc), stream=sys.stderr)
        return exit_codes.FAILED


def _restore_approved_checkpoint(config, checkpoint, *, as_json: bool, assume_yes: bool) -> int:
    from daecore.approval import approve_binary, ask, close_unapproved

    if as_json:
        try:
            engine, plan = _plan_restore(config, checkpoint)
        except (BackupRestoreError, CheckpointError, OSError) as exc:
            outcome = RestoreOutcome(
                False,
                checkpoint,
                shown_error(exc, machine=True),
                recovery_command='daecore status',
            )
        else:
            outcome = _run_restore(config, engine, plan, machine=True)
        data.emit_json(outcome.to_dict())
        return exit_codes.OK if outcome.ok else exit_codes.FAILED

    with term.lifecycle(f'Restoring from {checkpoint}', stream=sys.stdout,
                        verdicts={'failed': _UNFINISHED}) as flow:
        flow.stage('resolved', 'Reading the checkpoint', detail=str(checkpoint))
        try:
            engine, plan = _plan_restore(config, checkpoint)
            review = _restore_review(plan)
        except (BackupRestoreError, CheckpointError, OSError) as exc:
            # Inside the flow, its failure is one of its rows.
            term.step('fail', 'Checkpoint unreadable', detail=shown_error(exc), stream=sys.stdout)
            flow.finish('failed', detail=_UNCHANGED)
            return exit_codes.FAILED
        term.review(*review, stream=sys.stdout)

        decision = ask(flow, lambda: approve_binary(
            prompt=("Replace this installation's memory and settings with the checkpoint from "
                    f'{term.format_when(plan.created_at)}?'),
            assume_yes=assume_yes,
            dry_run=False,
            stream=sys.stdout,
        ), step='Approve restore', stream=sys.stdout)
        if not decision.approved:
            close_unapproved(flow, decision, title=_UNFINISHED, unchanged=_UNCHANGED)
            return exit_codes.FAILED

        flow.stage('apply', 'Restoring memory and settings', detail='if a step fails, the current memory is put back')
        with term.task('Replacing memory and settings', stream=sys.stdout) as task:
            outcome = _run_restore(config, engine, plan, machine=False)
            # A failure is told once, on this row, with its fix.
            task.stop('ok' if outcome.ok else 'fail', detail='checked and applied' if outcome.ok else outcome.detail,
                      fix=None if outcome.ok else outcome.recovery_command or 'daecore doctor')
        if not outcome.ok:
            flow.finish('failed', detail='the restore was rolled back or refused')
            return exit_codes.FAILED

        if outcome.erasure_refused_count:
            term.step('info', f'{term.count(outcome.erasure_refused_count, "memory record")} left out',
                      detail='they were permanently erased, so they stay erased', persistent=True,
                      stream=sys.stdout)
        if outcome.kept_aside:
            term.step('info', 'Damaged store kept aside', detail='delete it once you no longer need it',
                      path=str(outcome.kept_aside), persistent=True, stream=sys.stdout)
        index = (f"search index rebuilt with {term.count(outcome.index_chunk_count, 'passage')}"
                 if outcome.index_rebuilt else 'search index not rebuilt')
        flow.finish('complete', title='Memory restored',
                    detail=f'{_held(outcome.record_count, outcome.meta_restored)}; {index}')
        return exit_codes.OK


_UNCHANGED = 'nothing was replaced'
_UNFINISHED = 'Restore did not finish'
