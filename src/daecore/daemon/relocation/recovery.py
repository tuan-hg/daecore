"""Finish an interrupted home move: forward once its new location is recorded, back before that.

The location record is the commit point. It is written only after the target verified, so a
move that recorded the target is completed there, and one that never did is undone: its source
was never marked or changed, and only the unpublished copy has to be set aside.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from daecore import file_probe, home_pointer
from daecore.daemon.relocation.copy import (
    mark_source_moved,
    protected_payload_sha256,
    read_source_backup,
    record_relocation_phase,
    record_rollback_target,
    relocation_record_path,
    relocation_work_home,
    require_source_backup,
    target_is_redundant,
)
from daecore.daemon.relocation.state import (
    payload_tree_sha256,
    publish_relocation_marker,
    read_final_receipt,
    relocation_paths_equal,
    relocation_staging_path,
)
from daecore.operation_files.work_area import WorkArea
from daecore.operations.recovery_contracts import OperationRecoveryError, OperationRecoveryPlan
from daecore.relay_support.startup_files import SET_ASIDE_MARKER_NAME

JOURNAL_KIND = 'home-relocation-v2'
OPERATION_TYPE = 'daecore.cli.store.relocate.apply'


def _record_for_journal(journal_id: str) -> dict | None:
    area = WorkArea(relocation_work_home())
    path = relocation_record_path(journal_id)
    try:
        if not file_probe.path_exists(path, follow_symlinks=False):
            return None
        with area.open(path, timeout=0) as group:
            source = Path(group.reference)
        record = read_source_backup(source, journal_id=journal_id)
        if record is None:
            raise OperationRecoveryError('relocation has no exact source-preimage record')
        return record
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise OperationRecoveryError(f'relocation recovery evidence is unavailable: {exc}') from exc


def location_committed(record: dict) -> bool:
    """Whether this move wrote the location record: it names the target under this move's journal id."""
    try:
        moved = home_pointer.moved_by(record['journal_id'])
    except (OSError, ValueError) as exc:
        raise OperationRecoveryError(f"the record of Daecore's location cannot be read: {exc}") from exc
    return moved is not None and relocation_paths_equal(moved, record['target'])


def _target_state(source: Path, record: dict) -> dict:
    """What sits where the unpublished copy was made.

    The directory this move created is redundant only while it holds nothing but its source's
    files and the recorded replacements; anything else there is kept for review. A different
    directory at that path is not ours.
    """
    target = Path(record['target'])
    present = [path for path in (relocation_staging_path(target), target)
               if file_probe.path_exists(path, follow_symlinks=False)]
    if len(present) > 1:
        raise OperationRecoveryError('relocation has multiple target-side copies; preserve both for review')
    if not present:
        return {'path': None, 'identity': None, 'sha256': None, 'disposition': 'absent'}
    path = present[0]
    info = path.lstat()
    identity = [info.st_dev, info.st_ino]
    owned = (identity == record['target_identity'] and file_probe.path_is_dir(path)
             and not file_probe.path_is_symlink(path) and not file_probe.path_is_junction(path))
    if not owned:
        return {'path': str(path), 'identity': identity, 'sha256': None, 'disposition': 'foreign'}
    try:
        digest = protected_payload_sha256(path, model_home_relative=record['model_home_relative'])
        redundant = target_is_redundant(source, path, journal_id=record['journal_id'])
    except (OSError, RuntimeError):
        digest, redundant = None, False
    return {'path': str(path), 'identity': identity, 'sha256': digest,
            'disposition': 'redundant' if redundant else 'preserved'}


def _evidence(record: dict, state: dict) -> str:
    # Only what no recovery step rewrites: the record's own seal changes with its phase.
    return hashlib.sha256(json.dumps(
        {'journal_id': record['journal_id'], 'source': record['source'], 'target': record['target'],
         'source_identity': record['source_identity'], 'target_identity': record['target_identity'],
         'state': state},
        sort_keys=True, separators=(',', ':'), ensure_ascii=True,
    ).encode('ascii')).hexdigest()


def _require_recorded_target(record: dict) -> Path:
    """The moved home the location record names, proved to be the directory this move published.

    A renamed home is the source folder itself, which its directory identity proves; a copy
    also carries the receipt the move sealed into it.
    """
    target = Path(record['target'])
    info = target.lstat()
    if (not file_probe.path_is_dir(target) or file_probe.path_is_symlink(target) or file_probe.path_is_junction(target)
            or [info.st_dev, info.st_ino] != record['target_identity']):
        raise OperationRecoveryError('the recorded home is not the directory this relocation published')
    if record['method'] == 'rename':
        return target
    receipt = read_final_receipt(target)
    if receipt is None or receipt.journal_id != record['journal_id']:
        raise OperationRecoveryError('the recorded home carries no receipt for this relocation')
    return target


class _HomeRelocationRecoveryAdapter:
    @staticmethod
    def completion_work_home() -> Path:
        return relocation_work_home()

    @staticmethod
    def release_verified_work(home: Path, completion):
        from daecore.daemon.relocation.retirement import release_relocation_copy

        return release_relocation_copy(completion)

    @staticmethod
    def requires_journal_recovery(
        request, *, selected_identity_sha256: str | None,
        recovery_started_fenced: bool, journal_recovery_started: bool,
    ) -> bool:
        if request.manifest_phase == 'fenced':
            return False
        record = _record_for_journal(request.journal_id)
        if record is not None and location_committed(record):
            # The move is committed: only its journal knows the old copy still has to be marked.
            return True
        cancelled = (
            request.manifest_phase in {'verifying', 'reopening', 'recovery_required'}
            and (
                selected_identity_sha256 == request.frozen_identity_sha256
                or (selected_identity_sha256 is None and recovery_started_fenced)
            )
            and not journal_recovery_started
        )
        return not cancelled

    @staticmethod
    def recovery_config(journal_id: str):
        from daecore.paths import home

        record = _record_for_journal(journal_id)
        if record is None:
            root = home()
        else:
            root = Path(record['target'] if location_committed(record) else record['source'])
        # Bind this process to the home recovery will reopen, so its diagnostics never land in
        # the copy that is being set aside or marked as moved.
        os.environ['DAECORE_HOME'] = str(root)
        return SimpleNamespace(repo_root=root, memory_root=root / 'memory', index_path=root / 'index.db')

    @staticmethod
    def inspect(config, request):
        if request.operation_type != OPERATION_TYPE or request.journal_kind != JOURNAL_KIND:
            raise OperationRecoveryError('home relocation recovery lineage is unsupported')
        record = _record_for_journal(request.journal_id)
        if record is None:
            raise OperationRecoveryError('relocation has no exact source-preimage record')
        try:
            if location_committed(record):
                _require_recorded_target(record)
                return OperationRecoveryPlan(
                    request=request, disposition='roll_forward', resume_phase='cutover',
                    expected_identity_sha256=None,
                    artifact_sha256=_evidence(record, {'disposition': 'committed'}),
                    reason='the recorded location names the moved home; finish the move there and mark the old copy',
                    verification_mode='post_commit_reobservation',
                )
            from daecore.daemon.maintenance.identity import capture_installation_identity
            from daecore.daemon.maintenance.verification import installation_identity_sha256
            from daecore.daemon.runtime import require_relocation_execution

            source = Path(config.repo_root)
            record = require_source_backup(source, journal_id=request.journal_id)
            state = _target_state(source, record)
            require_relocation_execution(source, Path(record['target']), record['runtime_fingerprint'])
            current = capture_installation_identity(config)
            original = replace(current, runtime_fingerprint=record['runtime_fingerprint'])
            if installation_identity_sha256(original) != request.frozen_identity_sha256:
                raise OperationRecoveryError('the unchanged source does not match its frozen installation identity')
        except (OSError, RuntimeError, ValueError) as exc:
            raise OperationRecoveryError(f'relocation recovery cannot be proved: {exc}') from exc
        return OperationRecoveryPlan(
            request=request, disposition='roll_back', resume_phase='rollback',
            expected_identity_sha256=installation_identity_sha256(current),
            artifact_sha256=_evidence(record, state),
            reason='the new location was never recorded; keep the source as the home and set the copy aside',
            runtime_copy_fingerprint=(current.runtime_fingerprint
                                      if current.runtime_fingerprint != record['runtime_fingerprint'] else None),
        )

    @staticmethod
    def apply(config, plan, *, operation_context, recovery_fence=None) -> None:
        from daecore.operations.contract import Authority, Effect
        from daecore.storage.database import invalidate_path

        if operation_context.descriptor.operation_type != OPERATION_TYPE:
            raise OperationRecoveryError('relocation recovery belongs to another operation')
        record = _record_for_journal(plan.request.journal_id)
        if record is None:
            raise OperationRecoveryError('relocation has no exact source-preimage record')
        source = Path(record['source'])
        try:
            operation_context.require(Authority.RECOVERY_ARTIFACT, Effect.MUTATE)
            if plan.disposition == 'roll_forward':
                if _evidence(record, {'disposition': 'committed'}) != plan.artifact_sha256:
                    raise OperationRecoveryError('relocation recovery evidence changed after adjudication')
                target = _require_recorded_target(record)
                finish_committed_move(source, journal_id=plan.request.journal_id)
                invalidate_path(target)
                return
            record = require_source_backup(source, journal_id=plan.request.journal_id)
            state = _target_state(source, record)
            if _evidence(record, state) != plan.artifact_sha256:
                raise OperationRecoveryError('relocation recovery evidence changed after adjudication')
            if state['disposition'] in {'redundant', 'preserved'}:
                path = Path(state['path'])
                marker = path / SET_ASIDE_MARKER_NAME
                # Marker presence is already the storage owner's fail-closed
                # inert signal, including unreadable or corrupted metadata.
                if not file_probe.path_exists(marker, follow_symlinks=False):
                    try:
                        digest = payload_tree_sha256(path)
                    except (OSError, RuntimeError):
                        digest = None
                    publish_relocation_marker(
                        path, source=source, target=Path(record['target']), journal_id=plan.request.journal_id,
                        state='preserved', payload_sha256=digest, reason='relocate-residual',
                    )
            invalidate_path(source)
            if state['path'] is not None:
                invalidate_path(Path(state['path']))
        except (OSError, RuntimeError, ValueError) as exc:
            raise OperationRecoveryError(f'home relocation recovery could not be applied: {exc}') from exc

    @staticmethod
    def verify(config, plan):
        """Re-observe a move finished forward: the home recovery reopens is the recorded, published target."""
        from daecore.daemon.maintenance.identity import capture_installation_identity
        from daecore.daemon.maintenance.verification import installation_identity_sha256
        from daecore.operations.recovery_contracts import (
            OperationRecoveryVerification,
            operation_evidence_sha256,
        )

        record = _record_for_journal(plan.request.journal_id)
        if record is None or not location_committed(record):
            raise OperationRecoveryError('the moved home is no longer the recorded location')
        try:
            target = _require_recorded_target(record)
        except OSError as exc:
            raise OperationRecoveryError(f'the recorded home cannot be read: {exc}') from exc
        if not relocation_paths_equal(target, Path(config.repo_root)):
            raise OperationRecoveryError('recovery is not bound to the recorded home')
        identity = installation_identity_sha256(capture_installation_identity(config))
        return OperationRecoveryVerification(identity, operation_evidence_sha256({
            'relocation': record['journal_id'], 'outcome': 'home-relocated', 'identity': identity,
        }))

    @staticmethod
    def finalize(config, plan, *, operation_context) -> None:
        if plan.disposition == 'roll_forward':
            return  # Applying it already marked the old copy and set the record's phase.
        source = Path(config.repo_root)
        try:
            record = require_source_backup(source, journal_id=plan.request.journal_id)
            state = _target_state(source, record)
            if _evidence(record, state) != plan.artifact_sha256:
                raise OperationRecoveryError('relocation recovery evidence changed before finalization')
            if state['disposition'] in {'redundant', 'preserved'} and not file_probe.path_exists(
                Path(state['path']) / SET_ASIDE_MARKER_NAME, follow_symlinks=False,
            ):
                raise OperationRecoveryError('the retained relocation target is not inert')
            record_rollback_target(source, journal_id=plan.request.journal_id, target=state)
            discard_rename_note(plan.request.journal_id)
        except (OSError, RuntimeError, ValueError) as exc:
            raise OperationRecoveryError(f'home relocation rollback could not be finalized: {exc}') from exc


def discard_rename_note(journal_id: str) -> None:
    """Remove what this move left for the launcher, once the move is finished or undone.

    The note goes only while it names this move; one that cannot be read is kept for review.
    """
    from daecore.relay_support.home_rename import (
        read_rename_note,
        rename_note_path,
        staged_pointer_path,
    )

    staged_pointer_path(journal_id).unlink(missing_ok=True)
    try:
        note = read_rename_note()
    except ValueError:
        return
    if note is not None and note['journal'] == journal_id:
        rename_note_path().unlink(missing_ok=True)


def finish_committed_move(source: Path, *, journal_id: str) -> None:
    """What remains once the location record names the target, then say so in the record.

    A copy marks the old folder it left. A rename leaves no old folder; it writes the
    replacements its record holds into the renamed home. The move itself runs this, and
    recovery runs it again for a move that stopped before it finished; every step is safe to
    repeat.
    """
    from daecore.daemon.relocation.copy import (
        apply_rename_rewrites,
        read_relocation_record,
        record_renamed_phase,
    )

    record = read_relocation_record(journal_id)
    if record is not None and record['method'] == 'rename':
        apply_rename_rewrites(journal_id)
        record_renamed_phase(journal_id, 'activated')
        discard_rename_note(journal_id)
        return
    mark_source_moved(source, journal_id=journal_id)
    record_relocation_phase(source, journal_id=journal_id, phase='activated')


HOME_RELOCATION_RECOVERY_ADAPTER = _HomeRelocationRecoveryAdapter()
