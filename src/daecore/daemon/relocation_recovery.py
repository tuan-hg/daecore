"""Restore the original home while retaining target copies until users exit."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from daecore import file_probe, home_activation
from daecore.daemon.relocation_copy import (
    protected_payload_sha256,
    reactivate_source,
    read_source_backup,
    record_rollback_target,
    relocation_record_path,
    relocation_work_home,
    require_source_backup,
    target_is_redundant,
)
from daecore.daemon.relocation_state import (
    RELOCATION_MARKER_NAME,
    payload_tree_sha256,
    publish_relocation_marker,
    relocation_staging_path,
)
from daecore.operations.recovery_contracts import OperationRecoveryError, OperationRecoveryPlan
from daecore.work import WorkArea, WorkResult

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


def _target_state(source: Path, record: dict) -> dict:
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
    return hashlib.sha256(json.dumps(
        {'backup_hash': record['backup_hash'], 'target': state},
        sort_keys=True, separators=(',', ':'), ensure_ascii=True,
    ).encode('ascii')).hexdigest()


class _HomeRelocationRecoveryAdapter:
    @staticmethod
    def completion_work_home() -> Path:
        return relocation_work_home()

    @staticmethod
    def release_verified_work(home: Path, completion):
        path = relocation_record_path(completion.operation_journal_id)
        if (not file_probe.path_exists(path, follow_symlinks=False)
                and completion.selected_identity_sha256 == completion.frozen_identity_sha256
                and not completion.recovery_lineage):
            return ()
        # The current retention policy preserves relocation preimages. The
        # completion proof is durable and separate from later live-home data.
        return (WorkResult(path, 'retained', 'relocation recovery copies remain retained'),)

    @staticmethod
    def requires_journal_recovery(
        request, *, selected_identity_sha256: str | None,
        recovery_started_fenced: bool, journal_recovery_started: bool,
    ) -> bool:
        if request.manifest_phase == 'fenced':
            return False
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
        root = Path(record['source']) if record is not None else home()
        # The source is never renamed or removed before completion. Binding
        # it first keeps recovery diagnostics out of the retained target.
        if record is not None and record['activation'] is not None:
            activation = home_activation.activation_plan_from_payload(record['activation'], target=Path(record['target']))
            home_activation.bind_process_home(activation, restore=True, source=root)
        else:
            os.environ['DAECORE_HOME'] = str(root)
        return SimpleNamespace(repo_root=root, memory_root=root / 'memory', index_path=root / 'index.db')

    @staticmethod
    def inspect(config, request):
        if request.operation_type != OPERATION_TYPE or request.journal_kind != JOURNAL_KIND:
            raise OperationRecoveryError('home relocation recovery lineage is unsupported')
        source = Path(config.repo_root)
        try:
            from daecore.daemon.maintenance.identity import capture_installation_identity
            from daecore.daemon.maintenance.verification import installation_identity_sha256
            from daecore.daemon.runtime import require_relocation_execution

            record = require_source_backup(source, journal_id=request.journal_id)
            state = _target_state(source, record)
            require_relocation_execution(source, Path(record['target']), record['runtime_fingerprint'])
            current = capture_installation_identity(config)
            original = replace(current, runtime_fingerprint=record['runtime_fingerprint'])
            if installation_identity_sha256(original) != request.frozen_identity_sha256:
                raise OperationRecoveryError('the unchanged source does not match its frozen installation identity')
        except (OSError, RuntimeError, ValueError) as exc:
            raise OperationRecoveryError(f'relocation source preimage cannot be proved: {exc}') from exc
        return OperationRecoveryPlan(
            request=request, disposition='roll_back', resume_phase='rollback',
            expected_identity_sha256=installation_identity_sha256(current),
            artifact_sha256=_evidence(record, state),
            reason='restore the unchanged source and activation; keep target files inert until their final users exit',
            runtime_copy_fingerprint=(current.runtime_fingerprint
                                      if current.runtime_fingerprint != record['runtime_fingerprint'] else None),
        )

    @staticmethod
    def apply(config, plan, *, operation_context, recovery_fence=None) -> None:
        from daecore.operations.contract import Authority, Effect

        if operation_context.descriptor.operation_type != OPERATION_TYPE:
            raise OperationRecoveryError('relocation recovery belongs to another operation')
        source = Path(config.repo_root)
        try:
            operation_context.require(Authority.CONFIGURATION, Effect.REPLACE)
            operation_context.require(Authority.RECOVERY_ARTIFACT, Effect.MUTATE)
            record = require_source_backup(source, journal_id=plan.request.journal_id)
            state = _target_state(source, record)
            if _evidence(record, state) != plan.artifact_sha256:
                raise OperationRecoveryError('relocation recovery evidence changed after adjudication')
            os.environ['DAECORE_HOME'] = str(source)
            activation = record['activation']
            if activation is not None:
                operation_context.require(Authority.HOST_INTEGRATION, Effect.MUTATE)
                home_activation.restore_activation(home_activation.activation_plan_from_payload(
                    activation, target=Path(record['target'])))
            elif home_activation.read_activation() == record['target']:
                raise OperationRecoveryError('relocation lacks its original home activation evidence')
            if state['disposition'] in {'redundant', 'preserved'}:
                path = Path(state['path'])
                marker = path / RELOCATION_MARKER_NAME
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
            reactivate_source(source, journal_id=plan.request.journal_id)
            from daecore.storage.database import invalidate_path

            invalidate_path(source)
            if state['path'] is not None:
                invalidate_path(Path(state['path']))
        except (OSError, RuntimeError, ValueError) as exc:
            raise OperationRecoveryError(f'home relocation rollback could not be applied: {exc}') from exc

    @staticmethod
    def finalize(config, plan, *, operation_context) -> None:
        source = Path(config.repo_root)
        try:
            record = require_source_backup(source, journal_id=plan.request.journal_id)
            state = _target_state(source, record)
            if _evidence(record, state) != plan.artifact_sha256:
                raise OperationRecoveryError('relocation recovery evidence changed before finalization')
            if state['disposition'] in {'redundant', 'preserved'} and not file_probe.path_exists(
                Path(state['path']) / RELOCATION_MARKER_NAME, follow_symlinks=False,
            ):
                raise OperationRecoveryError('the retained relocation target is not inert')
            record_rollback_target(source, journal_id=plan.request.journal_id, target=state)
        except (OSError, RuntimeError, ValueError) as exc:
            raise OperationRecoveryError(f'home relocation rollback could not be finalized: {exc}') from exc


HOME_RELOCATION_RECOVERY_ADAPTER = _HomeRelocationRecoveryAdapter()
