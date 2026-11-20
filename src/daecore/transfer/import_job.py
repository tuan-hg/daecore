"""Encrypted, installation-local staging and verified publication records."""
from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Iterator
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daecore import file_probe
from daecore.operation_files import WorkArea, WorkError, WorkGroup
from daecore.paths import (
    IMPORT_WORK_KIND,
    import_job_directory,
    import_state_path,
)
from daecore.relay_support.protocol import is_lower_hex
from daecore.transfer.contracts import TransferRefusal, canonical_json
from daecore.transfer.export_file import ExportFileReader
from daecore.transfer.export_payload import ExportManifest, read_export_payload
from daecore.transfer.members import MemberValidator
from daecore.transfer.receipt import publication_identity_sha256

IMPORT_JOB_SCHEMA_VERSION = 3


def _refuse_binding():
    return TransferRefusal('import_binding_invalid', 'the saved work belongs to a different export or publication')


def _operation_reference(operation_id, journal_id):
    if not all(is_lower_hex(value, 32) for value in (operation_id, journal_id)):
        raise _refuse_binding()
    return f'{operation_id}/{journal_id}'


@contextmanager
def import_owner(home: Path) -> Iterator[WorkArea]:
    from daecore._exclusive_lock import LockHeldError, acquire_exclusive

    with ExitStack() as held:
        try:
            held.enter_context(acquire_exclusive(home / 'imports' / '.import.lock'))
        except LockHeldError as exc:
            raise TransferRefusal('destination_busy', 'another import is active on this device') from exc
        yield WorkArea(home)


def has_retained_job(area: WorkArea, *, operation_id: str, journal_id: str) -> bool:
    """Whether this publication still owns an encrypted job."""
    reference = _operation_reference(operation_id, journal_id)
    return reference in area.retained_references(IMPORT_WORK_KIND, deadline=time.monotonic() + 5)


@dataclass(frozen=True)
class VerifiedPublication:
    operation_id: str
    journal_id: str
    identity_sha256: str
    result: dict[str, Any]
    journal_sha256: str
    scopes: tuple[str, ...] = ()

    def evidence(self) -> dict:
        """The same historical commitment for both normal and recovered reopen."""
        return {'operation': self.operation_id, 'journal': self.journal_id,
                'journal_sha256': self.journal_sha256, 'result': self.result}


class ImportJob:
    """One leased job. Only its writer can seal a publication or release its work."""

    def __init__(
        self, db: Any, manifest: ExportManifest, digest: str, group: WorkGroup | None,
        *, validation: MemberValidator | None = None,
    ) -> None:
        self._db = db
        self.manifest = manifest
        self.manifest_digest = digest
        self._group = group
        self.validation = validation

    @classmethod
    @contextmanager
    def stage(cls, area: WorkArea, key: bytes, reader: ExportFileReader, *, check_space=None) -> Iterator[ImportJob]:
        """Own this installation's import through validation, approval and publication."""
        from daecore._exclusive_lock import LockHeldError
        from daecore.storage.database import open_encrypted_db
        from daecore.transfer.completion import check_result_binding

        with ExitStack() as resources:
            staged = None
            resumed = None

            @contextmanager
            def transaction(manifest, header):
                nonlocal staged, resumed
                payload = import_job_directory(area.home, manifest.export_id)
                digest = hashlib.sha256(header).hexdigest()
                if file_probe.path_exists(payload.parent) and area.retention(payload.parent) != 'ready':
                    from daecore.daemon.maintenance.completion import (
                        open_completed_work,
                        release_completed_work,
                    )
                    from daecore.transfer.completion import rollback_completed

                    with ExitStack() as proof, ExitStack() as retained:
                        prior = retained.enter_context(cls._open(area, key, manifest.export_id, digest, read_only=False))
                        sealed = prior.verified_publication()
                        operation, journal = prior.publication_binding()
                        try:
                            group, completion = proof.enter_context(open_completed_work(
                                area.home, operation_id=operation, journal_id=journal,
                            ))
                        except (OSError, WorkError, LockHeldError) as exc:
                            raise TransferRefusal('completion_missing', 'the import has no completed maintenance proof') from exc
                        if sealed is not None:
                            check_result_binding(area.home, manifest.export_id, digest, sealed=True)
                            proof.close()
                            resources.enter_context(retained.pop_all())
                            resumed = prior
                            yield payload, lambda line: None
                            return
                        if not rollback_completed(completion):
                            raise TransferRefusal('import_job_pending', 'the unfinished import needs recovery')
                        prior.release(operation_id=operation, journal_id=journal)
                        retained.close()
                        outcomes = release_completed_work(area.home, group)
                        if any(item.status not in {'absent', 'removed'} for item in outcomes):
                            raise TransferRefusal('import_job_pending', 'the previous rollback is still being released')
                previous_result = check_result_binding(area.home, manifest.export_id, digest)
                if previous_result is not None:
                    from daecore.daemon.maintenance.completion import (
                        collect_completed_operation_work,
                    )

                    collect_completed_operation_work(area.home)
                if file_probe.path_exists(payload.parent):
                    prior = area.collect_released(payload.parent, reference=digest)
                    if prior.status not in {'absent', 'removed'}:
                        raise TransferRefusal('import_job_pending', 'the existing import still needs its owner')
                if check_space is not None:
                    check_space(manifest)
                group = resources.enter_context(area.allocate(
                    IMPORT_WORK_KIND, work_id=manifest.export_id, reference=digest,
                    reason='unpublished export file staging',
                ))
                payload.mkdir(mode=0o700)
                db = resources.enter_context(closing(open_encrypted_db(payload / 'state.enc', key, durability='full')))
                with db:
                    db.execute('BEGIN')
                    db.execute(f'PRAGMA user_version={IMPORT_JOB_SCHEMA_VERSION}')
                    db.execute('CREATE TABLE job (id INTEGER PRIMARY KEY CHECK(id=1), manifest BLOB NOT NULL,'
                               ' digest TEXT NOT NULL, phase TEXT NOT NULL, operation_id TEXT, journal_id TEXT,'
                               ' identity_sha256 TEXT, result BLOB, journal_sha256 TEXT, scopes BLOB)')
                    db.execute('CREATE TABLE members (line BLOB NOT NULL)')
                    db.execute("INSERT INTO job(id, manifest, digest, phase) VALUES (1, ?, ?, 'validated')",
                               (header, digest))
                    with closing(db.cursor()) as cursor:
                        yield payload, lambda line: cursor.execute('INSERT INTO members VALUES (?)', (line,))
                staged = db, digest, group

            manifest, validation = read_export_payload(reader, stage=transaction)
            if resumed is not None:
                yield resumed
                return
            if staged is None:
                raise RuntimeError('validated export staging did not commit')
            db, digest, group = staged
            yield cls(db, manifest, digest, group, validation=validation)

    @classmethod
    @contextmanager
    def open(cls, home: Path, key: bytes, *, export_id: str, manifest_digest: str, read_only: bool = True,
             publication: tuple[str, str] | None = None) -> Iterator[ImportJob]:
        """Join a reader lease or acquire the exclusive owner for terminal cleanup."""
        with ExitStack() as resources:
            area = WorkArea(home) if read_only else resources.enter_context(import_owner(home))
            with cls._open(area, key, export_id, manifest_digest, read_only=read_only, publication=publication) as job:
                yield job

    @classmethod
    @contextmanager
    def _open(cls, area, key, export_id, manifest_digest, *, read_only, publication=None):
        from daecore.storage.database import open_encrypted_db

        payload = import_job_directory(area.home, export_id)
        with ExitStack() as resources:
            group = None
            reference = _operation_reference(*publication) if publication is not None else None
            if read_only:
                resources.enter_context(area.read_payload(payload.parent, reference=reference))
            else:
                group = resources.enter_context(area.open(payload.parent))
                if reference is not None and group.reference != reference:
                    raise _refuse_binding()
            target = import_state_path(payload)
            # Terminal cleanup changes only work retention. Even the exclusive
            # owner can inspect and release a job with a read-only database.
            db = resources.enter_context(closing(open_encrypted_db(target, key, mode='recovery-ro')))
            if db.execute('PRAGMA user_version').fetchone()[0] != IMPORT_JOB_SCHEMA_VERSION:
                raise TransferRefusal('import_job_version_unsupported', 'the saved import version is unsupported')
            row = db.execute('SELECT manifest, digest FROM job WHERE id=1').fetchone()
            if row is None or row[1] != manifest_digest or hashlib.sha256(row[0]).hexdigest() != manifest_digest:
                raise _refuse_binding()
            manifest = ExportManifest.from_line(row[0])
            if manifest.export_id != export_id:
                raise _refuse_binding()
            yield cls(db, manifest, manifest_digest, group)

    def publication_binding(self) -> tuple[str, str]:
        """Identify the journal retaining the job, including a death just before its seal."""
        if self._group is None or not isinstance(self._group.reference, str):
            raise _refuse_binding()
        operation, _, journal = self._group.reference.partition('/')
        _operation_reference(operation, journal)
        return operation, journal

    def member_lines(self) -> Iterator[bytes]:
        for (line,) in self._db.execute('SELECT line FROM members ORDER BY rowid'):
            yield line

    @property
    def phase(self) -> str:
        return self._db.execute('SELECT phase FROM job WHERE id=1').fetchone()[0]

    def _identity(self, result):
        if (not isinstance(result, dict)
                or set(result) != {'export_id', 'manifest_digest', 'verified', 'publication_identity',
                                   'index_chunk_count', 'erasure_withheld', 'already_here', 'skipped_records', 'removed_links'}
                or result['export_id'] != self.manifest.export_id or result['manifest_digest'] != self.manifest_digest
                or result['verified'] is not True
                or any(type(result[k]) is not int or result[k] < 0 for k in (
                    'index_chunk_count', 'erasure_withheld', 'already_here', 'skipped_records', 'removed_links'))):
            raise _refuse_binding()
        return publication_identity_sha256(result['publication_identity'])

    def _checked_scopes(self, scopes, identity):
        from daecore.transfer.receipt import identity_sha256

        if (not isinstance(scopes, (list, tuple)) or any(not isinstance(key, str) for key in scopes)
                or list(scopes) != sorted(set(scopes)) or not set(scopes) <= {p.original_id for p in self.manifest.projects}
                or identity_sha256(scopes) != identity['project_scopes_sha256']):
            raise _refuse_binding()
        return tuple(scopes)

    def verified_publication(self) -> VerifiedPublication | None:

        phase, operation, journal, digest, result, journal_digest, scopes = self._db.execute(
            'SELECT phase, operation_id, journal_id, identity_sha256, result, journal_sha256, scopes FROM job WHERE id=1'
        ).fetchone()
        if phase == 'validated' and all(value is None for value in (operation, journal, digest, result, journal_digest, scopes)):
            return None
        _operation_reference(operation, journal)
        if phase != 'verified' or not is_lower_hex(journal_digest, 64):
            raise _refuse_binding()
        document = json.loads(result)
        if self._identity(document) != digest:
            raise _refuse_binding()
        selected = self._checked_scopes(json.loads(scopes), document['publication_identity'])
        return VerifiedPublication(operation, journal, digest, document, journal_digest, selected)

    def bind_publication(self, *, operation_id: str, journal_id: str) -> None:
        """Keep the job readable until maintenance proves rollback or sealed completion."""
        reference = _operation_reference(operation_id, journal_id)
        if self._group is None or self.phase != 'validated' or self._group.reference != self.manifest_digest:
            raise _refuse_binding()
        self._group.retain('retained', reason='import awaits maintenance completion', reference=reference)

    def record_verified(self, *, operation_id: str, journal_id: str, journal_sha256: str,
                        result: dict[str, Any], scopes=()) -> VerifiedPublication:
        """Seal fresh-verifier evidence for the exact operation before it reopens."""
        reference = _operation_reference(operation_id, journal_id)
        digest = self._identity(result)
        scopes = self._checked_scopes(scopes, result['publication_identity'])
        if (not is_lower_hex(journal_sha256, 64) or self._group is None or self.phase != 'validated'
                or self._group.reference != reference):
            raise _refuse_binding()
        with self._db:
            self._db.execute("UPDATE job SET phase='verified', operation_id=?, journal_id=?,"
                             ' identity_sha256=?, result=?, journal_sha256=?, scopes=? WHERE id=1',
                             (operation_id, journal_id, digest, canonical_json(result), journal_sha256, canonical_json(scopes)))
        return VerifiedPublication(operation_id, journal_id, digest, result, journal_sha256, tuple(scopes))

    def release(self, *, operation_id: str, journal_id: str) -> None:
        """Release after the completion owner proves reopen or rollback for this pair."""
        reference = _operation_reference(operation_id, journal_id)
        if self._group is None or self._group.reference != reference:
            raise _refuse_binding()
        sealed = self.verified_publication()
        if sealed is not None and (sealed.operation_id, sealed.journal_id) != (operation_id, journal_id):
            raise _refuse_binding()
        self._group.retain('ready', reason='maintenance completion released its input', reference=self.manifest_digest)
