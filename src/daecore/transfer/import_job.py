"""Encrypted, installation-local staging and verified publication records."""
from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daecore import file_probe
from daecore.operation_files.work_area import WorkArea
from daecore.operation_files.work_group import WorkGroup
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
from daecore.transfer.receipt import result_identity_sha256

IMPORT_JOB_SCHEMA_VERSION = 3
_CREATE_JOB = ('CREATE TABLE job (id INTEGER PRIMARY KEY CHECK(id=1), manifest BLOB NOT NULL,'
               ' digest TEXT NOT NULL, phase TEXT NOT NULL, operation_id TEXT, journal_id TEXT,'
               ' identity_sha256 TEXT, result BLOB, journal_sha256 TEXT, scopes BLOB)')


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

    # What checking the export file found. Only the import that read the file has it.
    validation: MemberValidator | None = None

    def __init__(self, db: Any, manifest: ExportManifest, digest: str, group: WorkGroup | None) -> None:
        self._db = db
        self.manifest = manifest
        self.manifest_digest = digest
        self._group = group

    @classmethod
    @contextmanager
    def stage(cls, area: WorkArea, key: bytes, reader: ExportFileReader, *, check_space=None) -> Iterator[ImportJob]:
        """Own this installation's import through validation, approval and publication."""
        with ExitStack() as resources:
            intake = _Intake(area, key, resources, check_space)
            _manifest, validation = read_export_payload(reader, stage=intake.transaction)
            yield intake.finished(validation)

    @classmethod
    @contextmanager
    def open(cls, home: Path, key: bytes, *, export_id: str, manifest_digest: str, read_only: bool = True,
             publication: tuple[str, str] | None = None) -> Iterator[ImportJob]:
        """Join a reader lease or acquire the exclusive owner for terminal cleanup."""
        with ExitStack() as resources:
            area = WorkArea(home) if read_only else resources.enter_context(import_owner(home))
            payload = import_job_directory(area.home, export_id)
            reference = None if publication is None else _operation_reference(*publication)
            group = None
            if read_only:
                resources.enter_context(area.read_payload(payload.parent, reference=reference))
            else:
                group = resources.enter_context(area.open(payload.parent))
                if reference is not None and group.reference != reference:
                    raise _refuse_binding()
            yield resources.enter_context(_saved_job(payload, key, (export_id, manifest_digest), group))

    def publication_binding(self) -> tuple[str, str]:
        """Identify the journal retaining the job, including a death just before its seal."""
        if self._group is None or not isinstance(self._group.reference, str):
            raise _refuse_binding()
        operation, _, journal = self._group.reference.partition('/')
        _operation_reference(operation, journal)
        return operation, journal

    def _owned(self, reference: str) -> WorkGroup:
        """The writer's lease, while the job is kept for ``reference``."""
        if self._group is None or self._group.reference != reference:
            raise _refuse_binding()
        return self._group

    def member_lines(self) -> Iterator[bytes]:
        for (line,) in self._db.execute('SELECT line FROM members ORDER BY rowid'):
            yield line

    @property
    def phase(self) -> str:
        return self._db.execute('SELECT phase FROM job WHERE id=1').fetchone()[0]

    def _checked_scopes(self, scopes, identity):
        from daecore.transfer.receipt import identity_sha256

        known = {project.original_id for project in self.manifest.projects}
        if not (_distinct_names(scopes) and known.issuperset(scopes)
                and identity_sha256(scopes) == identity['project_scopes_sha256']):
            raise _refuse_binding()
        return tuple(scopes)

    def verified_publication(self) -> VerifiedPublication | None:
        phase, *sealed = self._db.execute(
            'SELECT phase, operation_id, journal_id, identity_sha256, result, journal_sha256, scopes FROM job WHERE id=1'
        ).fetchone()
        if phase == 'validated' and all(value is None for value in sealed):
            return None
        operation, journal, digest, result, journal_digest, scopes = sealed
        _operation_reference(operation, journal)
        if phase != 'verified' or not is_lower_hex(journal_digest, 64):
            raise _refuse_binding()
        document = json.loads(result)
        if result_identity_sha256(document, self.manifest, self.manifest_digest) != digest:
            raise _refuse_binding()
        selected = self._checked_scopes(json.loads(scopes), document['publication_identity'])
        return VerifiedPublication(operation, journal, digest, document, journal_digest, selected)

    def bind_publication(self, *, operation_id: str, journal_id: str) -> None:
        """Keep the job readable until maintenance proves rollback or sealed completion."""
        reference = _operation_reference(operation_id, journal_id)
        group = self._owned(self.manifest_digest)
        if self.phase != 'validated':
            raise _refuse_binding()
        group.retain('retained', reason='import awaits maintenance completion', reference=reference)

    def record_verified(self, *, operation_id: str, journal_id: str, journal_sha256: str,
                        result: dict[str, Any], scopes=()) -> VerifiedPublication:
        """Seal fresh-verifier evidence for the exact operation before it reopens."""
        reference = _operation_reference(operation_id, journal_id)
        digest = result_identity_sha256(result, self.manifest, self.manifest_digest)
        scopes = self._checked_scopes(scopes, result['publication_identity'])
        self._owned(reference)
        if self.phase != 'validated' or not is_lower_hex(journal_sha256, 64):
            raise _refuse_binding()
        with self._db:
            self._db.execute("UPDATE job SET phase='verified', operation_id=?, journal_id=?,"
                             ' identity_sha256=?, result=?, journal_sha256=?, scopes=? WHERE id=1',
                             (operation_id, journal_id, digest, canonical_json(result), journal_sha256, canonical_json(scopes)))
        return VerifiedPublication(operation_id, journal_id, digest, result, journal_sha256, tuple(scopes))

    def release(self, *, operation_id: str, journal_id: str) -> None:
        """Release after the completion owner proves reopen or rollback for this pair."""
        group = self._owned(_operation_reference(operation_id, journal_id))
        sealed = self.verified_publication()
        if sealed is not None and (sealed.operation_id, sealed.journal_id) != (operation_id, journal_id):
            raise _refuse_binding()
        group.retain('ready', reason='maintenance completion released its input', reference=self.manifest_digest)


def _distinct_names(value) -> bool:
    return (isinstance(value, (list, tuple)) and all(isinstance(name, str) for name in value)
            and list(value) == sorted(set(value)))


@contextmanager
def _saved_job(payload: Path, key: bytes, expected: tuple[str, str], group: WorkGroup | None) -> Iterator[ImportJob]:
    """The job in ``payload``, whose lease the caller holds. ``expected`` is its export and the manifest's digest."""
    from daecore.storage.database import open_encrypted_db

    # Terminal cleanup changes only work retention. Even the exclusive
    # owner can inspect and release a job with a read-only database.
    with closing(open_encrypted_db(import_state_path(payload), key, mode='recovery-ro')) as db:
        if db.execute('PRAGMA user_version').fetchone()[0] != IMPORT_JOB_SCHEMA_VERSION:
            raise TransferRefusal('import_job_version_unsupported', 'the saved import version is unsupported')
        export_id, digest = expected
        row = db.execute('SELECT manifest, digest FROM job WHERE id=1').fetchone()
        if row is None or row[1] != digest or hashlib.sha256(row[0]).hexdigest() != digest:
            raise _refuse_binding()
        manifest = ExportManifest.from_line(row[0])
        if manifest.export_id != export_id:
            raise _refuse_binding()
        yield ImportJob(db, manifest, digest, group)


class _Intake:
    """Takes in one export file: into a new job, or not at all when an earlier import already published it."""

    def __init__(self, area: WorkArea, key: bytes, resources: ExitStack,
                 check_space: Callable[[ExportManifest], None] | None) -> None:
        self._area = area
        self._key = key
        # Keeps the job's lease and its database until the import ends.
        self._resources = resources
        self._check_space = check_space
        self._new: ImportJob | None = None
        self._published: ImportJob | None = None

    def finished(self, validation: MemberValidator) -> ImportJob:
        """The job, once the whole file was read and checked."""
        if self._published is not None:
            return self._published
        if self._new is None:
            raise RuntimeError('validated export staging did not commit')
        self._new.validation = validation
        return self._new

    @contextmanager
    def transaction(self, manifest: ExportManifest, header: bytes) -> Iterator[tuple[Path, Callable[[bytes], object]]]:
        """Store the lines of the file, which all go again when its check fails."""
        payload, digest = import_job_directory(self._area.home, manifest.export_id), hashlib.sha256(header).hexdigest()
        if file_probe.path_exists(payload.parent) and self._area.retention(payload.parent) != 'ready':
            self._published = self._resume(payload, manifest.export_id, digest)
        if self._published is not None:
            yield payload, lambda _line: None
            return
        self._clear_earlier(payload.parent, manifest.export_id, digest)
        if self._check_space is not None:
            self._check_space(manifest)
        group = self._resources.enter_context(self._area.allocate(
            IMPORT_WORK_KIND, work_id=manifest.export_id, reference=digest, reason='unpublished export file staging'))
        payload.mkdir(mode=0o700)
        db = self._create(payload)
        with db:
            db.execute('BEGIN')
            db.execute(f'PRAGMA user_version={IMPORT_JOB_SCHEMA_VERSION}')
            db.execute(_CREATE_JOB)
            db.execute('CREATE TABLE members (line BLOB NOT NULL)')
            db.execute("INSERT INTO job(id, manifest, digest, phase) VALUES (1, ?, ?, 'validated')", (header, digest))
            with closing(db.cursor()) as cursor:
                yield payload, lambda line: cursor.execute('INSERT INTO members VALUES (?)', (line,))
        self._new = ImportJob(db, manifest, digest, group)

    def _create(self, payload: Path):
        from daecore.storage.database import open_encrypted_db

        return self._resources.enter_context(closing(open_encrypted_db(payload / 'state.enc', self._key, durability='full')))

    def _resume(self, payload: Path, export_id: str, digest: str) -> ImportJob | None:
        """The saved job when its memories were published. One that was rolled back is released."""
        from daecore.transfer.completion import (
            check_result_binding,
            hold_completion,
            rollback_completed,
        )

        with ExitStack() as proof, ExitStack() as retained:
            group = retained.enter_context(self._area.open(payload.parent))
            prior = retained.enter_context(_saved_job(payload, self._key, (export_id, digest), group))
            sealed = prior.verified_publication()
            completed, completion = hold_completion(proof, self._area.home, prior)
            if sealed is not None:
                check_result_binding(self._area.home, export_id, digest)
                proof.close()
                self._resources.enter_context(retained.pop_all())
                return prior
            if not rollback_completed(completion):
                raise TransferRefusal('import_job_pending', 'the unfinished import needs recovery')
            prior.release(operation_id=completion.operation_id, journal_id=completion.operation_journal_id)
            retained.close()
            self._release_rollback(completed)
        return None

    def _release_rollback(self, completed: WorkGroup) -> None:
        from daecore.daemon.maintenance.completion import release_completed_work

        outcomes = release_completed_work(self._area.home, completed)
        if any(item.status not in {'absent', 'removed'} for item in outcomes):
            raise TransferRefusal('import_job_pending', 'the previous rollback is still being released')

    def _clear_earlier(self, folder: Path, export_id: str, digest: str) -> None:
        """Remove what an earlier import of this file left and no longer needs."""
        from daecore.daemon.maintenance.completion import collect_completed_operation_work
        from daecore.transfer.completion import check_result_binding

        if check_result_binding(self._area.home, export_id, digest) is not None:
            collect_completed_operation_work(self._area.home)
        if file_probe.path_exists(folder):
            prior = self._area.collect_released(folder, reference=digest)
            if prior.status not in {'absent', 'removed'}:
                raise TransferRefusal('import_job_pending', 'the existing import still needs its owner')
