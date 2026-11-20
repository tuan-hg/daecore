"""Small authenticated exports and content-free verifier results for import jobs."""
import hashlib
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from io import BytesIO

from daecore.memory.canonical.store_schema import ENCRYPTED_SCHEMA_VERSION
from daecore.memory.records.exclusions import Exclusions
from daecore.schema_versions import MEMORY_SCHEMA_VERSION
from daecore.transfer.contracts import PUBLICATION_RECEIPT_SCHEMA_VERSION, TRANSFER_COUNT_KEYS
from daecore.transfer.export_file import ExportCode, ExportFileReader, ExportFileWriter, KdfCost
from daecore.transfer.export_payload import ExportManifest, write_export_payload
from daecore.transfer.members import encode_member
from tests._helpers.records import make_created_event, make_record


def manifest_for(lines, **counts):
    return ExportManifest(
        export_id='a' * 32, created_at='2026-01-20T00:00:00Z', device_label='home',
        daecore_version='1.2.3', memory_schema_version=MEMORY_SCHEMA_VERSION,
        encrypted_schema_version=ENCRYPTED_SCHEMA_VERSION,
        counts=dict.fromkeys(TRANSFER_COUNT_KEYS, 0) | counts,
        projects=(),
        total_bytes=sum(map(len, lines)), payload_sha256=hashlib.sha256(b''.join(lines)).hexdigest(),
    )


def record_and_event():
    record = make_record('界' * 700)
    event = make_created_event(record.id, at=record.created_at)
    return [encode_member('record', record.to_dict()), encode_member('event', event.to_dict())]


writer_for = partial(ExportFileWriter, cost=KdfCost(memory_kib=64, iterations=1, lanes=1), chunk_bytes=1024)


def unlocked_export(lines=(), *, export_id='a' * 32, label='home', cut=False, **counts):
    manifest = replace(manifest_for(lines, **counts), export_id=export_id, device_label=label)
    code = ExportCode.generate()
    stream = BytesIO()
    write_export_payload(writer_for(stream, code), manifest, lines)
    if cut:
        stream.truncate(stream.tell() - 1)
    stream.seek(0)
    reader = ExportFileReader(stream)
    reader.unlock(code)
    return reader


def empty_verified_result(job):
    digest = hashlib.sha256(b'').hexdigest()
    identity = {
        'schema_version': PUBLICATION_RECEIPT_SCHEMA_VERSION, 'projects_sha256': digest, 'project_scopes_sha256': digest,
        'project_judgements_sha256': digest,
        'counts': dict(records=0, converted_records=0, events=0, corrections=0),
        'current_count': 0, 'index_memory_count': 0, 'index_generation_sha256': digest,
        'store_before': dict(records=0, events=0, added_through=0, correction_operations=0, kept=digest, kept_audited=digest, audits=digest),
        **dict.fromkeys(('record_ids_sha256', 'current_ids_sha256', 'record_payloads_sha256',
                         'event_payloads_sha256', 'correction_payloads_sha256', 'index_memory_ids_sha256'), digest),
        'exclusion_authority': Exclusions({}, ()).inventory(),
        'cancellation_recovery': {'events': 0, 'event_ids_sha256': digest},
    }
    return dict(export_id=job.manifest.export_id, manifest_digest=job.manifest_digest, verified=True,
                publication_identity=identity, erasure_withheld=0, index_chunk_count=0, already_here=0, skipped_records=0, removed_links=0)

@contextmanager
def stage_export(home, key, reader):
    from daecore.transfer.import_job import ImportJob, import_owner

    with import_owner(home) as owner, ImportJob.stage(owner, key, reader) as job:
        yield job
