"""The manifest and ordered member stream inside an encrypted export file."""
from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable, Iterator
from contextlib import AbstractContextManager
from dataclasses import asdict, dataclass, fields
from datetime import date
from itertools import count
from pathlib import Path

from daecore.digests import is_sha256
from daecore.relay_support.protocol import is_lower_hex
from daecore.time_utils import format_time
from daecore.transfer import contracts
from daecore.transfer.contracts import TransferRefusal, bounded_json_loads, canonical_json
from daecore.transfer.export_file import EXPORT_FILE_VERSION, ExportFileReader, ExportFileWriter
from daecore.transfer.members import MemberValidator, decode_member

EXPORT_FORMAT = 'daecore.memory.export'


@dataclass(frozen=True)
class ExportManifest:
    export_id: str
    created_at: str
    device_label: str
    daecore_version: str
    memory_schema_version: int
    encrypted_schema_version: int
    counts: dict[str, int]
    total_bytes: int
    payload_sha256: str

    @classmethod
    def for_snapshot(cls, snapshot, *, device_label: str) -> ExportManifest:
        from daecore import __version__
        from daecore.memory.canonical.store_schema import ENCRYPTED_SCHEMA_VERSION
        from daecore.schema_versions import MEMORY_SCHEMA_VERSION

        return cls(
            export_id=snapshot.export_id, created_at=format_time(snapshot.created_at),
            device_label=device_label, daecore_version=__version__,
            memory_schema_version=MEMORY_SCHEMA_VERSION, encrypted_schema_version=ENCRYPTED_SCHEMA_VERSION,
            counts=dict(snapshot.counts), total_bytes=snapshot.total_bytes,
            payload_sha256=snapshot.payload_sha256,
        )

    def line(self) -> bytes:
        return canonical_json({'format': EXPORT_FORMAT, 'version': EXPORT_FILE_VERSION, **asdict(self)}) + b'\n'

    @classmethod
    def from_line(cls, line: bytes) -> ExportManifest:
        if len(line) > contracts.MAX_MEMBER_BYTES:
            raise TransferRefusal('limit_exceeded', 'the export manifest exceeds the line size limit')
        raw = bounded_json_loads(line, code='manifest_invalid', subject='the export manifest')
        if not isinstance(raw, dict) or raw.get('format') != EXPORT_FORMAT:
            raise TransferRefusal('manifest_invalid', 'the file has no export manifest')
        if type(raw.get('version')) is not int or raw['version'] != EXPORT_FILE_VERSION:
            raise TransferRefusal('export_version_unsupported', 'the export manifest version is unsupported',
                                  repair='daecore update')
        if set(raw) != {'format', 'version', *(field.name for field in fields(cls))}:
            raise TransferRefusal('manifest_invalid', 'the export manifest fields are invalid')
        if not is_lower_hex(raw['export_id'], 32):
            raise TransferRefusal('manifest_invalid', 'the export identity is invalid')
        at = contracts.parse_utc(raw['created_at'])
        if at is None or format_time(at) != raw['created_at']:
            raise TransferRefusal('manifest_invalid', 'the export creation instant is invalid')
        for field in ('device_label', 'daecore_version'):
            value = raw[field]
            if not isinstance(value, str) or not value.strip() or not value.isprintable():
                raise TransferRefusal('manifest_invalid', f'the export {field} is invalid')
        for field in ('memory_schema_version', 'encrypted_schema_version', 'total_bytes'):
            if type(raw[field]) is not int or raw[field] < 0:
                raise TransferRefusal('manifest_invalid', f'the export {field} is invalid')
        if raw['total_bytes'] > contracts.MAX_TOTAL_BYTES:
            raise TransferRefusal('limit_exceeded', 'the export exceeds the total-byte limit')
        if not is_sha256(raw['payload_sha256']):
            raise TransferRefusal('manifest_invalid', 'the export member digest is invalid')
        contracts.require_manifest_counts(raw['counts'], code='manifest_invalid', subject='manifest')
        manifest = cls(**{field.name: raw[field.name] for field in fields(cls)})
        if manifest.line() != line:
            raise TransferRefusal('manifest_invalid', 'the export manifest is not canonical')
        refusal = contracts.payload_schema_refusal(manifest)
        if refusal is not None:
            raise refusal
        return manifest


def export_destinations(folder: Path, day: date) -> Iterator[Path]:
    """Names in operator-visible collision order for a single export."""
    stem = f'daecore-memories-{day.isoformat()}'
    yield folder / f'{stem}.daecore'
    for number in count(2):
        yield folder / f'{stem}-{number}.daecore'


def _lines(chunks: Iterable[bytes]) -> Iterator[bytes]:
    pending = bytearray()
    for chunk in chunks:
        start = 0
        while start < len(chunk):
            end = chunk.find(b'\n', start)
            stop = len(chunk) if end < 0 else end + 1
            if len(pending) + stop - start > contracts.MAX_MEMBER_BYTES:
                raise TransferRefusal('limit_exceeded', 'an export line exceeds the size limit')
            pending.extend(memoryview(chunk)[start:stop])
            if end >= 0:
                yield bytes(pending)
                pending.clear()
            start = stop
    if pending:
        raise TransferRefusal('payload_invalid', 'the final export line is incomplete')


def _checked_members(manifest: ExportManifest, lines: Iterable[bytes]) -> Iterator[bytes]:
    digest = hashlib.sha256()
    size = 0
    for line in lines:
        size += len(line)
        if size > contracts.MAX_TOTAL_BYTES:
            raise TransferRefusal('limit_exceeded', 'the export exceeds the total-byte limit')
        if size > manifest.total_bytes:
            raise TransferRefusal('payload_invalid', 'the member stream exceeds its declared length')
        digest.update(line)
        yield line
    if size != manifest.total_bytes or digest.hexdigest() != manifest.payload_sha256:
        raise TransferRefusal('payload_invalid', 'the member stream does not match the export manifest')


def write_export_payload(writer: ExportFileWriter, manifest: ExportManifest, members: Iterable[bytes]) -> str:
    """Write the manifest and the source snapshot's validated member lines, then seal the file."""
    header = manifest.line()
    ExportManifest.from_line(header)
    writer.write(header)
    for line in members:
        if len(line) > contracts.MAX_MEMBER_BYTES:
            raise TransferRefusal('limit_exceeded', 'an export member exceeds the size limit')
        if not line.endswith(b'\n') or line.find(b'\n') != len(line) - 1:
            raise TransferRefusal('payload_invalid', 'an export member is not one complete line')
        writer.write(line)
    return writer.finish()


def read_export_payload(
    reader: ExportFileReader, *,
    stage: Callable[[ExportManifest, bytes], AbstractContextManager[tuple[Path, Callable[[bytes], None]]]],
) -> tuple[ExportManifest, MemberValidator]:
    """Append tentative lines inside the caller's private staging transaction.

    The transaction must roll back on error. It exits successfully only after the
    last chunk authenticates, the hash and counts match, and references close.
    """
    lines = _lines(reader.plaintext())
    header = next(lines, None)
    if header is None:
        raise TransferRefusal('manifest_invalid', 'the export manifest is missing')
    manifest = ExportManifest.from_line(header)
    validator = MemberValidator(export_id=manifest.export_id)
    with stage(manifest, header) as (proof_directory, append):
        with validator.checking(proof_directory):
            for line in _checked_members(manifest, lines):
                kind, data = decode_member(line)
                validator.observe(kind, data)
                append(line)
            validator.require_counts(manifest.counts)
        return manifest, validator
    raise TransferRefusal('payload_invalid', 'staging ended before the export was validated')
