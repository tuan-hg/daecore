"""File transfer limits, operation identities and content-free outcomes."""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PUBLICATION_RECEIPT_SCHEMA_VERSION = 7
"""Encrypted publication record and derived plaintext receipt."""

PUBLICATION_JOURNAL_KIND = 'memory-import-publication-v1'
"""Maintenance journal kind owned by destination publication recovery."""

PUBLICATION_OPERATION_TYPE = 'daecore.internal.memory.import.publication'
"""The offline operation that owns transfer publication and completion."""

CONVERTED_CREATION_DOMAIN = 'daecore.transfer.converted-creation.v1'
"""Domain for the one owned creation event each converted memory imports."""

ABSORBED_NATIVE_DOMAIN = 'daecore.transfer.absorbed-native.v1'
"""Domain for the non-qualifying event an owned record gets when it absorbs history."""

MAX_MEMBER_BYTES = 1024 * 1024
MAX_JSON_NESTING = 128
MAX_TOTAL_BYTES = 64 * 1024 * 1024 * 1024
MAX_VALIDATION_FACTS = 1_000_000
"""Hard bound on identities and references retained during validation."""
DISK_SAFETY_MARGIN_BYTES = 256 * 1024 * 1024

Progress = Callable[[str, tuple[int, int] | None], None]


def silent_progress(_label: str, _counts: tuple[int, int] | None) -> None:
    """A transfer without a terminal observer."""


class TransferRefusal(Exception):
    """A typed, content-free refusal that ends one transfer attempt."""

    def __init__(self, code: str, reason: str, *, repair: str | None = None) -> None:
        super().__init__(reason)
        self.code = str(code)
        self.reason = str(reason)
        self.repair = repair


class TransferError(RuntimeError):
    """The transfer engine could not complete safely; nothing canonical changed."""


class TransferRecoveryRequired(TransferError):
    """Publication failed and its journal-bound rollback could not complete."""


def converted_creation_event_id(
    export_id: str,
    target_id: str,
    native_records: int,
) -> str:
    """Stable identity for this export's synthesized creation occurrence."""

    from daecore.evidence_identity import EvidenceKind, derive

    return derive(
        EvidenceKind.EVENT,
        f'{CONVERTED_CREATION_DOMAIN}\n{export_id}\n{target_id}\n'
        f'{int(native_records)}',
    )


def absorbed_native_event_id(
    export_id: str,
    target_id: str,
    native_records: int,
) -> str:
    """One identity per absorption, not per absorbing record.

    An owned memory can absorb native duplicates on every move it makes. The
    export identity separates those transfer occurrences without
    assuming that a new device has the same native sources or paths. The
    target and export-local native-record count bind the event to the exact
    absorption. A retry reproduces the identity exactly. Source identities do
    not travel merely to prove an accounting value.
    """
    from daecore.evidence_identity import EvidenceKind, derive

    framed = '\n'.join([
        ABSORBED_NATIVE_DOMAIN,
        export_id,
        target_id,
        str(int(native_records)),
    ])
    return derive(EvidenceKind.EVENT, framed)


def canonical_json(value: Any) -> bytes:
    """Deterministic UTF-8 JSON for manifests, member lines and identity digests."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(',', ':'),
        ensure_ascii=False,
    ).encode('utf-8')


def bounded_json_loads(
    encoded: bytes,
    *,
    code: str,
    subject: str,
) -> Any:
    """Decode hostile JSON under one stable nesting bound.

    The standard decoder's recursion behavior varies across Python versions,
    so every transfer boundary applies this scanner first. Brackets inside a
    JSON string do not contribute to nesting.
    """
    depth = 0
    in_string = False
    escaped = False
    for byte in encoded:
        if in_string:
            if escaped:
                escaped = False
            elif byte == ord('\\'):
                escaped = True
            elif byte == ord('"'):
                in_string = False
            continue
        if byte == ord('"'):
            in_string = True
        elif byte in (ord('{'), ord('[')):
            depth += 1
            if depth > MAX_JSON_NESTING:
                raise TransferRefusal(
                    code,
                    f'{subject} is nested too deeply to validate safely',
                )
        elif byte in (ord('}'), ord(']')):
            depth -= 1
            if depth < 0:
                raise TransferRefusal(code, f'{subject} is not valid JSON')
    try:
        return json.loads(encoded.decode('utf-8'))
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise TransferRefusal(code, f'{subject} is not valid JSON') from exc


def parse_utc(value: object) -> datetime | None:
    if not isinstance(value, str) or not value.endswith('Z'):
        return None
    try:
        parsed = datetime.fromisoformat(value[:-1] + '+00:00')
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(UTC)


def payload_schema_refusal(manifest) -> TransferRefusal | None:
    """The manifest must name exactly this runtime's payload and store schemas.

    A transfer never converts, so an older or newer file is refused before a member is decoded. The
    reason names the device to update: this one when the file is newer, or else the exporting one,
    which must then export again, because the refused file keeps its schemas. Schemas only grow from
    one release to the next, so a file that is not newer in both is older.
    """
    from daecore.memory.canonical.store_schema import ENCRYPTED_SCHEMA_VERSION
    from daecore.schema_versions import MEMORY_SCHEMA_VERSION

    found = (manifest.memory_schema_version, manifest.encrypted_schema_version)
    here = (MEMORY_SCHEMA_VERSION, ENCRYPTED_SCHEMA_VERSION)
    if found == here:
        return None
    schemas = (f' (the file has memory payload schema {found[0]} and store schema {found[1]}; '
               f'this device has {here[0]} and {here[1]})')
    if all(file >= device for file, device in zip(found, here, strict=True)):
        return TransferRefusal('payload_schema_mismatch',
                               'this file was made by a newer Daecore; update this device' + schemas,
                               repair='daecore update')
    return TransferRefusal('payload_schema_mismatch',
                           'this file was made by an older Daecore; update the device that exported it to '
                           "this device's version, export again and import the new file" + schemas)


TRANSFER_COUNT_KEYS = (
    'records',
    'preserved_records',
    'converted_native_records',
    'combined_native_duplicates',
    'events',
    'corrections',
)
"""What one snapshot offers.

``records`` is the final owned population. ``preserved_records`` counts the
memory the source already owned, whose identity and history are unchanged;
``converted_native_records`` counts the old device's native records this move
converts; ``combined_native_duplicates`` counts how many of those folded onto
an identity already being published. The three always reconcile, so a
destination can check the arithmetic without knowing the source's population.
"""

PUBLICATION_COUNT_KEYS = (
    'records',
    'converted_records',
    'events',
    'corrections',
)
"""What the destination published and can read back from its own store."""


def require_manifest_counts(counts: dict[str, int], *, code: str, subject: str) -> None:
    """Refuse counts that cannot describe one coherent conversion."""
    if not isinstance(counts, dict) or set(counts) != set(TRANSFER_COUNT_KEYS):
        raise TransferRefusal(code, f'{subject} counts are invalid')
    for key in TRANSFER_COUNT_KEYS:
        if type(counts[key]) is not int or counts[key] < 0:
            raise TransferRefusal(code, f'{subject} count {key} is invalid')
    if (
        counts['preserved_records']
        + counts['converted_native_records']
        - counts['combined_native_duplicates']
        != counts['records']
    ):
        raise TransferRefusal(
            code,
            f'{subject} preserved, converted, and combined counts do not add up '
            'to its record count',
        )
    if counts['combined_native_duplicates'] > counts['converted_native_records']:
        raise TransferRefusal(
            code,
            f'{subject} combines more native records than it converted',
        )
    if counts['records'] * 2 + counts['events'] + counts['corrections'] > MAX_VALIDATION_FACTS:
        raise TransferRefusal('limit_exceeded', f'{subject} contains too many identities to validate safely')



@dataclass(frozen=True)
class FileOutcome:
    ok: bool
    detail: str
    refusal_code: str | None = None
    recovery_command: str | None = None
    path: Path | None = None
    export_id: str | None = None
    offered_counts: dict[str, int] | None = None
    cleanup_incomplete: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result['path'] = str(self.path) if self.path is not None else None
        return result


@dataclass(frozen=True)
class ExportOutcome(FileOutcome):
    total_bytes: int = 0
    withheld_native_records: int = 0


@dataclass(frozen=True)
class ImportOutcome(FileOutcome):
    exporting_device: str | None = None
    manifest_digest: str | None = None
    counts: dict[str, int] | None = None
    verified: bool = False
    already_here: int = 0
    skipped_records: int = 0
    removed_links: int = 0
    erasure_withheld: int = 0
    index_chunk_count: int = 0
    file_disposition: str | None = None
    file_detail: str | None = None
    application: str = 'not_applied'
    report: str | None = None
