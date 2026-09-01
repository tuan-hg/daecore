"""Member serialization, chunk packing, and payload validation.

One snapshot is an ordered JSON-lines stream of members — source families,
records, events, then edges — packed into chunks that never split a line.
Both ends validate the stream with the same validator: exact schemas through
the production validators, typed-identity derivation, reference closure, and
source-family closure. Nothing malformed, dangling, or inconsistent is
dropped; the whole transfer refuses and names the repair.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Iterator
from typing import Any

from daecore.transfer.contracts import (
    MAX_CHUNK_BYTES,
    MAX_MEMBER_BYTES,
    MAX_VALIDATION_FACTS,
    TransferRefusal,
    bounded_json_loads,
)

MEMBER_SOURCE_FAMILY = 'source_family'
MEMBER_RECORD = 'record'
MEMBER_EVENT = 'event'
MEMBER_EDGE = 'edge'
MEMBER_ORDER = (MEMBER_SOURCE_FAMILY, MEMBER_RECORD, MEMBER_EVENT, MEMBER_EDGE)

_HOST_METADATA_FIELDS = ('_daecore_source_path', '_daecore_parser_source_path')
_HOST_EVIDENCE_FIELDS = ('source_path',)

FAMILY_FIELDS = frozenset({
    'consent_key', 'kind', 'source_id', 'source_ref', 'consented_at',
    'last_indexed_at', 'imported_count',
})

REPAIR_DOCTOR = 'daecore doctor --verbose'
REPAIR_SYNC_STATUS = 'daecore sync status'
TRANSFERRED_RECORD_IDENTITY_DOMAIN = 'daecore.transfer.imported.v1'
_TRANSFERRED_REFERENCE = re.compile(
    r'(?<![A-Za-z0-9_])(?:imp_|edge_)[0-9a-f]{64}(?![0-9a-f])'
)


def encode_member(kind: str, data: dict[str, Any]) -> bytes:
    if kind not in MEMBER_ORDER:
        raise TransferRefusal('payload_invalid', f'unknown member kind {kind!r}')
    line = json.dumps(
        {'member': kind, kind: data},
        sort_keys=True,
        separators=(',', ':'),
        ensure_ascii=False,
    ).encode('utf-8') + b'\n'
    if len(line) > MAX_MEMBER_BYTES:
        raise TransferRefusal(
            'limit_exceeded',
            f'one {kind} member exceeds the member size limit',
            repair=REPAIR_DOCTOR,
        )
    return line


def decode_member(line: bytes) -> tuple[str, dict[str, Any]]:
    if len(line) > MAX_MEMBER_BYTES:
        raise TransferRefusal('limit_exceeded', 'one member exceeds the member size limit')
    payload = bounded_json_loads(
        line,
        code='payload_invalid',
        subject='a member',
    )
    if not isinstance(payload, dict) or set(payload) != {'member', payload.get('member')}:
        raise TransferRefusal('payload_invalid', 'a member does not match the member envelope')
    kind = payload['member']
    if kind not in MEMBER_ORDER:
        raise TransferRefusal('payload_invalid', f'unknown member kind {kind!r}')
    data = payload[kind]
    if not isinstance(data, dict):
        raise TransferRefusal('payload_invalid', f'{kind} member is not an object')
    return kind, data


def strip_host_fields(value: Any, *, transferred_consent_key: str) -> Any:
    """Remove host-local imported provenance and bind it to opaque history.

    Event metadata can contain nested provenance dictionaries, so this is
    deliberately recursive. The source UID is replaced separately when the
    imported record is given its historical transfer identity.
    """
    if isinstance(value, list):
        return [strip_host_fields(item, transferred_consent_key=transferred_consent_key) for item in value]
    if not isinstance(value, dict):
        return value
    out: dict[str, Any] = {}
    for key, item in value.items():
        if key in _HOST_METADATA_FIELDS or key in _HOST_EVIDENCE_FIELDS:
            continue
        if key == '_daecore_source_consent_key':
            out[key] = transferred_consent_key
        elif key == 'workspace_id':
            out[key] = None
        elif key == 'corroboration_origins':
            out[key] = []
        else:
            out[key] = strip_host_fields(
                item,
                transferred_consent_key=transferred_consent_key,
            )
    return out


def rekey_imported_record(
    record: dict[str, Any],
    *,
    source_id: str,
    transferred_consent_key: str,
) -> tuple[dict[str, Any], str, str]:
    """Give transferred source-owned history an identity local sources cannot claim."""
    from daecore.evidence_identity import EvidenceKind, derive
    from daecore.memory.coordinate_runtime import IMPORTED_SOURCE_UID_KEY
    from daecore.memory.schema import correction_revision_identity

    old_id = str(record.get('id') or '')
    metadata_in = record.get('metadata') if isinstance(record.get('metadata'), dict) else {}
    prior_source_uid = metadata_in.get(IMPORTED_SOURCE_UID_KEY)
    if (
        isinstance(prior_source_uid, str)
        and metadata_in.get('_daecore_source_consent_key') == transferred_consent_key
        and derive(EvidenceKind.IMPORTED, prior_source_uid) == old_id
    ):
        # A later move preserves an already-historical identity. It must not
        # re-key the same record once per device hop.
        source_uid = prior_source_uid
        new_id = old_id
    else:
        material = f'{TRANSFERRED_RECORD_IDENTITY_DOMAIN}\n{source_id}\n{old_id}'.encode()
        source_uid = 'transfer:' + hashlib.sha256(material).hexdigest()
        new_id = derive(EvidenceKind.IMPORTED, source_uid)
    rewritten = strip_host_fields(
        record,
        transferred_consent_key=transferred_consent_key,
    )
    metadata = dict(rewritten.get('metadata') or {})
    metadata[IMPORTED_SOURCE_UID_KEY] = source_uid
    rewritten['metadata'] = metadata
    rewritten['id'] = new_id
    rewritten['workspace_id'] = None
    rewritten['correction_revision_identity'] = correction_revision_identity(
        new_id,
        str(rewritten.get('content') or ''),
    )
    return rewritten, old_id, new_id


def rewrite_transferred_references(value: Any, mapping: dict[str, str]) -> Any:
    """Rewrite durable imported/edge references while preserving memory bodies."""
    if isinstance(value, str):
        if value in mapping:
            return mapping[value]
        return _TRANSFERRED_REFERENCE.sub(
            lambda match: mapping.get(match.group(0), match.group(0)),
            value,
        )
    if isinstance(value, list):
        return [rewrite_transferred_references(item, mapping) for item in value]
    if isinstance(value, tuple):
        return tuple(rewrite_transferred_references(item, mapping) for item in value)
    if isinstance(value, dict):
        out: dict[Any, Any] = {}
        for key, item in value.items():
            rewritten_key = mapping.get(key, key) if isinstance(key, str) else key
            out[rewritten_key] = (
                item
                if key == 'content'
                else rewrite_transferred_references(item, mapping)
            )
        return out
    return value


class ChunkPacker:
    """Pack member lines into chunks of at most ``MAX_CHUNK_BYTES`` bytes."""

    def __init__(self) -> None:
        self._buffer: list[bytes] = []
        self._size = 0

    def add(self, line: bytes) -> bytes | None:
        """Add one line; return a completed chunk when the buffer would overflow."""
        if len(line) > MAX_CHUNK_BYTES:
            raise TransferRefusal('limit_exceeded', 'one member exceeds the chunk size limit')
        emitted: bytes | None = None
        if self._size + len(line) > MAX_CHUNK_BYTES and self._buffer:
            emitted = b''.join(self._buffer)
            self._buffer = []
            self._size = 0
        self._buffer.append(line)
        self._size += len(line)
        return emitted

    def flush(self) -> bytes | None:
        if not self._buffer:
            return None
        chunk = b''.join(self._buffer)
        self._buffer = []
        self._size = 0
        return chunk


def iter_member_lines(chunks: Iterable[bytes]) -> Iterator[bytes]:
    """Yield member lines from chunk bodies; every chunk holds whole lines."""
    for body in chunks:
        if not body.endswith(b'\n'):
            raise TransferRefusal('payload_invalid', 'a chunk does not end on a member boundary')
        for line in body.split(b'\n'):
            if line:
                yield line + b'\n'


class MemberValidator:
    """Streaming validation of one member sequence with closure checks.

    Feed members in order through :meth:`observe`; call :meth:`finish` once.
    The validator keeps only identities and references in memory.
    """

    def __init__(self) -> None:
        self.families: dict[str, dict[str, Any]] = {}
        self.record_ids: set[str] = set()
        self.incarnations: dict[str, str] = {}
        self.incarnation_ids: set[str] = set()
        self.owned_count = 0
        self.imported_count = 0
        self.event_ids: set[str] = set()
        self.event_count = 0
        self.edge_ids: set[str] = set()
        self.edge_count = 0
        self._family_counts: dict[str, int] = {}
        self._pending_owned_refs: dict[str, set[str]] = {}
        self._pending_typed_refs: list[tuple[str, str, str]] = []
        self._pending_event_refs: list[tuple[str, str, str]] = []
        self._stage = 0
        self._validation_facts = 0

    def _add_facts(self, count: int = 1) -> None:
        self._validation_facts += int(count)
        if self._validation_facts > MAX_VALIDATION_FACTS:
            raise TransferRefusal(
                'limit_exceeded',
                'the transfer contains too many identities or references to validate safely',
            )

    # -- observation ---------------------------------------------------------

    def observe(self, kind: str, data: dict[str, Any]) -> Any:
        stage = MEMBER_ORDER.index(kind)
        if stage < self._stage:
            raise TransferRefusal('payload_invalid', 'members are not in the canonical order')
        self._stage = stage
        if kind == MEMBER_SOURCE_FAMILY:
            return self._observe_family(data)
        if kind == MEMBER_RECORD:
            return self._observe_record(data)
        if kind == MEMBER_EVENT:
            return self._observe_event(data)
        return self._observe_edge(data)

    def _observe_family(self, data: dict[str, Any]) -> dict[str, Any]:
        from daecore.sync.identity import validate_transferred_family_identity
        from daecore.time_utils import parse_time

        if set(data) != FAMILY_FIELDS:
            raise TransferRefusal('payload_invalid', 'source family fields do not match the contract')
        consent_key = data['consent_key']
        kind = data['kind']
        if not isinstance(consent_key, str) or not consent_key or not isinstance(kind, str):
            raise TransferRefusal('payload_invalid', 'source family identity is malformed')
        source_id = data['source_id']
        source_ref = data['source_ref']
        if not isinstance(source_id, str) or not isinstance(source_ref, str):
            raise TransferRefusal('payload_invalid', 'source family identity is malformed')
        try:
            validate_transferred_family_identity(
                kind=kind,
                consent_key=consent_key,
                source_id=source_id,
                source_ref=source_ref,
            )
        except ValueError as exc:
            raise TransferRefusal(
                'source_state_inconsistent',
                f'source family provider is not supported: {exc}',
                repair=REPAIR_SYNC_STATUS,
            ) from exc
        if parse_time(data['consented_at']) is None:
            raise TransferRefusal('payload_invalid', 'source family consented_at is invalid')
        if data['last_indexed_at'] is not None and parse_time(data['last_indexed_at']) is None:
            raise TransferRefusal('payload_invalid', 'source family last_indexed_at is invalid')
        if type(data['imported_count']) is not int or data['imported_count'] < 1:
            raise TransferRefusal('payload_invalid', 'source family imported_count is invalid')
        if consent_key in self.families:
            raise TransferRefusal('payload_invalid', 'duplicate source family')
        self.families[consent_key] = dict(data)
        self._add_facts()
        return data

    def _observe_record(self, data: dict[str, Any]) -> Any:
        from daecore.evidence_identity import EvidenceIdentityError
        from daecore.memory.coordinates import Origin
        from daecore.memory.reference_cleanup import owned_record_references
        from daecore.memory.schema import (
            ANNOTATIONS_KEY,
            ANNOTATIONS_STALE_KEY,
            MemoryRecord,
        )

        try:
            record = MemoryRecord.from_dict(data)
        except (
            EvidenceIdentityError,
            KeyError,
            TypeError,
            ValueError,
            OverflowError,
            RecursionError,
        ) as exc:
            raise TransferRefusal(
                'payload_invalid',
                f'a record does not validate: {type(exc).__name__}',
                repair=REPAIR_DOCTOR,
            ) from exc
        if record.id in self.record_ids:
            raise TransferRefusal('payload_invalid', 'duplicate record identity')
        if record.incarnation_id in self.incarnation_ids:
            raise TransferRefusal('payload_invalid', 'duplicate record incarnation')
        self.record_ids.add(record.id)
        self.incarnation_ids.add(record.incarnation_id)
        self.incarnations[record.id] = record.incarnation_id
        self._add_facts(2)
        if record.origin is Origin.IMPORTED:
            consent_key = (record.metadata or {}).get('_daecore_source_consent_key')
            if not isinstance(consent_key, str) or consent_key not in self.families:
                raise TransferRefusal(
                    'source_state_inconsistent',
                    'an imported record names a source family that is not part of the snapshot',
                    repair=REPAIR_SYNC_STATUS,
                )
            for key in _HOST_METADATA_FIELDS:
                if key in (record.metadata or {}):
                    raise TransferRefusal('payload_invalid', 'an imported record carries a local path')
            if any(key in (record.evidence or {}) for key in _HOST_EVIDENCE_FIELDS):
                raise TransferRefusal('payload_invalid', 'an imported record carries a local path')
            self.imported_count += 1
            self._family_counts[consent_key] = self._family_counts.get(consent_key, 0) + 1
        else:
            self.owned_count += 1
        refs = owned_record_references(data) - {record.id}
        if refs:
            self._pending_owned_refs[record.id] = refs
            self._add_facts(len(refs))
        if record.superseded_by:
            self._pending_typed_refs.append((record.id, 'record', record.superseded_by))
            self._add_facts()
        for linked in record.linked_memory_ids:
            self._pending_typed_refs.append((record.id, 'record', linked))
            self._add_facts()
        if record.dormancy_basis_event_id:
            self._pending_typed_refs.append((record.id, 'event', record.dormancy_basis_event_id))
            self._add_facts()
        for key in (ANNOTATIONS_KEY, ANNOTATIONS_STALE_KEY):
            for annotation in (record.metadata or {}).get(key, []) or []:
                event_id = annotation.get('event_id') if isinstance(annotation, dict) else None
                if isinstance(event_id, str):
                    self._pending_typed_refs.append((record.id, 'event', event_id))
                    self._add_facts()
        return record

    def _observe_event(self, data: dict[str, Any]) -> Any:
        from daecore.evidence_identity import EvidenceIdentityError
        from daecore.memory.schema import MemoryEvent
        from daecore.memory.sqlcipher_backend import SqlcipherBackend

        try:
            event = MemoryEvent.from_dict(data)
        except (
            EvidenceIdentityError,
            KeyError,
            TypeError,
            ValueError,
            OverflowError,
            RecursionError,
        ) as exc:
            raise TransferRefusal(
                'payload_invalid',
                f'an event does not validate: {type(exc).__name__}',
                repair=REPAIR_DOCTOR,
            ) from exc
        if event.event_id in self.event_ids:
            raise TransferRefusal('payload_invalid', 'duplicate event identity')
        self.event_ids.add(event.event_id)
        self.event_count += 1
        self._add_facts()
        if event.record_id not in self.record_ids:
            raise TransferRefusal(
                'source_state_inconsistent',
                'an event names a record that is not part of the snapshot',
                repair=REPAIR_DOCTOR,
            )
        refs = SqlcipherBackend._event_references_from_payload(data)
        for target in refs:
            self._pending_event_refs.append((event.event_id, 'record', target))
            self._add_facts()
        return event

    def _observe_edge(self, data: dict[str, Any]) -> Any:
        from daecore.evidence_identity import EvidenceIdentityError
        from daecore.memory.schema import MemoryEdge

        try:
            edge = MemoryEdge.from_dict(data)
        except (
            EvidenceIdentityError,
            KeyError,
            TypeError,
            ValueError,
            OverflowError,
            RecursionError,
        ) as exc:
            raise TransferRefusal(
                'payload_invalid',
                f'an edge does not validate: {type(exc).__name__}',
                repair=REPAIR_DOCTOR,
            ) from exc
        if edge.id in self.edge_ids:
            raise TransferRefusal('payload_invalid', 'duplicate edge identity')
        self.edge_ids.add(edge.id)
        self.edge_count += 1
        self._add_facts(3)
        for endpoint in (edge.source_id, edge.target_id):
            if endpoint not in self.record_ids:
                raise TransferRefusal(
                    'source_state_inconsistent',
                    'an edge names a record that is not part of the snapshot',
                    repair=REPAIR_DOCTOR,
                )
        return edge

    # -- closure -------------------------------------------------------------

    def finish(self) -> None:
        for owner, refs in self._pending_owned_refs.items():
            missing = refs - self.record_ids
            if missing:
                raise TransferRefusal(
                    'source_state_inconsistent',
                    f'record {owner} references memory that is not part of the snapshot',
                    repair=REPAIR_DOCTOR,
                )
        for owner, kind, target in self._pending_typed_refs:
            present = self.record_ids if kind == 'record' else self.event_ids
            if target not in present:
                raise TransferRefusal(
                    'source_state_inconsistent',
                    f'record {owner} points at a {kind} that is not part of the snapshot',
                    repair=REPAIR_DOCTOR,
                )
        for owner, _kind, target in self._pending_event_refs:
            if target not in self.record_ids:
                raise TransferRefusal(
                    'source_state_inconsistent',
                    f'event {owner} references memory that is not part of the snapshot',
                    repair=REPAIR_DOCTOR,
                )
        for consent_key, family in self.families.items():
            observed = self._family_counts.get(consent_key, 0)
            if observed != family['imported_count']:
                raise TransferRefusal(
                    'source_state_inconsistent',
                    'a source family count does not match its transferred records',
                    repair=REPAIR_SYNC_STATUS,
                )

    def counts(self) -> dict[str, int]:
        return {
            'records': self.owned_count + self.imported_count,
            'owned_records': self.owned_count,
            'imported_records': self.imported_count,
            'events': self.event_count,
            'edges': self.edge_count,
            'source_families': len(self.families),
        }

    def require_counts(self, expected: dict[str, int]) -> None:
        observed = self.counts()
        if observed != {key: int(expected[key]) for key in observed}:
            raise TransferRefusal(
                'count_mismatch',
                'member counts do not match the manifest',
            )


__all__ = [
    'FAMILY_FIELDS',
    'MEMBER_EDGE',
    'MEMBER_EVENT',
    'MEMBER_ORDER',
    'MEMBER_RECORD',
    'MEMBER_SOURCE_FAMILY',
    'REPAIR_DOCTOR',
    'REPAIR_SYNC_STATUS',
    'ChunkPacker',
    'MemberValidator',
    'decode_member',
    'encode_member',
    'iter_member_lines',
    'rekey_imported_record',
    'rewrite_transferred_references',
    'strip_host_fields',
]
