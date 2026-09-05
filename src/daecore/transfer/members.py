"""Member serialization, chunk packing, and payload validation.

One snapshot is an ordered JSON-lines stream of members -- records, events,
then edges -- packed into chunks that never split a line. Everything on the
wire is Daecore-owned memory: the source converts its native mirrors before
hashing, so a member naming imported source-owned evidence is refused rather
than published into an installation that has no source for it.

Both ends validate the stream with the same validator: production record,
event, and edge constructors (including the record validator they invoke),
typed-identity derivation, and reference closure.
Nothing malformed, dangling, or inconsistent is dropped; the whole transfer
refuses and names the repair.
"""
from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator
from typing import Any

from daecore.memory.reference_cleanup import (
    map_event_metadata_references,
    map_record_metadata_references,
)
from daecore.transfer.contracts import (
    MAX_CHUNK_BYTES,
    MAX_MEMBER_BYTES,
    MAX_VALIDATION_FACTS,
    TransferRefusal,
    bounded_json_loads,
)

MEMBER_RECORD = 'record'
MEMBER_EVENT = 'event'
MEMBER_EDGE = 'edge'
MEMBER_ORDER = (MEMBER_RECORD, MEMBER_EVENT, MEMBER_EDGE)

# Reserved native-import metadata about the old machine. Common domain names
# such as ``source_path`` are intentionally absent: an owned record may use
# them in its own evidence without granting native-source authority. Converted
# records and events are built from explicit allowed shapes before this guard.
HOST_FIELDS = frozenset({
    '_daecore_chunk_count',
    '_daecore_chunk_hash',
    '_daecore_chunk_index',
    '_daecore_content_hash',
    '_daecore_imported_at',
    '_daecore_source_written_at',
    '_daecore_imported_prefix',
    '_daecore_parser',
    '_daecore_parser_date',
    '_daecore_parser_section_path',
    '_daecore_parser_source_path',
    '_daecore_parser_title',
    '_daecore_parser_type',
    '_daecore_provenance',
    '_daecore_source_consent_key',
    '_daecore_source_kind',
    '_daecore_source_path',
    '_daecore_source_uid',
})

REPAIR_DOCTOR = 'daecore doctor --verbose'
REPAIR_SYNC_STATUS = 'daecore sync status'

# Identities that change when native memory becomes owned memory: the source
# record and every relationship whose endpoints moved with it.
CONVERTED_REFERENCE = re.compile(
    r'(?<![A-Za-z0-9_])(?:imp_|edge_)[0-9a-f]{64}(?![0-9a-f])'
)
_IMPORTED_REFERENCE = re.compile(
    r'(?<![A-Za-z0-9_])imp_[0-9a-f]{64}(?![0-9a-f])'
)
_DROP_CONVERTED_REFERENCE = object()
_UNAVAILABLE_REFERENCE_TEXT = '[unavailable-evidence-reference]'


def member_line(kind: str, data: dict[str, Any]) -> bytes:
    """Serialize one member exactly as it travels, before any size check."""
    if kind not in MEMBER_ORDER:
        raise TransferRefusal('payload_invalid', f'unknown member kind {kind!r}')
    return json.dumps(
        {'member': kind, kind: data},
        sort_keys=True,
        separators=(',', ':'),
        ensure_ascii=False,
    ).encode('utf-8') + b'\n'


def encode_member(kind: str, data: dict[str, Any]) -> bytes:
    line = member_line(kind, data)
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


def rewrite_references(value: Any, mapping: dict[str, str]) -> Any:
    """Re-key every value in a structural reference payload.

    Object-specific callers protect exact body fields through the memory
    reference authority before entering this recursive walk. An installation
    with no native memory has nothing to re-key, so the empty mapping returns
    without walking.
    """
    if not mapping:
        return value
    if isinstance(value, str):
        if value in mapping:
            return mapping[value]
        return CONVERTED_REFERENCE.sub(
            lambda match: mapping.get(match.group(0), match.group(0)),
            value,
        )
    if isinstance(value, list):
        return [rewrite_references(item, mapping) for item in value]
    if isinstance(value, tuple):
        return tuple(rewrite_references(item, mapping) for item in value)
    if isinstance(value, dict):
        out: dict[Any, Any] = {}
        for key, item in value.items():
            rewritten_key = mapping.get(key, key) if isinstance(key, str) else key
            out[rewritten_key] = rewrite_references(item, mapping)
        return out
    return value


def rewrite_record_references(
    payload: dict[str, Any],
    mapping: dict[str, str],
) -> dict[str, Any]:
    """Re-key one record, holding its own bodies out of the rewrite.

    A record's bodies are its canonical ``content`` and every alternate
    phrasing preserved beside it. The exemption belongs to those exact fields,
    not to any nested key that happens to share their name, so it is applied
    here rather than inside the recursive walk.
    """
    if not mapping:
        return payload
    structural = dict(payload)
    has_content = 'content' in structural
    content = structural.pop('content', None)
    has_metadata = 'metadata' in structural
    metadata = structural.pop('metadata', None)
    rewritten = rewrite_references(structural, mapping)
    if has_content:
        rewritten['content'] = content
    if has_metadata:
        rewritten['metadata'] = map_record_metadata_references(
            metadata,
            lambda value: rewrite_references(value, mapping),
        )
    return rewritten


def rewrite_event_references(
    payload: dict[str, Any],
    mapping: dict[str, str],
) -> dict[str, Any]:
    """Re-key one event while preserving an annotation's exact note text."""

    if not mapping:
        return payload
    structural = dict(payload)
    has_metadata = 'metadata' in structural
    metadata = structural.pop('metadata', None)
    rewritten = rewrite_references(structural, mapping)
    if has_metadata:
        rewritten['metadata'] = map_event_metadata_references(
            payload.get('event_type'),
            metadata,
            lambda value: rewrite_references(value, mapping),
        )
    return rewritten


def scrub_converted_references(value: Any, unavailable: set[str]) -> Any:
    """Remove transfer-rekeyable references whose referent no longer exists."""

    if not unavailable:
        return value
    if isinstance(value, str):
        if value in unavailable:
            return _DROP_CONVERTED_REFERENCE
        return CONVERTED_REFERENCE.sub(
            lambda match: (
                _UNAVAILABLE_REFERENCE_TEXT
                if match.group(0) in unavailable
                else match.group(0)
            ),
            value,
        )
    if isinstance(value, list):
        out: list[Any] = []
        for item in value:
            rewritten = scrub_converted_references(item, unavailable)
            if rewritten is not _DROP_CONVERTED_REFERENCE:
                out.append(rewritten)
        return out
    if isinstance(value, tuple):
        return tuple(scrub_converted_references(list(value), unavailable))
    if isinstance(value, dict):
        out: dict[Any, Any] = {}
        for key, item in value.items():
            rewritten_key = (
                scrub_converted_references(key, unavailable)
                if isinstance(key, str)
                else key
            )
            if rewritten_key is _DROP_CONVERTED_REFERENCE:
                continue
            rewritten = scrub_converted_references(item, unavailable)
            if rewritten is not _DROP_CONVERTED_REFERENCE:
                if rewritten_key in out and rewritten_key != key:
                    raise TransferRefusal(
                        'source_state_inconsistent',
                        'reference removal would collapse two structured fields',
                        repair=REPAIR_DOCTOR,
                    )
                out[rewritten_key] = rewritten
        return out
    return value


def scrub_record_converted_references(
    payload: dict[str, Any],
    unavailable: set[str],
) -> dict[str, Any]:
    """Scrub unavailable converted refs without touching record bodies."""

    if not unavailable:
        return payload
    structural = dict(payload)
    has_content = 'content' in structural
    content = structural.pop('content', None)
    has_metadata = 'metadata' in structural
    metadata = structural.pop('metadata', None)
    rewritten = scrub_converted_references(structural, unavailable)
    if not isinstance(rewritten, dict):
        raise TransferRefusal('payload_invalid', 'record reference scrubbing lost its object')
    if has_content:
        rewritten['content'] = content
    if has_metadata:
        rewritten['metadata'] = map_record_metadata_references(
            metadata,
            lambda value: scrub_converted_references(value, unavailable),
        )
    return rewritten


def scrub_event_converted_references(
    payload: dict[str, Any],
    unavailable: set[str],
) -> dict[str, Any]:
    """Scrub unavailable converted refs without touching an annotation body."""

    if not unavailable:
        return payload
    structural = dict(payload)
    has_metadata = 'metadata' in structural
    metadata = structural.pop('metadata', None)
    rewritten = scrub_converted_references(structural, unavailable)
    if not isinstance(rewritten, dict):
        raise TransferRefusal('payload_invalid', 'event reference scrubbing lost its object')
    if has_metadata:
        rewritten['metadata'] = map_event_metadata_references(
            payload.get('event_type'),
            metadata,
            lambda value: scrub_converted_references(value, unavailable),
        )
    return rewritten


def _imported_references(value: Any) -> set[str]:
    """Find source-owned identities in structural data only."""

    found: set[str] = set()
    if isinstance(value, str):
        found.update(_IMPORTED_REFERENCE.findall(value))
    elif isinstance(value, dict):
        for key, item in value.items():
            if isinstance(key, str):
                found.update(_IMPORTED_REFERENCE.findall(key))
            found.update(_imported_references(item))
    elif isinstance(value, list | tuple | set):
        for item in value:
            found.update(_imported_references(item))
    return found


def _record_imported_residue(payload: dict[str, Any]) -> set[str]:
    structural = dict(payload)
    structural.pop('content', None)
    metadata = structural.pop('metadata', None)
    found = _imported_references(structural)

    def _collect(value: Any) -> Any:
        found.update(_imported_references(value))
        return value

    map_record_metadata_references(metadata, _collect)
    return found


def _event_imported_residue(payload: dict[str, Any]) -> set[str]:
    structural = dict(payload)
    metadata = structural.pop('metadata', None)
    found = _imported_references(structural)

    def _collect(value: Any) -> Any:
        found.update(_imported_references(value))
        return value

    map_event_metadata_references(payload.get('event_type'), metadata, _collect)
    return found


def _refuse_imported_residue(payload: dict[str, Any], *, kind: str) -> None:
    residue = (
        _record_imported_residue(payload)
        if kind == MEMBER_RECORD
        else _event_imported_residue(payload)
        if kind == MEMBER_EVENT
        else _imported_references(payload)
    )
    if residue:
        raise TransferRefusal(
            'source_state_inconsistent',
            f'a {kind} retains source-owned memory that was not converted',
            repair=REPAIR_DOCTOR,
        )


def host_fields_in(value: Any) -> set[str]:
    """Every host-local field name still present anywhere in one payload."""
    found: set[str] = set()
    if isinstance(value, dict):
        for key, item in value.items():
            if isinstance(key, str) and key in HOST_FIELDS:
                found.add(key)
            found.update(host_fields_in(item))
    elif isinstance(value, list | tuple):
        for item in value:
            found.update(host_fields_in(item))
    return found


def _refuse_host_fields(payload: dict[str, Any], subject: str) -> None:
    leaked = host_fields_in(payload)
    if leaked:
        raise TransferRefusal(
            'payload_invalid',
            f'{subject} carries the source machine\'s own state '
            f'({", ".join(sorted(leaked))})',
            repair=REPAIR_SYNC_STATUS,
        )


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

    def __init__(self, *, request_id: str | None = None) -> None:
        self.request_id = request_id
        self.record_ids: set[str] = set()
        self.incarnations: dict[str, str] = {}
        self.incarnation_ids: set[str] = set()
        self.record_count = 0
        self.converted_count = 0
        self.converted_record_ids: set[str] = set()
        self.newly_converted_record_ids: set[str] = set()
        self.native_records_this_request = 0
        self.combined_native_duplicates_this_request = 0
        self._request_conversion_targets: set[str] = set()
        self.event_ids: set[str] = set()
        self.event_count = 0
        self.edge_ids: set[str] = set()
        self.edge_count = 0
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
        if kind == MEMBER_RECORD:
            return self._observe_record(data)
        if kind == MEMBER_EVENT:
            return self._observe_event(data)
        return self._observe_edge(data)

    def _observe_record(self, data: dict[str, Any]) -> Any:
        from daecore.evidence_identity import EvidenceIdentityError
        from daecore.memory.continuity_provenance import CONTINUITY_TRANSFER_SUBTYPE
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
        if record.origin is Origin.IMPORTED:
            raise TransferRefusal(
                'payload_invalid',
                'imported source-owned memory cannot be published into an '
                'installation that has no source for it; native memory is '
                'converted to owned memory before it is offered',
                repair=REPAIR_SYNC_STATUS,
            )
        _refuse_host_fields(data, 'a record')
        _refuse_imported_residue(data, kind=MEMBER_RECORD)
        if record.id in self.record_ids:
            raise TransferRefusal('payload_invalid', 'duplicate record identity')
        if record.incarnation_id in self.incarnation_ids:
            raise TransferRefusal('payload_invalid', 'duplicate record incarnation')
        self.record_ids.add(record.id)
        self.incarnation_ids.add(record.incarnation_id)
        self.incarnations[record.id] = record.incarnation_id
        self._add_facts(2)
        self.record_count += 1
        if record.origin_subtype == CONTINUITY_TRANSFER_SUBTYPE:
            self.converted_count += 1
            self.converted_record_ids.add(record.id)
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
        _refuse_host_fields(data, 'an event')
        _refuse_imported_residue(data, kind=MEMBER_EVENT)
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
        self._observe_request_conversion_event(event)
        refs = SqlcipherBackend._event_references_from_payload(data)
        for target in refs:
            self._pending_event_refs.append((event.event_id, 'record', target))
            self._add_facts()
        return event

    def _observe_request_conversion_event(self, event: Any) -> None:
        """Account for one request-bound conversion event from its exact identity."""

        from daecore.memory.schema import MemoryEventType
        from daecore.transfer.convert import (
            CONTINUITY_NATIVE_RECORDS_KEY,
            absorbed_native_event_id,
            converted_creation_event_id,
        )

        raw_count = (event.metadata or {}).get(CONTINUITY_NATIVE_RECORDS_KEY)
        if raw_count is None:
            return
        if type(raw_count) is not int or raw_count < 1:
            raise TransferRefusal(
                'payload_invalid',
                'a continuity-transfer event has an invalid native-record count',
            )
        if self.request_id is None:
            return
        if event.event_type is MemoryEventType.CREATED:
            expected = converted_creation_event_id(
                self.request_id,
                event.record_id,
                raw_count,
            )
            if event.event_id != expected:
                return  # a preserved event from an earlier transfer
            if event.record_id not in self.converted_record_ids:
                raise TransferRefusal(
                    'payload_invalid',
                    'a request-bound conversion event names memory without the '
                    'continuity-transfer producer',
                )
            combined = raw_count - 1
            self.newly_converted_record_ids.add(event.record_id)
        elif event.event_type is MemoryEventType.REINFORCED:
            expected = absorbed_native_event_id(
                self.request_id,
                event.record_id,
                raw_count,
            )
            if event.event_id != expected:
                return  # a preserved event from an earlier transfer
            if (event.metadata or {}).get('lifecycle_credit') is not False:
                raise TransferRefusal(
                    'payload_invalid',
                    'native-memory absorption must carry no lifecycle credit',
                )
            combined = raw_count
        else:
            return
        if event.record_id in self._request_conversion_targets:
            raise TransferRefusal(
                'payload_invalid',
                'one memory has more than one conversion event for this request',
            )
        self._request_conversion_targets.add(event.record_id)
        self.native_records_this_request += raw_count
        self.combined_native_duplicates_this_request += combined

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
        _refuse_imported_residue(data, kind=MEMBER_EDGE)
        if edge.source_id == edge.target_id:
            raise TransferRefusal(
                'payload_invalid',
                'a relationship cannot name one memory as both of its endpoints',
                repair=REPAIR_DOCTOR,
            )
        if edge.id in self.edge_ids:
            raise TransferRefusal('payload_invalid', 'duplicate relationship identity')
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

    def published_counts(self) -> dict[str, int]:
        """What the destination reads back from its own store after publishing.

        ``converted_records`` counts published memory carrying the
        continuity-transfer producer. That is every memory that came from some
        previous device's native memory, not only the ones this transfer
        converted -- a record converted on an earlier move is ordinary owned
        memory here and travels again as one. The split between preserved and
        newly converted is a source fact, and lives in the manifest.
        """
        return {
            'records': self.record_count,
            'converted_records': self.converted_count,
            'events': self.event_count,
            'edges': self.edge_count,
        }

    def require_counts(self, manifest_counts: dict[str, int]) -> None:
        """Prove the members are exactly the population the manifest offered.

        The request-bound CREATED/REINFORCED identities also bind the number of
        native rows folded by this move. That makes the preserved/converted/
        combined split independently reproducible from the members instead of
        trusting related counters authored by the source.
        """
        observed = self.published_counts()
        offered = {
            key: int(manifest_counts[key]) for key in ('records', 'events', 'edges')
        }
        if {key: observed[key] for key in offered} != offered:
            raise TransferRefusal(
                'count_mismatch',
                'member counts do not match the manifest',
            )
        exact = {
            'preserved_records': self.record_count - len(self.newly_converted_record_ids),
            'converted_native_records': self.native_records_this_request,
            'combined_native_duplicates': self.combined_native_duplicates_this_request,
        }
        claimed = {key: int(manifest_counts[key]) for key in exact}
        if claimed != exact:
            raise TransferRefusal(
                'count_mismatch',
                'the manifest conversion counts do not match its request-bound events',
            )


__all__ = [
    'CONVERTED_REFERENCE',
    'HOST_FIELDS',
    'MEMBER_EDGE',
    'MEMBER_EVENT',
    'MEMBER_ORDER',
    'MEMBER_RECORD',
    'REPAIR_DOCTOR',
    'REPAIR_SYNC_STATUS',
    'ChunkPacker',
    'MemberValidator',
    'decode_member',
    'encode_member',
    'host_fields_in',
    'iter_member_lines',
    'member_line',
    'rewrite_event_references',
    'rewrite_record_references',
    'rewrite_references',
    'scrub_converted_references',
    'scrub_event_converted_references',
    'scrub_record_converted_references',
]
