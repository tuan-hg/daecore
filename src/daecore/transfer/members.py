"""Member serialization, chunk packing, and payload validation.

One snapshot is an ordered JSON-lines stream of exclusion authority, records and events,
packed into chunks that never split a line. Everything on the
wire describes Daecore-owned memory or completed exclusion decisions. The source converts its native mirrors before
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
from datetime import datetime
from typing import Any

from daecore.memory.canonical.reference_cleanup import (
    map_citation_references,
    map_event_metadata_references,
    map_record_metadata_references,
)
from daecore.memory.records.continuity_provenance import CONTINUITY_NATIVE_RECORDS_KEY
from daecore.transfer.contracts import (
    MAX_CHUNK_BYTES,
    MAX_MEMBER_BYTES,
    MAX_VALIDATION_FACTS,
    TransferRefusal,
    absorbed_native_event_id,
    bounded_json_loads,
    converted_creation_event_id,
)

MEMBER_RECORD = 'record'
MEMBER_EVENT = 'event'
MEMBER_EXCLUSION_FAMILY = 'exclusion_family'
MEMBER_EXCLUSION = 'exclusion'
MEMBER_CANCELLATION = 'cancellation'
MEMBER_ORDER = (MEMBER_EXCLUSION_FAMILY, MEMBER_EXCLUSION, MEMBER_CANCELLATION, MEMBER_RECORD, MEMBER_EVENT)

# Reserved native-import metadata about the old machine. Common domain names
# such as ``source_path`` are intentionally absent: an owned record may use
# them in its own evidence without granting native-source authority. Converted
# records and events are built from explicit allowed shapes before this guard.
HOST_FIELDS = frozenset({
    '_daecore_chunk_count',
    '_daecore_chunk_hash',
    '_daecore_chunk_index',
    '_daecore_content_hash',
    '_daecore_header_length',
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
    '_daecore_source_id',
    '_daecore_source_kind',
    '_daecore_source_path',
    '_daecore_source_relative_path',
    '_daecore_source_uid',
})

REPAIR_DOCTOR = 'daecore doctor --verbose'
REPAIR_SOURCES = 'daecore sources'

# Only imported identities change when native memory becomes owned memory.
_IMPORTED_REFERENCE = re.compile(
    r'(?<![A-Za-z0-9_])imp_[0-9a-f]{64}(?![0-9a-f])'
)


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


def exclusion_members(exclusions):
    """Comparison material travels only inside authenticated encrypted chunks."""
    for family, key in sorted(exclusions.families.items()):
        yield MEMBER_EXCLUSION_FAMILY, {'family_id': family, 'comparison_key': key.hex()}
    for _identity, proof in sorted(exclusions.proofs.items()):
        yield MEMBER_EXCLUSION, proof.to_dict()
    for _identity, decision in sorted(exclusions.cancellations.items()):
        yield MEMBER_CANCELLATION, decision.to_dict()


def decode_member(line: bytes) -> tuple[str, dict[str, Any]]:
    if len(line) > MAX_MEMBER_BYTES:
        raise TransferRefusal('limit_exceeded', 'one member exceeds the member size limit')
    payload = bounded_json_loads(
        line,
        code='payload_invalid',
        subject='a member',
    )
    if (not isinstance(payload, dict) or not isinstance(payload.get('member'), str)
            or set(payload) != {'member', payload['member']}):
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
        return _IMPORTED_REFERENCE.sub(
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
    has_citations = 'citations' in structural
    citations = structural.pop('citations', None)
    rewritten = rewrite_references(structural, mapping)
    if has_content:
        rewritten['content'] = content
    # A document citation travels exactly as written, the target it names
    # included; only a citation of owned memory follows that memory's new id.
    if has_metadata:
        rewritten['metadata'] = map_record_metadata_references(
            metadata,
            lambda value: rewrite_references(value, mapping),
            carried=True,
        )
    if has_citations:
        rewritten['citations'] = map_citation_references(
            citations, lambda value: rewrite_references(value, mapping), carried=True,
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
            carried=True,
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
    """Source-owned identities a record still names structurally.

    A citation of mirrored memory is not residue: it travels whole with the
    locator into its note file, the target it names included.
    """
    structural = dict(payload)
    structural.pop('content', None)
    metadata = structural.pop('metadata', None)
    citations = structural.pop('citations', None)
    found = _imported_references(structural)

    def _collect(value: Any) -> Any:
        found.update(_imported_references(value))
        return value

    map_record_metadata_references(metadata, _collect, carried=True)
    map_citation_references(citations, _collect, carried=True)
    return found


def _event_imported_residue(payload: dict[str, Any]) -> set[str]:
    structural = dict(payload)
    metadata = structural.pop('metadata', None)
    found = _imported_references(structural)

    def _collect(value: Any) -> Any:
        found.update(_imported_references(value))
        return value

    map_event_metadata_references(payload.get('event_type'), metadata, _collect, carried=True)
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
            repair=REPAIR_SOURCES,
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


def _required_references(kind, data):
    """Unavailable successor hints travel without pretending their body exists."""
    from daecore.memory.canonical.reference_cleanup import (
        owned_event_references,
        owned_record_references,
    )
    from daecore.memory.records.succession import ERASURE_SUCCESSION_KEY, SUCCESSION_KEY

    if kind == MEMBER_RECORD:
        route = data.get(SUCCESSION_KEY)
        if isinstance(route, dict) and route.get('state') == 'unavailable':
            data = {key: value for key, value in data.items() if key not in {SUCCESSION_KEY, 'superseded_by'}}
        return owned_record_references(data)
    metadata = data.get('metadata') or {}
    route = metadata.get(ERASURE_SUCCESSION_KEY)
    if isinstance(route, dict) and route.get('state') == 'unavailable':
        data = {**data, 'metadata': {key: value for key, value in metadata.items() if key != ERASURE_SUCCESSION_KEY}}
    return owned_event_references(data)


class MemberValidator:
    """Streaming validation of one member sequence with closure checks.

    Feed members in order through :meth:`observe`; call :meth:`finish` once.
    The validator keeps bounded identities, references and the latest retained
    date per record for publication's clock check.
    """

    def __init__(self, *, request_id: str | None = None) -> None:
        self.request_id = request_id
        self.exclusion_families: dict[str, bytes] = {}
        self.exclusion_proofs: dict[str, Any] = {}
        self.cancellations: dict[str, Any] = {}
        self.record_ids: set[str] = set()
        self.incarnations: dict[str, str] = {}
        self.record_latest_at: dict[str, datetime] = {}
        self.succession_nodes: dict[str, Any] = {}
        self.succession_references: set[tuple[str, str]] = set()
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
        from daecore.memory.records.succession import succession_instances

        stage = MEMBER_ORDER.index(kind)
        if stage < self._stage:
            raise TransferRefusal('payload_invalid', 'members are not in the canonical order')
        self._stage = stage
        if kind in {MEMBER_EXCLUSION_FAMILY, MEMBER_EXCLUSION, MEMBER_CANCELLATION}:
            self._observe_exclusion(kind, data)
            self._add_facts()
            return data
        if kind == MEMBER_RECORD:
            record = self._observe_record(data)
            self.record_latest_at[record.id] = max(
                record.created_at, record.updated_at,
                record.invalid_at or record.created_at,
            )
            self._add_facts()
            item = record
        else:
            item = self._observe_event(data)
            self.record_latest_at[item.record_id] = max(self.record_latest_at[item.record_id], item.created_at)
        references = succession_instances(data, event=kind == MEMBER_EVENT) - self.succession_references
        self._add_facts(len(references))
        self.succession_references.update(references)
        return item

    def _observe_exclusion(self, kind: str, data: dict) -> None:
        from daecore.memory.records.cancellation import Cancellation
        from daecore.memory.records.exclusion_identity import comparison_family_id
        from daecore.memory.records.exclusions import ExclusionProof

        try:
            if kind == MEMBER_EXCLUSION_FAMILY:
                if set(data) != {'family_id', 'comparison_key'}:
                    raise ValueError('invalid exclusion family fields')
                encoded = data['comparison_key']
                if not isinstance(encoded, str) or re.fullmatch('[0-9a-f]{64}', encoded) is None:
                    raise ValueError('invalid comparison key')
                key = bytes.fromhex(encoded)
                family = comparison_family_id(key)
                if family != data['family_id'] or family in self.exclusion_families:
                    raise ValueError('invalid or duplicate comparison family')
                self.exclusion_families[family] = key
            elif kind == MEMBER_CANCELLATION:
                decision = Cancellation.from_dict(data)
                if decision.correction_id in self.cancellations:
                    raise ValueError('duplicate cancellation decision')
                self.cancellations[decision.correction_id] = decision
                self._add_facts(len(decision.participants) + len(decision.references) + len(decision.owned_event_ids)
                                + len(decision.incoming_before) + sum(1 + len(audit.dependencies) for audit in decision.audits))
            else:
                proof = ExclusionProof.from_dict(data)
                if (proof.origin == 'forget' and proof.family_id not in self.exclusion_families
                        or proof.fingerprint in self.exclusion_proofs):
                    raise ValueError('missing family or duplicate exclusion')
                self.exclusion_proofs[proof.fingerprint] = proof
                self._add_facts(sum(1 + len(binding.comparisons) for binding in proof.dependencies))
        except (TypeError, ValueError, KeyError) as exc:
            raise TransferRefusal('payload_invalid', 'an exclusion authority member does not validate') from exc

    def exclusions(self):
        from daecore.memory.records.exclusions import Exclusions

        return Exclusions(self.exclusion_families, self.exclusion_proofs.values(), self.cancellations.values())

    @property
    def has_exclusion_authority(self):
        """Zero-removal cancellations still carry an irreversible decision."""
        return bool(self.exclusion_proofs or self.cancellations)

    def _observe_record(self, data: dict[str, Any]) -> Any:
        from daecore.evidence_identity import EvidenceIdentityError
        from daecore.memory.records.continuity_provenance import CONTINUITY_TRANSFER_SUBTYPE
        from daecore.memory.records.contracts import (
            ANNOTATIONS_KEY,
            ANNOTATIONS_STALE_KEY,
        )
        from daecore.memory.records.coordinates import Origin
        from daecore.memory.records.schema import MemoryRecord
        from daecore.memory.records.succession import SuccessionNode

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
                'a record does not validate',
                repair=REPAIR_DOCTOR,
            ) from exc
        if record.origin is Origin.IMPORTED:
            raise TransferRefusal(
                'payload_invalid',
                'imported source-owned memory cannot be published into an '
                'installation that has no source for it; native memory is '
                'converted to owned memory before it is offered',
                repair=REPAIR_SOURCES,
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
        self.succession_nodes[record.id] = SuccessionNode.from_record(record)
        self._add_facts(3)
        self.record_count += 1
        if record.origin_subtype == CONTINUITY_TRANSFER_SUBTYPE:
            self.converted_count += 1
            self.converted_record_ids.add(record.id)
        refs = _required_references(MEMBER_RECORD, data) - {record.id}
        if refs:
            self._pending_owned_refs[record.id] = refs
            self._add_facts(len(refs))
        if record.superseded_by and record.succession.state != 'unavailable':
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
        from daecore.memory.records.schema import MemoryEvent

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
                'an event does not validate',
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
        # Owned memory must travel with what names it. A citation of mirrored
        # memory names the note file it was written against, which stays behind.
        refs = _required_references(MEMBER_EVENT, data)
        for target in refs:
            self._pending_event_refs.append((event.event_id, 'record', target))
            self._add_facts()
        return event

    def _observe_request_conversion_event(self, event: Any) -> None:
        """Account for one request-bound conversion event from its exact identity."""

        from daecore.memory.records.contracts import MemoryEventType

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

    # -- closure -------------------------------------------------------------

    def finish(self) -> None:
        exclusions = self.exclusions()
        if {proof.family_id for proof in exclusions.proofs.values() if proof.family_id is not None} != exclusions.families.keys():
            raise TransferRefusal('payload_invalid', 'a comparison family has no exclusion proofs')
        if any(exclusions.matching(identity, incarnation) for identity, incarnation in self.incarnations.items()):
            raise TransferRefusal('source_state_inconsistent', 'the source offered an instance it permanently excluded')
        if any(exclusions.matching(identity) for identity in self.newly_converted_record_ids):
            raise TransferRefusal('source_state_inconsistent', 'the source automatically recreated forgotten memory')
        for owner, node in self.succession_nodes.items():
            route = node.succession
            if (route is not None and route.state == 'successor'
                    and self.incarnations.get(route.target_id) != route.target_incarnation_id):
                raise TransferRefusal(
                    'source_state_inconsistent',
                    f'record {owner} has a replacement from a different saved instance',
                    repair=REPAIR_DOCTOR,
                )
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
            key: int(manifest_counts[key]) for key in ('records', 'events')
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
            'exclusion_families': len(self.exclusion_families),
            'exclusion_markers': len(self.exclusion_proofs),
            'cancellations': len(self.cancellations),
        }
        claimed = {key: int(manifest_counts[key]) for key in exact}
        if claimed != exact:
            raise TransferRefusal(
                'count_mismatch',
                'the manifest conversion counts do not match its request-bound events',
            )


__all__ = [
    'HOST_FIELDS',
    'MEMBER_EVENT',
    'MEMBER_EXCLUSION',
    'MEMBER_EXCLUSION_FAMILY',
    'MEMBER_ORDER',
    'MEMBER_RECORD',
    'REPAIR_DOCTOR',
    'REPAIR_SOURCES',
    'ChunkPacker',
    'MemberValidator',
    'decode_member',
    'encode_member',
    'exclusion_members',
    'host_fields_in',
    'iter_member_lines',
    'member_line',
    'rewrite_event_references',
    'rewrite_record_references',
    'rewrite_references',
]
