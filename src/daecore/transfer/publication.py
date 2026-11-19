"""Prepare and publish saved memories from a validated export file, then verify them in a fresh process."""
from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from daecore import file_probe, term
from daecore.memory.records.correction_history.undone_effects import UndoneEffects
from daecore.transfer import verification
from daecore.transfer.contracts import (
    PUBLICATION_RECEIPT_SCHEMA_VERSION,
    TransferError,
    TransferRefusal,
)
from daecore.transfer.export_payload import ExportManifest
from daecore.transfer.import_job import ImportJob
from daecore.transfer.members import (
    MEMBER_CORRECTION,
    MEMBER_EVENT,
    MEMBER_RECORD,
    REPAIR_DOCTOR,
    MemberValidator,
    decode_member,
)
from daecore.transfer.receipt import (
    identity_sha256,
    update_json_digest,
)

Progress = Callable[[str, str], None]
REPAIR_STATUS = 'daecore status'
REPAIR_ABSORB = 'daecore add <repository>'
CLOCK_SKEW_TOLERANCE = timedelta(hours=24)


def _staged_members(state: ImportJob) -> Iterator[tuple[str, dict[str, Any]]]:
    for line in state.member_lines():
        yield decode_member(line)


def _plan_admission(
    validator: MemberValidator,
    erasure: Any,
) -> set[str]:
    """Decide, from identities alone, which members the destination admits."""
    refused: set[str] = set()
    if erasure.marker_count:
        for record_id, incarnation in validator.incarnations.items():
            # Exact-incarnation markers govern every incoming record. The
            # identity-only marker prevents forgotten words from re-entering
            # through native conversion on this or any earlier transfer hop.
            # Ordinary authored owned memory still moves under explicit
            # operator approval; continuity-derived memory remains fenced.
            if erasure.is_refused(record_id, incarnation) or (
                record_id in validator.converted_record_ids
                and erasure.is_identity_refused(record_id)
            ):
                refused.add(record_id)
    # Validation already proved every owned reference belongs to this snapshot.
    # Only refused identities can become unavailable; no second payload scan or
    # competing reference set is needed before scrubbing surviving members.
    return refused


@dataclass
class _Published:
    record_ids: list[str]
    current_ids: list[str]
    counts: dict[str, int]
    _record_digest: Any = field(default_factory=hashlib.sha256, repr=False)
    _event_digest: Any = field(default_factory=hashlib.sha256, repr=False)
    _correction_digest: Any = field(default_factory=hashlib.sha256, repr=False)

    def observe(self, kind: str, payload: dict[str, Any]) -> None:
        digest = {
            'record': self._record_digest,
            'event': self._event_digest,
            'correction': self._correction_digest,
        }[kind]
        update_json_digest(digest, payload)

    def payload_digests(self) -> tuple[str, str, str]:
        return (
            self._record_digest.hexdigest(),
            self._event_digest.hexdigest(),
            self._correction_digest.hexdigest(),
        )


@dataclass
class _Arrival:
    """The arrival identity and time for memories added to this device."""

    at: datetime
    export_id: str


class SourceClockSkewRefusal(TransferRefusal):
    """A source clock refusal with a content-free refusal and separately rendered operator text."""

    def __init__(self, horizon: datetime, now: datetime) -> None:
        self.horizon, self.now = horizon, now
        super().__init__('source_clock_skew', self.describe())

    def describe(self, show: Callable[[datetime], str] | None = None) -> str:
        from daecore.time_utils import format_time

        show = show or format_time
        return (
            f'the exporting device dates this memory {show(self.horizon)}, which is '
            f'ahead of this device ({show(self.now)}) by more than '
            f'{CLOCK_SKEW_TOLERANCE}. Check both devices\' clocks. Saved '
            'timestamps are unchanged by a clock correction; they require '
            'review or waiting until they fall within the tolerance before '
            'retrying. No memories were added'
        )


def _plan_arrival(validator: MemberValidator, refused: set[str], *, now: datetime, export_id: str) -> _Arrival:
    """Check retained dates collected during validation for admitted memory.

    Refuse a memory dated beyond the importing device's clock tolerance. Rewriting
    stored timestamps would change the history authenticated by the export file
    and the order checked by the fresh-process verifier. Adjusting the device's
    clock alone does not repair a timestamp that has already been saved.
    """
    horizon = max((at for record_id, at in validator.record_latest_at.items()
                   if record_id not in refused), default=now)
    if horizon > now + CLOCK_SKEW_TOLERANCE:
        raise SourceClockSkewRefusal(horizon, now)
    return _Arrival(at=now, export_id=export_id)


def _arrival_event(record: Any, arrival: _Arrival) -> Any:
    from daecore.memory.records.annotations import active_annotations
    from daecore.memory.records.contracts import MemoryEventType
    from daecore.memory.records.schema import MemoryEvent

    return MemoryEvent(
        record_id=record.id,
        event_type=MemoryEventType.ARRIVED,
        created_at=arrival.at,
        event_id='evt_' + hashlib.sha256(
            f'daecore.transfer.arrival.v1\0{arrival.export_id}\0{record.id}\0{record.incarnation_id}'.encode()
        ).hexdigest(),
        reason='added from an export file',
        metadata={
            'lifecycle_credit': record.is_current, 'current': record.is_current,
            'tier_mode': record.tier_mode.value,
            # The notes as received: their times come from the source's clock,
            # while a note written or edited here has a new revision.
            'carried_notes': sorted(note['revision'] for note in active_annotations(record)),
        },
    )


def _anchor_here(record: Any, arrival: _Arrival) -> None:
    """Record receipt and re-anchor a current revision's local lifecycle.

    The record keeps the creation instant it was written at -- that is what it
    means, and what history reads -- while dormancy runs from arrival. Long
    retention it had earned is left behind with the deliveries that proved it.
    """
    from daecore.memory.records.lifecycle import materialize_lifecycle
    from daecore.transfer.convert import arrival_is_due

    if not arrival_is_due(record.origin):
        return
    event = _arrival_event(record, arrival)
    materialize_lifecycle(
        record,
        events=[event], undone=UndoneEffects(),
        now=arrival.at,
    )


def _raw_members(state):
    from daecore.memory.canonical.correction_transfer import TransferredCorrection
    from daecore.memory.records.schema import MemoryEvent, MemoryRecord

    factories = {MEMBER_RECORD: MemoryRecord, MEMBER_EVENT: MemoryEvent, MEMBER_CORRECTION: TransferredCorrection}
    for kind, payload in _staged_members(state):
        yield kind, factories[kind].from_dict(payload)


def _arriving_members(store, arrival, arrival_ids):
    """Insert local arrivals after retained events, before the decisions that reference them."""
    from daecore.transfer.convert import arrival_is_due

    arrivals = []
    for kind, item in store.database.iter_transfer_snapshot():
        if kind == 'meta':
            continue
        if kind == MEMBER_RECORD:
            _anchor_here(item, arrival)
            if arrival_is_due(item.origin):
                event = _arrival_event(item, arrival)
                arrivals.append((MEMBER_EVENT, event))
                if arrival_ids is not None:
                    arrival_ids.add(event.event_id)
        elif kind == MEMBER_CORRECTION and arrivals:
            yield from arrivals
            arrivals.clear()
        yield kind, item
    yield from arrivals


def _candidate_members(store, published, arrival, *, arrival_ids=None):
    from daecore.memory.records.continuity_provenance import CONTINUITY_TRANSFER_SUBTYPE

    published.counts = {'records': 0, 'converted_records': 0, 'events': 0, 'corrections': 0}
    for kind, item in _arriving_members(store, arrival, arrival_ids):
        published.counts[kind + 's'] += 1
        if kind == MEMBER_RECORD:
            published.record_ids.append(item.id)
            if item.is_current:
                published.current_ids.append(item.id)
            if item.origin_subtype == CONTINUITY_TRANSFER_SUBTYPE:
                published.counts['converted_records'] += 1
        published.observe(kind, item.to_dict())
        yield kind, item


@dataclass(frozen=True)
class ValidatedPublicationSource:
    manifest: ExportManifest
    manifest_digest: str
    validator: MemberValidator


@dataclass(frozen=True)
class PublicationPlan:
    source: ValidatedPublicationSource
    erasure: Any
    refused: set[str]
    arrival: _Arrival


@dataclass(frozen=True)
class PreparedPublication(PublicationPlan):
    candidate: Any
    checked_sources: Any
    recovery_events: frozenset[str]
    expected: _Published


def validate_publication_source(state: ImportJob) -> ValidatedPublicationSource:
    if state.validation is None:
        raise TransferError('publication requires a fully validated export file')
    return ValidatedPublicationSource(state.manifest, state.manifest_digest, state.validation)


def plan_publication(config, *, home, state, master_key, source: ValidatedPublicationSource,
                     at: datetime, floor: int) -> PublicationPlan:
    """Decide what this installation's own forgets withhold, and check source dates, before cutover."""
    validator = source.validator
    _require_finished_undos(home, master_key=master_key)
    erasure = _destination_erasure(home, master_key=master_key, floor=floor)
    refused = _plan_admission(validator, erasure)
    arrival = _plan_arrival(validator, refused, now=at, export_id=state.manifest.export_id)
    return PublicationPlan(source, erasure, refused, arrival)


@contextmanager
def prepare_publication(config, *, home, state, master_key, plan: PublicationPlan):
    """Apply this installation's own forgets and undone corrections to an unpublished copy, and prove it.

    Convergence only proves the copy: its result is never written to this
    installation's ledger, so a failed publication always rolls back.
    """
    from daecore.memory.exclusion_recovery import SealedUndoConflict, converge_exclusions
    from daecore.memory.store import MemoryStore
    from daecore.operation_files import WorkArea
    from daecore.retrieval.build.source_selection import capture_sources
    from daecore.security.key_material import derive_memory_key
    from daecore.workspace.registry import load_registry

    source, erasure, refused, arrival = plan.source, plan.erasure, plan.refused, plan.arrival
    validator = source.validator
    registry = load_registry()
    if registry is None or not registry.enabled_workspaces():
        raise TransferRefusal('workspace_required', 'adding memories requires an enabled workspace on this device',
                              repair=REPAIR_ABSORB)
    with (capture_sources(config, registry) as sources,
          WorkArea(home).allocate('transfer-candidate', reason='import candidate is no longer in use',
                                  reference=state.manifest.export_id) as work,
          closing(MemoryStore(replace(config, memory_root=work.payload / 'memory'),
                              encryption_key=derive_memory_key(master_key))) as candidate):
        candidate.database.publish_transfer(_raw_members(state), erasure_generation=0)
        converged = erasure.exclusions

        def checked(result):
            nonlocal converged
            converged = result
            return 0  # The unpublished copy cannot claim destination authority.

        with sources.dependency_view() as (references, deadline):
            try:
                converge_exclusions(candidate, erasure.exclusions, source_references=references, deadline=deadline,
                                    admit=checked, converted_records=validator.converted_record_ids)
            except SealedUndoConflict as exc:
                raise TransferRefusal('sealed_undo_conflict', str(exc)) from exc
        # No pre-convergence arrival may become later work or grant attention to
        # the wrong revision. Validate the exact stream that will land instead.
        expected = _Published(record_ids=[], current_ids=[], counts={})
        admitted = MemberValidator()
        arrivals = set()
        with admitted.checking(work.payload):
            for kind, item in _candidate_members(candidate, expected, arrival, arrival_ids=arrivals):
                admitted.observe(kind, item.to_dict())
        recovered = admitted.event_ids - validator.event_ids - arrivals
        allowed = {decision.inverse_event_id(part) for decision in converged.cancellations.values()
                   for part in decision.participants}
        allowed.update(decision.inverse_event_id(decision.winner, effect='citations')
                       for decision in converged.cancellations.values() if decision.winner is not None)
        if not recovered <= allowed or set(expected.record_ids) != validator.record_ids - refused:
            raise TransferError('cancellation convergence changed an unowned member of the export file')
        expected_events = {event_id for event_id, (_, owner, _, _) in validator.timeline.items()
                           if owner not in refused}
        if admitted.event_ids - arrivals - recovered != expected_events:
            raise TransferError('cancellation convergence dropped retained memory history')
        yield PreparedPublication(source, erasure, refused, arrival, candidate, sources,
                                   frozenset(recovered), expected)


def complete_publication(
    config, *, home, state, master_key, journal_id, operation_id, prepared: PreparedPublication, report,
):
    """Publish the proven copy, rebuild the index and verify both; the ledger is only read."""
    from daecore.testing.crashpoints import crashpoint

    manifest, manifest_digest = prepared.source.manifest, prepared.source.manifest_digest
    erasure, refused = prepared.erasure, prepared.refused
    published = _publish_store(config, master_key=master_key, prepared=prepared, generation=erasure.generation)
    withheld = len(refused)
    report(
        'published',
        f'{term.count(published.counts["records"], "saved memory", "saved memories")} added'
        + (f', {withheld} withheld by this device’s forget decisions' if withheld else ''),
    )
    crashpoint('transfer-published-pre-index')

    index_chunk_count = _rebuild_index(config, checked_sources=prepared.checked_sources)
    report('indexed', f'{term.count(index_chunk_count, "chunk")} in the rebuilt index')
    crashpoint('transfer-indexed-pre-verify')

    record_payloads, event_payloads, correction_payloads = published.payload_digests()
    identity = {
        'schema_version': PUBLICATION_RECEIPT_SCHEMA_VERSION,
        'counts': dict(published.counts),
        'current_count': len(published.current_ids),
        'record_ids_sha256': identity_sha256(published.record_ids),
        'current_ids_sha256': identity_sha256(published.current_ids),
        'record_payloads_sha256': record_payloads,
        'event_payloads_sha256': event_payloads,
        'correction_payloads_sha256': correction_payloads,
        'index_memory_count': len(published.current_ids),
        'index_memory_ids_sha256': identity_sha256(published.current_ids),
        'exclusion_authority': _destination_erasure(home, master_key=master_key, floor=erasure.generation).exclusions.inventory(),
        'cancellation_recovery': {'events': len(prepared.recovery_events),
                                  'event_ids_sha256': identity_sha256(prepared.recovery_events)},
    }
    verification.verify_in_fresh_process(
        home,
        expected=identity,
        payload_bytes=manifest.total_bytes,
    )
    report('verified', 'a fresh process read the same identities back')
    crashpoint('transfer-verified-pre-seal')

    result = {
        'export_id': manifest.export_id, 'manifest_digest': manifest_digest,
        'publication_identity': identity, 'erasure_withheld': withheld,
        'index_chunk_count': index_chunk_count, 'verified': True,
    }
    state.record_verified(result=result, operation_id=operation_id, journal_id=journal_id)
    crashpoint('transfer-sealed-pre-reopen')
    return result


def _require_finished_undos(home: Path, *, master_key: bytes) -> None:
    """Refuse before cutover while one of this installation's undos is unfinished.

    Memory is not served while an undo is pending, and publication never
    finishes one, so a copy published now could not be served.
    """
    from daecore.memory.canonical.erasure_ledger import (
        ErasureAuthority,
        ErasureAuthorityError,
        erasure_ledger_path,
    )

    if not file_probe.path_exists(erasure_ledger_path(home)):
        return
    try:
        with ErasureAuthority.open(home, master_key=master_key, read_only=True) as authority:
            pending = authority.pending_cancellations()
    except ErasureAuthorityError as exc:
        raise TransferRefusal('destination_not_ready', f'this device’s forget decisions cannot be read: {exc}',
                              repair=REPAIR_DOCTOR) from exc
    if pending:
        raise TransferRefusal(
            'destination_not_ready',
            'an undone correction on this device has not finished recovery, and memory '
            'is unavailable until recovery finishes. No memories were added',
            repair=REPAIR_DOCTOR,
        )


def _destination_erasure(home: Path, *, master_key: bytes, floor: int) -> Any:
    """Check the live ledger against the observed or just-published store generation."""
    from daecore.memory.canonical.erasure_ledger import ErasureAuthorityError, erasure_admission

    try:
        return erasure_admission(home, generation_floor=floor, master_key=master_key)
    except ErasureAuthorityError as exc:
        raise TransferRefusal(
            'destination_not_ready',
            f'this device’s forget decisions cannot be read: {exc}',
            repair=REPAIR_DOCTOR,
        ) from exc


def _publish_store(config, *, master_key, prepared, generation):
    from daecore.memory.canonical.database import CanonicalDatabase
    from daecore.memory.canonical.location import resolve_memory_store_location
    from daecore.security.key_material import derive_memory_key

    location = resolve_memory_store_location(config)
    with closing(CanonicalDatabase(location.store_dir, derive_memory_key(master_key), repo_root=location.repo_root)) as database:
        published = _Published(record_ids=[], current_ids=[], counts={})
        counts = database.publish_transfer(_candidate_members(prepared.candidate, published, prepared.arrival),
                                           erasure_generation=generation)
        if (counts != {key: published.counts[key] for key in ('records', 'events', 'corrections')}
                or published.counts != prepared.expected.counts
                or published.payload_digests() != prepared.expected.payload_digests()):
            raise TransferError('published payload differs from its checked candidate')
        return published


def _rebuild_index(config: Any, *, checked_sources) -> int:
    from daecore.retrieval.rebuild import rebuild_index
    from daecore.storage.index.generations import manual_build_priority
    from daecore.workspace.registry import load_registry

    registry = load_registry()
    if registry is None or not registry.enabled_workspaces():
        raise TransferRefusal(
            'workspace_required',
            'the workspaces on this device changed while memories were being added',
            repair=REPAIR_ABSORB,
        )
    with manual_build_priority('memory import'):
        # This operation owns store/index publication, never configuration.
        # Probe and exclude unavailable roots under its offline fence without
        # changing the destination's registry or granting catch-up completion.
        result = rebuild_index(config, registry, cold=True, persist_workspace_availability=False,
                               checked_sources=checked_sources)
    incomplete = result.get('publication_incomplete')
    if incomplete:
        raise TransferError(f'index publication did not complete: {incomplete}')
    return int(result.get('chunk_count', 0) or 0)
