"""Transactional publication of one received transfer into an empty destination.

Publication runs as the internal offline operation registered for continuity
transfer: the live receiver yields its admission, the publication operation
enters the installation's offline fence, journals everything it may change,
and either completes every step — canonical store, source-family state, the
derived index, a fresh-process verification, the sealed receipt — or rolls
the destination back to the exact emptiness it started from.
"""
from __future__ import annotations

import hashlib
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from daecore import exception_text, term
from daecore.time_utils import utc_now
from daecore.transfer import verification
from daecore.transfer.contracts import (
    PUBLICATION_JOURNAL_KIND,
    PUBLICATION_RECEIPT_SCHEMA_VERSION,
    TransferError,
    TransferManifest,
    TransferRecoveryRequired,
    TransferRefusal,
)
from daecore.transfer.members import (
    MEMBER_EVENT,
    MEMBER_RECORD,
    REPAIR_DOCTOR,
    REPAIR_SOURCES,
    MemberValidator,
    decode_member,
    iter_member_lines,
)
from daecore.transfer.receipt import (
    PublicationReceipt,
    encode_withheld_bitmap,
    identity_sha256,
    publication_identity_sha256,
    receipt_document,
    update_json_digest,
)
from daecore.transfer.recovery import (
    PUBLICATION_OPERATION_TYPE,
    ROLLBACK_FAMILY,
    restore_publication_targets,
    rollback_dir_path,
    snapshot_publication_targets,
)
from daecore.transfer.request import (
    PHASE_PUBLISHED,
    ReceiveRequestState,
    receipt_path,
    receipt_payload,
)

Progress = Callable[[str, str], None]

REPAIR_STATUS = 'daecore status'
REPAIR_ABSORB = 'daecore add <repository>'


def _silent(_stage: str, _detail: str) -> None:
    return None


# ---------------------------------------------------------------------------
# Preflight: emptiness across every canonical surface, and a workspace
# ---------------------------------------------------------------------------


def workspace_refusal() -> TransferRefusal | None:
    """Publication rebuilds the derived index, which needs one enabled workspace."""
    from daecore.workspace.registry import load_registry

    try:
        registry = load_registry()
    except ValueError as exc:
        return TransferRefusal(
            'destination_not_ready',
            f'the workspace registry cannot be read: {exc}',
            repair=REPAIR_DOCTOR,
        )
    if registry is None or not registry.enabled_workspaces():
        return TransferRefusal(
            'workspace_required',
            'received continuity is projected into the retrieval index, which '
            'needs at least one enabled registered workspace on this machine',
            repair=REPAIR_ABSORB,
        )
    return None


def destination_emptiness_refusal(config: Any) -> TransferRefusal | None:
    """Refuse unless every canonical surface a transfer publishes is empty.

    The canonical store may be absent or provisioned-but-empty. The native
    source ledger may hold only ``disconnected`` families, whose records are
    already gone. Permanent erasure markers are not emptiness violations: they
    are the destination's own authority and are honoured during publication.
    """
    from daecore.memory.canonical.errors import MemoryStoreIntegrityError
    from daecore.memory.consent import NativeConsentError, consent_state
    from daecore.memory.store import (
        EcsRequiredButUnavailableError,
        MemoryStore,
        StoreNotProvisionedError,
    )

    try:
        store = MemoryStore(config, create=False, recovery_ro=True)
    except StoreNotProvisionedError:
        store = None
    except EcsRequiredButUnavailableError as exc:
        return TransferRefusal(
            'destination_not_ready',
            f'the destination memory store cannot be opened: {exc}',
            repair=REPAIR_DOCTOR,
        )
    if store is not None:
        try:
            empty = store.backend.transfer_population_is_empty()
        except MemoryStoreIntegrityError as exc:
            return TransferRefusal(
                'destination_not_ready',
                f'the destination memory store cannot be read: {exc}',
                repair=REPAIR_DOCTOR,
            )
        finally:
            store.close()
        if not empty:
            return TransferRefusal(
                'destination_not_empty',
                'this installation already holds memory; continuity transfer '
                'publishes only into an empty destination',
                repair=REPAIR_STATUS,
            )
    try:
        ledger = consent_state()
    except NativeConsentError as exc:
        return TransferRefusal(
            'destination_not_ready',
            f'native-source consent cannot be read: {exc}',
            repair=REPAIR_SOURCES,
        )
    live = sorted(
        str(entry.get('source_ref'))
        for entry in ledger.values()
        if entry.get('lifecycle') != 'disconnected'
    )
    if live:
        return TransferRefusal(
            'destination_not_empty',
            'this installation already has native memory sources '
            f'({", ".join(live)}); continuity transfer publishes only into an '
            'empty destination',
            repair=REPAIR_SOURCES,
        )
    return None


# ---------------------------------------------------------------------------
# Member admission: erasure authority and reference scrubbing
# ---------------------------------------------------------------------------


def _staged_members(state: ReceiveRequestState) -> Iterator[tuple[str, dict[str, Any]]]:
    for line in iter_member_lines(payload for _index, _sha, payload in state.iter_chunks()):
        yield decode_member(line)


def payload_schema_refusal(manifest: TransferManifest) -> TransferRefusal | None:
    """The manifest must name exactly this runtime's payload and store schemas.

    A transfer never converts: an older or newer source is refused before a
    member is decoded, naming both sides so the operator updates the older
    installation instead of guessing.
    """
    from daecore.memory.canonical.store_schema import ENCRYPTED_SCHEMA_VERSION
    from daecore.schema_versions import MEMORY_SCHEMA_VERSION

    if (
        manifest.memory_schema_version != MEMORY_SCHEMA_VERSION
        or manifest.encrypted_schema_version != ENCRYPTED_SCHEMA_VERSION
    ):
        return TransferRefusal(
            'payload_schema_mismatch',
            f'the source carries memory payload schema {manifest.memory_schema_version} '
            f'and store schema {manifest.encrypted_schema_version}; this Daecore publishes '
            f'only payload schema {MEMORY_SCHEMA_VERSION} and store schema '
            f'{ENCRYPTED_SCHEMA_VERSION}. Update the older installation, then transfer again',
        )
    return None


def validate_staged_payload(
    state: ReceiveRequestState,
    manifest: TransferManifest,
) -> MemberValidator:
    """Prove the staged chunks are exactly the manifest's payload."""
    refusal = payload_schema_refusal(manifest)
    if refusal is not None:
        raise refusal
    payload_hash = hashlib.sha256()
    total = 0
    count = 0
    for index, sha, payload in state.iter_chunks():
        entry = manifest.chunks[index] if index < manifest.chunk_count else None
        if entry is None or entry.sha256 != sha or entry.bytes != len(payload):
            raise TransferRefusal('chunk_digest_mismatch', f'staged chunk {index} does not match the manifest')
        payload_hash.update(payload)
        total += len(payload)
        count += 1
    if count != manifest.chunk_count or total != manifest.total_bytes:
        raise TransferRefusal('payload_invalid', 'staged chunks do not cover the manifest')
    if payload_hash.hexdigest() != manifest.payload_sha256:
        raise TransferRefusal('payload_invalid', 'payload digest does not match the manifest')
    validator = MemberValidator(request_id=state.request().request_id)
    try:
        for kind, data in _staged_members(state):
            validator.observe(kind, data)
    except RecursionError as exc:
        raise TransferRefusal(
            'payload_invalid',
            'a transferred payload is nested too deeply to validate safely',
        ) from exc
    validator.require_counts(manifest.counts)
    validator.finish()
    return validator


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
    converted: int = 0
    _record_digest: Any = field(default_factory=hashlib.sha256, repr=False)
    _event_digest: Any = field(default_factory=hashlib.sha256, repr=False)

    def observe(self, kind: str, payload: dict[str, Any]) -> None:
        digest = {
            'record': self._record_digest,
            'event': self._event_digest,
        }[kind]
        update_json_digest(digest, payload)

    def payload_digests(self) -> tuple[str, str]:
        return (
            self._record_digest.hexdigest(),
            self._event_digest.hexdigest(),
        )


# Tolerate up to a day of source-clock drift without rewriting retained dates.
# Larger differences require review or waiting before publication.
CLOCK_SKEW_TOLERANCE = timedelta(hours=24)


@dataclass
class _Arrival:
    """What the receiver stamps on memory as it lands here."""

    at: datetime
    request_id: str


class SourceClockSkewRefusal(TransferRefusal):
    """A source clock refusal with canonical wire text and separately rendered operator text."""

    def __init__(self, horizon: datetime, now: datetime) -> None:
        self.horizon, self.now = horizon, now
        super().__init__('source_clock_skew', self.describe())

    def describe(self, show: Callable[[datetime], str] | None = None) -> str:
        from daecore.time_utils import format_time

        show = show or format_time
        return (
            f'the source dates this memory {show(self.horizon)}, which is '
            f'ahead of this machine ({show(self.now)}) by more than '
            f'{CLOCK_SKEW_TOLERANCE}. Check both machines\' clocks. Saved '
            'timestamps are unchanged by a clock correction; they require '
            'review or waiting until they fall within the tolerance before '
            'retrying. Nothing was published'
        )


def _plan_arrival(validator: MemberValidator, refused: set[str], *, now: datetime, request_id: str) -> _Arrival:
    """Check retained dates collected during validation for admitted memory.

    Admitted memory whose newest instant sits more than :data:`CLOCK_SKEW_TOLERANCE`
    beyond receive time is refused rather than corrected. The destination
    cannot rewrite what it received and still prove it published exactly that:
    the source verifies the publication against the payload it sent, and a
    rewritten timestamp reorders the population the fresh-process read-back
    walks. Correcting a machine's clock cannot repair timestamps already
    stored, so the refusal must not promise that a clock change alone fixes it.
    """
    horizon = max((at for record_id, at in validator.record_latest_at.items()
                   if record_id not in refused), default=now)
    if horizon > now + CLOCK_SKEW_TOLERANCE:
        raise SourceClockSkewRefusal(horizon, now)
    return _Arrival(at=now, request_id=request_id)


def _arrival_event(record: Any, arrival: _Arrival) -> Any:
    from daecore.memory.records.contracts import (
        ANNOTATIONS_KEY,
        MemoryEventType,
    )
    from daecore.memory.records.schema import MemoryEvent

    return MemoryEvent(
        record_id=record.id,
        event_type=MemoryEventType.ARRIVED,
        created_at=arrival.at,
        event_id='evt_' + hashlib.sha256(
            f'daecore.transfer.arrival.v1\0{arrival.request_id}\0{record.id}\0{record.incarnation_id}'.encode()
        ).hexdigest(),
        reason='published by a continuity transfer',
        metadata={
            'lifecycle_credit': record.is_current, 'current': record.is_current,
            'tier_mode': record.tier_mode.value,
            'active_annotation_ids': sorted(note['event_id'] for note in
                                            (record.metadata or {}).get(ANNOTATIONS_KEY) or []),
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
        events=[event],
        now=arrival.at,
    )


def _admitted_members(
    state: ReceiveRequestState,
    refused: set[str],
    published: _Published,
    arrival: _Arrival,
    *,
    successions: dict[tuple[str, str], Any],
    erased_references: set[str],
) -> Iterator[tuple[str, Any]]:
    from daecore.memory.canonical.reference_cleanup import scrub_event_fields, scrub_record_fields
    from daecore.memory.records.continuity_provenance import CONTINUITY_TRANSFER_SUBTYPE
    from daecore.memory.records.schema import MemoryEvent, MemoryRecord
    from daecore.memory.records.succession import SuccessionNode, annotate_erasure_succession

    closing_routes = {}
    for kind, data in _staged_members(state):
        if kind == MEMBER_RECORD:
            record = MemoryRecord.from_dict(data)
            if record.id in refused:
                continue
            if erased_references or successions:
                prior_route = record.succession
                scrub_record_fields(record, erased_references, successions=successions)
                route_changed = record.succession != prior_route
                if route_changed and record.closed_by is not None:
                    closing_routes[record.id] = SuccessionNode.from_record(record)
            _anchor_here(record, arrival)
            published.record_ids.append(record.id)
            if record.is_current:
                published.current_ids.append(record.id)
            if record.origin_subtype == CONTINUITY_TRANSFER_SUBTYPE:
                published.converted += 1
            published.observe('record', record.to_dict())
            yield ('record', record)
        elif kind == MEMBER_EVENT:
            event = MemoryEvent.from_dict(data)
            if event.record_id in refused:
                continue
            if erased_references or successions:
                scrub_event_fields(event, erased_references, excluded_instances=successions)
                if event.record_id in closing_routes:
                    annotate_erasure_succession(event, closing_routes[event.record_id])
            published.observe('event', event.to_dict())
            yield ('event', event)
    # Receipt follows the carried history. Re-read only the record prefix,
    # keeping a single record resident instead of buffering every arrival.
    # Request/incarnation identity reproduces the event already used to stamp
    # the record's lifecycle, including after an interrupted publication.
    from daecore.transfer.convert import arrival_is_due

    with closing(_staged_members(state)) as members:
        for kind, data in members:
            if kind != MEMBER_RECORD:
                break
            if data['id'] in refused:
                continue
            record = MemoryRecord.from_dict(data)
            if erased_references or successions:
                scrub_record_fields(record, erased_references, successions=successions)
            if arrival_is_due(record.origin):
                event = _arrival_event(record, arrival)
                published.observe('event', event.to_dict())
                yield ('event', event)


# ---------------------------------------------------------------------------
# The fenced publication
# ---------------------------------------------------------------------------


def _elapsed(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)


def publish_received_transfer(
    config: Any,
    *,
    state: ReceiveRequestState,
    master_key: bytes,
    progress: Progress | None = None,
) -> PublicationReceipt:
    """Publish the request's staged payload as one journaled offline operation.

    Raises :class:`TransferRefusal` when the destination refuses before any
    canonical byte changes or after a clean rollback, and
    :class:`TransferRecoveryRequired` when rollback itself failed and the
    installation's recovery owner must finish the job.
    """
    from daecore.daemon.fence import (
        MaintenanceFenceError,
        enter_offline_maintenance,
    )
    from daecore.daemon.maintenance.records import MaintenancePhase
    from daecore.memory.canonical.location import resolve_memory_store_location
    from daecore.operations.contract import Initiator
    from daecore.operations.errors import OperationAuthorityError, OperationRefusedError
    from daecore.operations.runtime import operation_scope, yield_operation_admission

    fence_failures = (MaintenanceFenceError, OperationAuthorityError, OperationRefusedError)

    report = progress or _silent
    home = resolve_memory_store_location(config).home
    manifest, digest = state.bound_manifest()
    if manifest is None or digest is None:
        raise TransferError('publication needs a bound manifest')
    journal_id = uuid.uuid4().hex
    rollback_dir = rollback_dir_path(home, journal_id)

    try:
        with yield_operation_admission():
            with operation_scope(
                PUBLICATION_OPERATION_TYPE,
                initiator=Initiator.INTERNAL,
            ) as operation:
                fence = enter_offline_maintenance(
                    config,
                    operation_context=operation,
                    operation_journal_kind=PUBLICATION_JOURNAL_KIND,
                    operation_journal_id=journal_id,
                )
                with fence:
                    try:
                        receipt = _publish_fenced(
                            config,
                            home=home,
                            state=state,
                            manifest=manifest,
                            manifest_digest=digest,
                            master_key=master_key,
                            journal_id=journal_id,
                            rollback_dir=rollback_dir,
                            fence=fence,
                            report=report,
                        )
                    except BaseException as exc:
                        if (
                            fence.manifest.phase in {MaintenancePhase.FENCED, MaintenancePhase.ROLLBACK}
                            and not isinstance(exc, TransferRecoveryRequired)
                        ):
                            reopen = (
                                fence.verify_current_and_reopen
                                if fence.manifest.phase is MaintenancePhase.FENCED
                                else fence.verify_frozen_and_reopen
                            )
                            reopen(
                                evidence={
                                    'schema_version': 1,
                                    'operation_type': PUBLICATION_OPERATION_TYPE,
                                    'journal_id': journal_id,
                                    'outcome': (
                                        'preflight-refused'
                                        if fence.manifest.phase is MaintenancePhase.FENCED
                                        else 'rolled-back'
                                    ),
                                    'error_type': exception_text.type_name(exc),
                                },
                            )
                        raise
                    fence.verify_current_and_reopen(
                        evidence={
                            'schema_version': 1,
                            'operation_type': PUBLICATION_OPERATION_TYPE,
                            'journal_id': journal_id,
                            'outcome': 'published',
                            'request_id': state.request().request_id,
                            'manifest_digest': digest,
                            'publication_identity_sha256': publication_identity_sha256(
                                receipt.publication_identity
                            ),
                            'record_count': receipt.counts['records'],
                        },
                    )
    except BaseExceptionGroup as group:
        # Under CLI dispatch the parent admission is yielded for publication
        # and resumed afterwards. When publication left a maintenance barrier
        # behind, that resumption is refused by design and the yield reports
        # both failures together. The child's failure is the one the operator
        # acts on: fence failures become the same typed refusals as below,
        # and every other leaf (typed transfer failure, interrupt, crash)
        # propagates as itself. The closed parent context ends with the
        # command anyway; the remaining cleanup takes no operation authority.
        leaf = _first_leaf(group)
        if isinstance(leaf, fence_failures):
            raise _fence_refusal(state, leaf) from group
        raise leaf from group
    except fence_failures as exc:
        raise _fence_refusal(state, exc) from exc
    return receipt


def _first_leaf(group: BaseExceptionGroup) -> BaseException:
    for member in group.exceptions:
        if isinstance(member, BaseExceptionGroup):
            return _first_leaf(member)
        return member
    raise ValueError('exception group without members')


def _fence_refusal(state: ReceiveRequestState, exc: BaseException) -> TransferRefusal:
    if state.phase == PHASE_PUBLISHED:
        # Cutover, verification, and the recorded publication are done; only
        # the fence's reopen failed. The next run finishes from the state.
        return TransferRefusal(
            'reopen_failed',
            f'the transfer was published and verified, but the maintenance '
            f'fence could not reopen: {exc}. Run the same memory receive command '
            'again to finish',
            repair=REPAIR_STATUS,
        )
    return TransferRefusal(
        'publication_refused',
        f'the destination could not take its offline fence: {exc}',
        repair=REPAIR_STATUS,
    )


def _publish_fenced(
    config: Any,
    *,
    home: Path,
    state: ReceiveRequestState,
    manifest: TransferManifest,
    manifest_digest: str,
    master_key: bytes,
    journal_id: str,
    rollback_dir: Path,
    fence: Any,
    report: Progress,
) -> PublicationReceipt:
    from daecore.memory.canonical.access_lock import StoreAccessBusyError, store_access
    from daecore.memory.canonical.errors import MemoryStoreLockError
    from daecore.operations.contract import Authority, Effect
    from daecore.testing.crashpoints import crashpoint

    timings: dict[str, float] = {}
    try:
        with store_access(home, operation='memory receive'), ROLLBACK_FAMILY.allocate(home, journal_id) as rollback_work:
            crashpoint('transfer-before-snapshot')
            refusal = destination_emptiness_refusal(config)
            if refusal is not None:
                raise refusal
            refusal = workspace_refusal()
            if refusal is not None:
                raise refusal
            validate_started = time.perf_counter()
            validator = validate_staged_payload(state, manifest)
            timings['validate'] = _elapsed(validate_started)
            erasure = _destination_erasure(config, home=home, master_key=master_key)
            refused = _plan_admission(validator, erasure)
            arrival = _plan_arrival(
                validator, refused, now=utc_now(), request_id=state.request().request_id,
            )
            erased_instances = {identity: validator.incarnations[identity] for identity in refused}
            snapshot_publication_targets(
                config, home, rollback_dir,
                journal_id=journal_id,
                request_id=state.request().request_id,
            )
            rollback_work.retain('resumable', reason='maintenance journal may require rollback', reference=journal_id)
            try:
                fence.mark_cutover()
                fence.operation_context.require(Authority.CANONICAL_STORE, Effect.REPLACE)
                fence.operation_context.require(Authority.INDEX_GENERATION, Effect.REPLACE)

                permission = _admit_successions(
                    validator, erasure, erased_instances, home=home, master_key=master_key,
                )

                publish_started = time.perf_counter()
                published = _publish_store(
                    config, state=state, master_key=master_key,
                    permission=permission, refused=refused, arrival=arrival,
                    erased_instances=erased_instances, present_ids=validator.record_ids,
                )
                withheld = len(refused)
                timings['publish'] = _elapsed(publish_started)
                report(
                    'published',
                    f'{term.count(published.counts["records"], "record")} committed'
                    + (f', {withheld} withheld by permanent erasure' if withheld else ''),
                )
                crashpoint('transfer-published-pre-index')

                index_started = time.perf_counter()
                index_chunk_count = _rebuild_index(config)
                timings['index'] = _elapsed(index_started)
                report('indexed', f'{term.count(index_chunk_count, "chunk")} in the rebuilt index')
                crashpoint('transfer-indexed-pre-verify')

                record_payloads, event_payloads = published.payload_digests()
                identity = {
                    'schema_version': PUBLICATION_RECEIPT_SCHEMA_VERSION,
                    'counts': dict(published.counts),
                    'current_count': len(published.current_ids),
                    'record_ids_sha256': identity_sha256(published.record_ids),
                    'current_ids_sha256': identity_sha256(published.current_ids),
                    'record_payloads_sha256': record_payloads,
                    'event_payloads_sha256': event_payloads,
                    'index_memory_count': len(published.current_ids),
                    'index_memory_ids_sha256': identity_sha256(published.current_ids),
                }
                verify_started = time.perf_counter()
                verification.verify_in_fresh_process(
                    home,
                    expected=identity,
                    payload_bytes=manifest.total_bytes,
                )
                timings['verify'] = _elapsed(verify_started)
                report('verified', 'a fresh process read the same identities back')
                crashpoint('transfer-verified-pre-seal')

                receipt = PublicationReceipt(
                    request_id=state.request().request_id,
                    manifest_digest=manifest_digest,
                    publication_identity=identity,
                    erasure_withheld=withheld,
                    index_chunk_count=index_chunk_count,
                    verified=True,
                    timings_ms=timings,
                    wire_withheld_bitmap=encode_withheld_bitmap(
                        validator.incarnations,
                        refused,
                    ),
                )
                document = receipt_document(receipt)
                # One encrypted write records the publication and its typed
                # result; recovery and cleanup key on it. Nothing that can
                # fail follows it inside this guarded block: the plaintext
                # receipt derived from it is written by the receiver after the
                # fence reopens and rewritten on any later run.
                state.mark_published(
                    publication_identity_sha256=publication_identity_sha256(identity),
                    receipt=document,
                )
                crashpoint('transfer-sealed-pre-reopen')
            except BaseException as exc:
                try:
                    fence.begin_rollback(reason=f'publication did not commit: {term.error_kind(exc)}')
                    restore_publication_targets(rollback_dir, journal_id=journal_id)
                except BaseException as rollback_exc:
                    from daecore.operations.rollback_snapshot import rollback_preserved_message

                    raise TransferRecoveryRequired(
                        rollback_preserved_message('transfer', exc, rollback_exc, rollback_dir),
                    ) from rollback_exc
                if not isinstance(exc, Exception):
                    raise
                if isinstance(exc, TransferRefusal):
                    raise
                # The refusal travels to the source in a refuse frame, so its
                # reason carries only a content-free cause; the message stays
                # on the destination's terminal.
                report('failed', term.reason(exc))
                raise TransferRefusal(
                    'publication_failed',
                    f'publication failed and the destination was rolled back: '
                    f'{term.error_kind(exc)}',
                    repair=REPAIR_DOCTOR,
                ) from exc
    except StoreAccessBusyError as exc:
        raise TransferRefusal(
            'destination_busy',
            f'another process holds the destination store: {exc}',
            repair=REPAIR_STATUS,
        ) from exc
    except MemoryStoreLockError as exc:
        # A lock fault before cutover lands here with nothing published; one
        # after cutover is rolled back above and refused as publication_failed.
        raise TransferRefusal(
            'destination_not_ready',
            f'the destination store lease could not be taken: {exc}',
            repair=REPAIR_DOCTOR,
        ) from exc
    return receipt


def _destination_erasure(config: Any, *, home: Path, master_key: bytes) -> Any:
    """Read destination erasure authority under the fence, before cutover."""
    from daecore.memory.canonical.erasure_ledger import ErasureAuthorityError, erasure_admission
    from daecore.memory.store import MemoryStore, StoreNotProvisionedError

    try:
        store = MemoryStore(config, create=False, recovery_ro=True)
    except StoreNotProvisionedError:
        floor = 0
    else:
        with closing(store):
            floor = store.backend.erasure_generation_floor()
    try:
        return erasure_admission(home, generation_floor=floor, master_key=master_key)
    except ErasureAuthorityError as exc:
        raise TransferRefusal(
            'destination_not_ready',
            f'the permanent erasure authority cannot be read: {exc}',
            repair=REPAIR_DOCTOR,
        ) from exc


def _admit_successions(validator, erasure, targets, *, home, master_key):
    """Retain proved routes before publication withholds already-forgotten rows."""
    from daecore.memory.canonical.erasure_ledger import (
        ErasureAuthority,
        ErasurePermission,
        ErasureTarget,
    )
    from daecore.memory.records.succession import (
        prepare_surviving_successors,
        publishable_successions,
    )

    if erasure.marker_count == 0 or not (targets or validator.succession_references):
        return ErasurePermission(erasure.generation, ())
    observed = prepare_surviving_successors(
        targets, validator.succession_nodes.get, retained=erasure.successions_for(targets),
    )
    with ErasureAuthority.open(home, master_key=master_key) as authority:
        permission = authority.permission_for(
            (ErasureTarget(identity, incarnation) for identity, incarnation in targets.items()), observed,
            referenced_instances=validator.succession_references,
        )
    routes = publishable_successions(
        dict(permission.successions),
        lambda identity: None if identity in targets else validator.succession_nodes.get(identity),
    )
    references = publishable_successions(
        dict(permission.excluded_successions),
        lambda identity: None if identity in targets else validator.succession_nodes.get(identity),
    )
    return ErasurePermission(permission.generation, tuple(routes.items()), tuple(references.items()))


def _publish_store(
    config: Any,
    *,
    state: ReceiveRequestState,
    master_key: bytes,
    permission: Any,
    refused: set[str],
    arrival: _Arrival,
    erased_instances: dict[str, str],
    present_ids: set[str],
) -> _Published:
    from daecore.memory.canonical.backend import SqlcipherBackend
    from daecore.memory.canonical.location import resolve_memory_store_location
    from daecore.security.key_material import derive_memory_key

    location = resolve_memory_store_location(config)
    backend = SqlcipherBackend(location.store_dir, derive_memory_key(master_key), repo_root=location.repo_root)
    try:
        published = _Published(record_ids=[], current_ids=[], counts={})
        routes = permission.routes_for(erased_instances.items())
        erased_references = refused | {identity for identity, _incarnation in routes if identity not in present_ids}
        counts = backend.publish_transfer(
            _admitted_members(state, refused, published, arrival,
                              successions=routes, erased_references=erased_references),
            erasure_generation=permission.generation,
        )
        if counts['records'] != len(published.record_ids):
            raise TransferError('published record count does not match the admitted members')
        published.counts = {
            'records': counts['records'],
            'converted_records': published.converted,
            'events': counts['events'],
        }
        return published
    finally:
        backend.close()


def _rebuild_index(config: Any) -> int:
    from daecore.retrieval.rebuild import rebuild_index
    from daecore.storage.index.generations import manual_build_priority
    from daecore.workspace.registry import load_registry

    registry = load_registry()
    if registry is None or not registry.enabled_workspaces():
        raise TransferRefusal(
            'workspace_required',
            'the workspace registry changed while publication was running',
            repair=REPAIR_ABSORB,
        )
    with manual_build_priority('continuity transfer'):
        # This operation owns store/index publication, never configuration.
        # Probe and exclude unavailable roots under its offline fence without
        # changing the destination's registry or granting catch-up completion.
        result = rebuild_index(config, registry, cold=True, persist_workspace_availability=False)
    incomplete = result.get('publication_incomplete')
    if incomplete:
        raise TransferError(f'index publication did not complete: {incomplete}')
    return int(result.get('chunk_count', 0) or 0)


def write_receipt_file(home: Path, request_id: str, document: dict[str, Any]) -> None:
    """Write (or rewrite) the plaintext receipt derived from the request state."""
    from daecore._atomic_file import atomic_write_bytes

    path = receipt_path(home, request_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not atomic_write_bytes(path, receipt_payload(document)):
        raise TransferError('transfer receipt could not be sealed')


__all__ = [
    'PublicationReceipt',
    'SourceClockSkewRefusal',
    'destination_emptiness_refusal',
    'payload_schema_refusal',
    'publish_received_transfer',
    'validate_staged_payload',
    'workspace_refusal',
    'write_receipt_file',
]
