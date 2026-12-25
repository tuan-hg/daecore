"""Prepare and publish saved memories from a validated export file, then verify them in a fresh process."""
from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

from daecore import file_probe
from daecore.transfer import verification
from daecore.transfer.classification import ImportDecisions, decide
from daecore.transfer.contracts import (
    PUBLICATION_RECEIPT_SCHEMA_VERSION,
    Progress,
    TransferError,
    TransferRefusal,
    silent_progress,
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
    projects_sha256,
    update_json_digest,
)

if TYPE_CHECKING:
    from daecore.workspace.project_links import ImportProjects

REPAIR_STATUS = 'daecore status'
CLOCK_SKEW_TOLERANCE = timedelta(hours=24)


def _staged_members(state: ImportJob) -> Iterator[tuple[str, dict[str, Any]]]:
    for line in state.member_lines():
        yield decode_member(line)


def _import_read_view(config, identities, master_key, state, selected_scopes):
    from daecore.memory.canonical.database import CanonicalDatabase
    from daecore.memory.canonical.errors import (
        MemoryQueryChanged,
        MemoryStoreIntegrityError,
        MemoryStoreReadError,
    )
    from daecore.memory.canonical.location import resolve_memory_store_location
    from daecore.memory.canonical.store_schema import EncryptedSchemaMismatchError
    from daecore.security.key_material import derive_memory_key
    from daecore.sqlite_identity import DatabaseIntegrityError
    from daecore.storage.database import DB_DATABASE_ERRORS
    from daecore.workspace.project_links import ProjectView
    from daecore.workspace.registry import load_registry

    location = resolve_memory_store_location(config)
    projects = state.manifest.projects
    registry = load_registry() if projects else None
    if not file_probe.path_exists(location.store_dir / 'store.enc'):
        return 0, {}, False, ProjectView(registry).plan_import(projects, state.manifest.export_id) if projects else None
    try:
        with closing(CanonicalDatabase(location.store_dir, derive_memory_key(master_key), mode='recovery-ro')) as store:
            return store.import_read_view(identities, export_id=state.manifest.export_id,
                                          manifest_digest=state.manifest_digest, projects=projects, registry=registry,
                                          selected_scopes=selected_scopes)
    except (DatabaseIntegrityError, EncryptedSchemaMismatchError, MemoryQueryChanged, MemoryStoreIntegrityError,
            MemoryStoreReadError, *DB_DATABASE_ERRORS) as exc:
        raise TransferRefusal('destination_not_ready', str(exc), repair=REPAIR_DOCTOR) from exc


@dataclass
class PublishedMemories:
    record_ids: list[str]
    current_ids: list[str]
    counts: dict[str, int]
    write: Any = None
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


def _arrival_event(record: Any, arrival: _Arrival, detail: str | None = None) -> Any:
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
        reason=detail or 'added from an export file',
        metadata={
            'current': record.is_current,
            # The notes as received: their times come from the source's clock,
            # while a note written or edited here has a new revision.
            'carried_notes': sorted(note['revision'] for note in active_annotations(record)),
        },
    )


def _raw_members(state):
    from daecore.memory.canonical.correction.transfer import TransferredCorrection
    from daecore.memory.records.schema import MemoryEvent, MemoryRecord

    factories = {MEMBER_RECORD: MemoryRecord, MEMBER_EVENT: MemoryEvent, MEMBER_CORRECTION: TransferredCorrection}
    for kind, payload in _staged_members(state):
        yield kind, factories[kind].from_dict(payload)


def _arrival_detail(original, *, replacement, citations):
    details = [original] if original else []
    if replacement:
        details.append('This memory was retired on the exporting device. Its replacement link was left out on this device.')
    if citations:
        details.append('A citation was left out on this device.' if len(citations) == 1
                       else 'Some citations were left out on this device.')
    return ' '.join(details) or None


def _arriving_members(store, plan, arrival_ids):
    """Insert local arrivals after retained events, before the decisions that reference them."""
    from daecore.memory.canonical.reference_cleanup import OmittedSuccessions
    from daecore.transfer.convert import arrival_is_due

    arrival = plan.arrival
    accepted = plan.accepted
    details = dict(pair for group in plan.decisions.groups for pair in group.arrival_details)
    omitted = plan.omitted_entries
    detached = {identity for group in plan.decisions.groups if group.status != 'carried_whole'
                for identity in group.members}
    routes = {}
    citations = {}
    for link in plan.decisions.removed_links:
        if link.relationship == 'citation':
            citations.setdefault(link.owner, set()).add(link.edge_id)
        else:
            routes[link.owner] = link.target
    successions = OmittedSuccessions()

    def retain(event):
        return event.record_id in accepted and event.event_id not in omitted

    arrivals = []
    for kind, item in store.database.iter_transfer_snapshot(retained_event=retain):
        if kind == 'meta':
            continue
        if kind == MEMBER_RECORD:
            if item.id not in accepted:
                continue
            edges = citations.get(item.id)
            if edges:
                item.citations = [entry for entry in item.citations if entry['edge_id'] not in edges]
            detail = _arrival_detail(details.get(item.id), replacement=successions.detach(item, routes.get(item.id)),
                                     citations=edges)
            if arrival_is_due(item.origin):
                event = _arrival_event(item, arrival, detail)
                arrivals.append((MEMBER_EVENT, event))
                if arrival_ids is not None:
                    arrival_ids.add(event.event_id)
        elif kind == MEMBER_EVENT:
            if not retain(item):
                continue
            edges = citations.get(item.record_id)
            if edges and item.event_type.value == 'citations_changed':
                item.metadata['added'] = [e for e in item.metadata['added'] if e['edge_id'] not in edges]
                for field in ('removed', 'reasserted'):
                    item.metadata[field] = [e for e in item.metadata[field] if e not in edges]
        elif kind == MEMBER_CORRECTION:
            yield from arrivals
            arrivals.clear()
            slots = item.data['participants']
            if any(s['memory_id'] in detached for s in slots):
                continue
            successions.scrub_decision(item.data)
        yield kind, item
    yield from arrivals


def _candidate_members(store, published, plan, *, arrival_ids=None):
    from daecore.memory.records.continuity_provenance import CONTINUITY_TRANSFER_SUBTYPE

    published.counts = {'records': 0, 'converted_records': 0, 'events': 0, 'corrections': 0}
    for kind, item in _arriving_members(store, plan, arrival_ids):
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
    decisions: ImportDecisions
    arrival: _Arrival
    projects: ImportProjects | None

    @property
    def project_offers(self):
        return self.projects.offers if self.projects else ()

    def approval_digest(self, pairs):
        from daecore.transfer.contracts import canonical_json

        return hashlib.sha256(canonical_json((self.source.manifest_digest, self.decisions.digest,
                                              self.projects.observation if self.projects else None, pairs))).hexdigest()

    @property
    def refused(self) -> set[str]:
        return {r.identity for r in self.decisions.records if r.status == 'withheld'}

    @property
    def accepted(self) -> set[str]:
        skipped = {m for group in self.decisions.groups for m in group.skipped}
        return {r.identity for r in self.decisions.records if r.status == 'new'} - skipped

    @property
    def omitted_entries(self) -> set[str]:
        return {e for group in self.decisions.groups for e in group.omitted_entries}


@dataclass(frozen=True)
class PreparedPublication(PublicationPlan):
    pairs: tuple
    candidate: Any
    recovery_events: frozenset[str]
    expected: PublishedMemories


def plan_publication(config, *, home, state: ImportJob, master_key,
                     at: datetime, selected_scopes=None) -> PublicationPlan:
    """Classify a validated job against a single local read view and the device's forget authority."""
    from daecore.storage.index.generations.candidates import GenerationCandidateExistsError
    from daecore.storage.index.pointer import GenerationActivationError, GenerationSchemaError
    from daecore.transfer.index_additions import addition_index_target

    # Preserve a resumable corpus build before taking any rollback copy. The build owner
    # checks again under its lease when it reserves a first generation.
    try:
        addition_index_target(Path(config.index_path))
    except GenerationCandidateExistsError as exc:
        raise TransferRefusal('destination_not_ready', str(exc), repair='daecore refresh --all') from exc
    except (GenerationActivationError, GenerationSchemaError, OSError) as exc:
        raise TransferRefusal('destination_not_ready', 'the serving search index cannot be located on this device',
                              repair=REPAIR_DOCTOR) from exc
    validator = state.validation
    if validator is None:
        raise TransferError('publication requires a fully validated export file')
    source = ValidatedPublicationSource(state.manifest, state.manifest_digest, validator)
    _require_finished_undos(home, master_key=master_key)
    observed_floor, matches, replay, offers = _import_read_view(config, validator.incarnations, master_key, state, selected_scopes)
    erasure = _destination_erasure(home, master_key=master_key, floor=observed_floor)
    decisions = decide(validator, matches, erasure, device=source.manifest.device_label, already_applied=replay)
    if erasure.exclusions.cancellations and (any(g.status != 'carried_whole' for g in decisions.groups)
                                             or _holds_undone_replacement(decisions, erasure.exclusions)):
        from daecore.memory.correction import CorrectionDependencyError
        from daecore.memory.correction_dependencies import CorrectionIsolationError

        # Prove the complete incoming history before setting any overlapping group aside.
        try:
            with _converged_candidate(config, home, state, master_key, erasure, validator):
                pass
        except CorrectionDependencyError as exc:
            raise TransferRefusal('sealed_undo_conflict', str(exc)) from exc
        except CorrectionIsolationError as exc:
            raise TransferRefusal('destination_not_ready', str(exc), repair=REPAIR_DOCTOR) from exc
    excluded = {r.identity for r in decisions.records if r.status != 'new'}
    excluded.update(m for group in decisions.groups for m in group.skipped)
    arrival = _plan_arrival(validator, excluded, now=at, export_id=state.manifest.export_id)
    return PublicationPlan(source, erasure, decisions, arrival, offers)


def _holds_undone_replacement(decisions: ImportDecisions, exclusions) -> bool:
    """Whether the file holds a memory that an undo removed here, even without the undone correction."""
    from daecore.memory.records.exclusion_identity import instance_commitment

    undone = {decision.winner.commitment for decision in exclusions.cancellations.values() if decision.winner is not None}
    return any(row.status == 'withheld' and instance_commitment(row.identity, row.incarnation) in undone
               for row in decisions.records)


def _undo_conflict(exc: ValueError, device: str) -> TransferRefusal:
    """Why the file contradicts an undo made here, and the way out when the other device still uses the change."""
    from daecore.evidence_identity import DISPLAY_BODY_LENGTH, abbreviate_many
    from daecore.memory.exclusion_recovery import SealedUndoConflict

    if not isinstance(exc, SealedUndoConflict) or exc.replacement is None:
        return TransferRefusal('sealed_undo_conflict', str(exc))
    (memory,), (correction,) = (abbreviate_many([identity], minimum=DISPLAY_BODY_LENGTH)
                                for identity in (exc.replacement, exc.correction_id))
    return TransferRefusal(
        'sealed_undo_conflict',
        f'{device} still uses memory {memory}, from a change you undid on this device ({correction}). No memories were '
        f'added. To import from {device}, run `daecore forget {memory}` there, then export again')


@contextmanager
def _converged_candidate(config, home, state, master_key, erasure, validator, *, sources=None):
    """Prove local exclusions on an unpublished copy, without changing this device's authority."""
    from daecore.memory.correction import CorrectionDependencyError
    from daecore.memory.correction_dependencies import dependency_scope
    from daecore.memory.exclusion_recovery import converge_exclusions
    from daecore.memory.store import MemoryStore
    from daecore.operation_files.work_area import WorkArea
    from daecore.security.key_material import derive_memory_key

    key = derive_memory_key(master_key)
    with (WorkArea(home).allocate('transfer-candidate', reason='import candidate is no longer in use',
                                  reference=state.manifest.export_id, exclusive=True) as work,
          closing(MemoryStore(replace(config, memory_root=work.payload / 'memory'), encryption_key=key)) as candidate,
          candidate.database.stage_import(work, _raw_members(state)) as writer):
        converged = erasure.exclusions

        def checked(result):
            nonlocal converged
            converged = result
            return 0  # The unpublished copy cannot claim destination authority.

        proof = nullcontext((None, None))
        if erasure.exclusions.cancellations:
            proof = sources.dependency_view() if sources is not None else dependency_scope(candidate)
        with proof as (references, deadline):
            try:
                converge_exclusions(candidate, erasure.exclusions, source_references=references, deadline=deadline,
                                    admit=checked, converted_records=validator.converted_record_ids,
                                    candidate_writer=writer)
            except CorrectionDependencyError as exc:
                # A sealed undo the copy would contradict, or saved work, a document included, relying on what it
                # removes: the preview refuses both the same way.
                raise _undo_conflict(exc, state.manifest.device_label) from exc
        yield candidate, work, converged


@contextmanager
def prepare_publication(config, *, home, state, master_key, plan: PublicationPlan, pairs=()):
    """Validate the exact post-convergence stream before the store changes."""
    from daecore.retrieval.build.source_selection import live_sources
    from daecore.workspace.registry import load_registry

    source, erasure, arrival = plan.source, plan.erasure, plan.arrival
    validator = source.validator
    # Only the sealed-undo proof reads source files, each once as it is now. Search publication never indexes them.
    registry = load_registry() if erasure.exclusions.cancellations else None
    sources = live_sources(config, registry) if registry and registry.enabled_workspaces() else None
    with _converged_candidate(config, home, state, master_key, erasure, validator,
                              sources=sources) as (candidate, work, converged):
        # No pre-convergence arrival may become later work or name the wrong
        # revision. Validate the exact stream that will land instead.
        expected = PublishedMemories(record_ids=[], current_ids=[], counts={})
        admitted = MemberValidator(kept_instances={r.identity: r.kept_incarnation for r in plan.decisions.records
                                                   if r.status == 'already_here'})
        arrivals = set()
        with admitted.checking(work.payload):
            for kind, item in _candidate_members(candidate, expected, plan, arrival_ids=arrivals):
                admitted.observe(kind, item.to_dict())
        recovered = admitted.event_ids - validator.event_ids - arrivals
        allowed = {decision.inverse_event_id(part) for decision in converged.cancellations.values()
                   for part in decision.participants}
        allowed.update(decision.inverse_event_id(decision.winner, effect='citations')
                       for decision in converged.cancellations.values() if decision.winner is not None)
        accepted = plan.accepted
        if not recovered <= allowed or set(expected.record_ids) != accepted:
            raise TransferError('cancellation convergence changed an unowned member of the export file')
        expected_events = {event_id for event_id, (_, owner, _, _) in validator.timeline.items()
                           if owner in accepted} - plan.omitted_entries
        if admitted.event_ids - arrivals - recovered != expected_events:
            raise TransferError('cancellation convergence dropped retained memory history')
        yield PreparedPublication(source, erasure, plan.decisions, arrival, plan.projects, pairs, candidate,
                                   frozenset(recovered), expected)


def complete_publication(
    config, *, home, master_key, prepared: PreparedPublication, report: Progress, undo,
):
    """Publish and project the selected additions, then check both from a fresh process."""
    from daecore.memory.citation_upkeep import workspace_roots
    from daecore.memory.store import MemoryStore
    from daecore.security.key_material import derive_index_key, derive_memory_key
    from daecore.testing.crashpoints import crashpoint
    from daecore.transfer.index_additions import project_additions

    manifest, manifest_digest = prepared.source.manifest, prepared.source.manifest_digest
    erasure, withheld = prepared.erasure, len(prepared.refused)
    with closing(MemoryStore(config, encryption_key=derive_memory_key(master_key))) as store:
        database = store.database
        published = apply_publication(database, prepared=prepared)
        report('Updating search', None)
        crashpoint('transfer-published-pre-index')
        obligations = published.write.obligations
        scopes = tuple(source for source, _ in prepared.pairs)
        work_count = len(obligations) + len(published.write.citation_holders)
        projected = 0

        def updated(done):
            nonlocal projected
            projected = done
            if work_count:
                report('Updating search', (done, work_count))
                if done == work_count:
                    # Committing the index, activating it and acknowledging the work have no count.
                    report('Updating search', None)

        def embedded(done, total):
            report('Indexing passages', (done, total))
            if done == total:
                updated(projected)

        generation, judgements = project_additions(config, lambda: database.import_projection_records(obligations),
                                       encryption_key=derive_index_key(master_key), undo=undo, roots=workspace_roots(store=store),
                                       kept=lambda: database.kept_project_citations(scopes, published.write.previous['records']),
                                       scopes=scopes, on_embed=embedded if report is not silent_progress else None,
                                       on_projected=updated if report is not silent_progress else None)
        database.acknowledge_import_projection(obligations)
        crashpoint('import-projection-acknowledged')
    index_chunk_count = len(published.current_ids)
    report('Checking the saved memories', None)
    crashpoint('transfer-indexed-pre-verify')

    record_payloads, event_payloads, correction_payloads = published.payload_digests()
    identity = {
        'schema_version': PUBLICATION_RECEIPT_SCHEMA_VERSION,
        'projects_sha256': projects_sha256(prepared.projects.confirmed(prepared.pairs) if prepared.projects else (),
                                           published.write.citation_holders),
        'project_scopes_sha256': identity_sha256(scopes),
        'project_judgements_sha256': judgements,
        'counts': dict(published.counts),
        'current_count': len(published.current_ids),
        'record_ids_sha256': identity_sha256(published.record_ids),
        'current_ids_sha256': identity_sha256(published.current_ids),
        'record_payloads_sha256': record_payloads,
        'event_payloads_sha256': event_payloads,
        'correction_payloads_sha256': correction_payloads,
        'index_memory_count': len(published.current_ids),
        'index_generation_sha256': identity_sha256((generation,)),
        'store_before': published.write.proof(),
        'index_memory_ids_sha256': identity_sha256(published.current_ids),
        'exclusion_authority': _destination_erasure(home, master_key=master_key, floor=erasure.generation).exclusions.inventory(),
        'cancellation_recovery': {'events': len(prepared.recovery_events),
                                  'event_ids_sha256': identity_sha256(prepared.recovery_events)},
    }
    verification.verify_in_fresh_process(
        home,
        expected=identity,
        payload_bytes=manifest.total_bytes, projects=tuple(p.original_id for p in manifest.projects), scopes=scopes,
    )
    crashpoint('transfer-verified-pre-seal')

    result = {
        'export_id': manifest.export_id, 'manifest_digest': manifest_digest,
        'publication_identity': identity, 'erasure_withheld': withheld, **prepared.decisions.adjustments(),
        'index_chunk_count': index_chunk_count, 'verified': True,
    }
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
        raise TransferRefusal('destination_not_ready', f'this device’s forget requests cannot be read: {exc}',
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
            f'this device’s forget requests cannot be read: {exc}',
            repair=REPAIR_DOCTOR,
        ) from exc


def apply_publication(database, *, prepared: PreparedPublication) -> PublishedMemories:
    """Commit the checked stream and duplicate arrivals to the fenced canonical store."""
    from daecore.memory.canonical.errors import ProjectionAlreadyPending
    from daecore.memory.records.schema import MemoryEvent

    published = PublishedMemories(record_ids=[], current_ids=[], counts={})
    manifest = prepared.source.manifest

    def checked():
        yield from _candidate_members(prepared.candidate, published, prepared)
        if (published.counts != prepared.expected.counts
                or published.payload_digests() != prepared.expected.payload_digests()):
            raise TransferError('published payload differs from its checked candidate')

    duplicates = ((r.kept_incarnation, MemoryEvent.duplicate_arrival(
        r.identity, export_id=manifest.export_id, device=manifest.device_label, at=prepared.arrival.at))
        for r in prepared.decisions.records if r.status == 'already_here')
    change = (prepared.projects, prepared.pairs) if prepared.projects else None
    try:
        with closing(checked()) as members:
            published.write = database.publish_transfer(
                members, duplicates=duplicates, erasure_generation=prepared.erasure.generation, project_change=change,
                export_id=manifest.export_id, manifest_digest=prepared.source.manifest_digest,
            )
    except ProjectionAlreadyPending as exc:
        raise TransferRefusal('destination_not_ready', f'{exc}. Retry after search has caught up',
                              repair=REPAIR_STATUS) from exc
    return published
