"""Another device's native memory becomes this installation's own memory.

Owned ``mem_`` records keep their identity and history. Every native ``imp_``
record is converted before the manifest is hashed, so the destination holds
ordinary owned memory with no source, no consent grant, and no watcher. These
tests pin the rules that conversion cannot get wrong: which body is canonical
when content-derived identity collapses several records onto one, what
provenance survives, which events are truthful afterwards, how the reference
graph is re-keyed, and that the destination's own native sources stay
independent.

"""
from __future__ import annotations

import json
import pathlib
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from tests._helpers.annotations import make_annotation
from tests.transfer._harness import (
    CLAUDE_CONTENT,
    CODEX_CONSENT_KEY,
    DESTINATION_USER,
    OWNED_CONTENTS,
    SOURCE_USER,
    TransferHomes,
)

DECIMAL_NOTE = 'Prefer Decimal for money, never a binary float.'
DECIMAL_REWORDED = 'prefer   DECIMAL for money,\nnever a binary float.'
DECIMAL_THIRD = 'Prefer decimal for money, never a binary float.'


@pytest.fixture
def homes(tmp_path) -> TransferHomes:
    return TransferHomes(tmp_path)


def _destination_records(homes: TransferHomes) -> dict:
    return homes.read_store(homes.destination, DESTINATION_USER)['records']


def _open_source_store():
    from daecore.config import load_config
    from daecore.memory.store import MemoryStore

    return MemoryStore(load_config())


def _sync_status_json(homes: TransferHomes, capsys) -> dict:
    from daecore.cli import exit_codes
    from daecore.cli.sync_commands import cmd_sync

    with homes.as_destination():
        rc = cmd_sync(SimpleNamespace(
            sync_mode='manual', sync_action='status', source_ref=None,
            json=True, dry_run=False, yes=False,
        ))
    captured = capsys.readouterr()
    assert rc in {exit_codes.OK, exit_codes.DRIFT}, captured.err
    return json.loads(captured.out)


def test_an_unrepresentable_converted_record_returns_a_typed_refusal() -> None:
    """A producer-contract failure must not escape as a CLI traceback."""
    from daecore.memory.records.continuity_provenance import MAX_CONTINUITY_PROVENANCE_KINDS
    from daecore.memory.records.schema import memory_id
    from daecore.transfer.contracts import TransferRefusal
    from daecore.transfer.convert import NativeTarget, build_converted_record
    from tests._helpers.records import make_record

    body = 'A converted record with too many claimed native products.'
    winner = make_record(body).to_dict()
    winner['id'] = 'imp_' + 'a' * 64
    when = datetime(2026, 9, 1, tzinfo=UTC)
    target = NativeTarget(
        target_id=memory_id(body),
        kinds={
            f'provider-{index}'
            for index in range(MAX_CONTINUITY_PROVENANCE_KINDS + 1)
        },
        first_seen=when,
        last_seen=when,
        any_current=True,
        count=1,
        winner_id=winner['id'],
    )

    with pytest.raises(TransferRefusal) as refused:
        build_converted_record(
            target,
            winner=winner,
            contributors=[winner],
            request_id='b' * 64,
        )

    assert refused.value.code == 'continuity_merge_unrepresentable'


def test_manifest_conversion_split_is_proved_by_request_bound_events() -> None:
    """Coordinated understatement cannot preserve the old arithmetic loophole."""
    from daecore.memory.records.schema import memory_id
    from daecore.transfer.contracts import TransferRefusal
    from daecore.transfer.convert import (
        NativeTarget,
        build_converted_record,
        converted_creation_event,
    )
    from daecore.transfer.members import MEMBER_EVENT, MEMBER_RECORD, MemberValidator
    from tests._helpers.records import make_record

    body = 'One native row becomes one request-bound owned memory.'
    request_id = 'b' * 64
    winner = make_record(body).to_dict()
    winner['id'] = 'imp_' + 'c' * 64
    when = datetime(2026, 9, 1, tzinfo=UTC)
    target = NativeTarget(
        target_id=memory_id(body),
        kinds={'codex'},
        first_seen=when,
        last_seen=when,
        any_current=True,
        count=1,
        winner_id=winner['id'],
    )
    validator = MemberValidator(request_id=request_id)
    validator.observe(
        MEMBER_RECORD,
        build_converted_record(
            target,
            winner=winner,
            contributors=[winner],
            request_id=request_id,
        ),
    )
    validator.observe(
        MEMBER_EVENT,
        converted_creation_event(target, request_id=request_id),
    )

    with pytest.raises(TransferRefusal, match='request-bound events'):
        validator.require_counts({
            'records': 1,
            'preserved_records': 0,
            'converted_native_records': 2,
            'combined_native_duplicates': 1,
            'events': 1,
        })


def test_a_mirrored_memory_citation_travels_whole_but_an_unconverted_link_refuses() -> None:
    """A citation of mirrored memory travels with the locator into its note file,
    the identity it names included, and note text quoting an identity stays
    text; a structural link to mirrored memory must have been converted."""
    import hashlib

    from daecore.documents import outline_document
    from daecore.memory.records.citations import (
        CitationTarget,
        DocumentTarget,
        build_note_citation_entry,
    )
    from daecore.transfer.contracts import TransferRefusal
    from daecore.transfer.members import MemberValidator
    from tests._helpers.records import make_record

    imported = 'imp_' + 'd' * 64
    event_id = 'evt_' + 'e' * 64
    note_file = f'{DECIMAL_NOTE}\n'
    target = CitationTarget(id=imported, content=DECIMAL_NOTE, document=DocumentTarget(
        scope=CODEX_CONSENT_KEY, path='raw_memories.md', outline=outline_document(note_file, markdown=True),
        input_digest=hashlib.sha256(note_file.encode()).hexdigest(), near=DECIMAL_NOTE,
    ))

    def _payload(*, cited: bool, linked: bool = False) -> dict:
        record = make_record('an owned record carrying a native citation')
        note = make_annotation(
            f'The note quotes {imported} as exact prose.', event_id=event_id, at='2026-09-01T00:00:00Z',
        )
        if cited:
            note['citations'] = [build_note_citation_entry(
                annotation_event_id=event_id, revision=note['revision'], content=note['content'],
                target=target, source_quote=None, target_quote='never a binary float',
                now=datetime(2026, 9, 1, tzinfo=UTC),
            )]
        record.metadata = {'annotations': [note]}
        if linked:
            record.linked_memory_ids = [imported]
        return record.to_dict()

    MemberValidator().observe('record', _payload(cited=False))
    MemberValidator().observe('record', _payload(cited=True))
    with pytest.raises(TransferRefusal) as refused:
        MemberValidator().observe('record', _payload(cited=True, linked=True))

    assert refused.value.code == 'source_state_inconsistent'


def test_member_validation_uses_the_authoritative_record_validator() -> None:
    from daecore.transfer.contracts import TransferRefusal
    from daecore.transfer.members import MemberValidator
    from tests._helpers.evidence_ids import mem_ref
    from tests._helpers.records import make_record

    payload = make_record('the record body owns its identity').to_dict()
    payload['id'] = mem_ref('a different body')

    with pytest.raises(TransferRefusal, match='record does not validate'):
        MemberValidator().observe('record', payload)


def test_owned_evidence_may_use_a_plain_source_path_field_name() -> None:
    """A common domain key is not proof of leaked native-machine state."""

    from daecore.transfer.members import MemberValidator
    from tests._helpers.records import make_record

    record = make_record('owned evidence can name its own source path')
    record.evidence = {'source_path': 'operator-notes/decision.md'}

    observed = MemberValidator().observe('record', record.to_dict())

    assert observed.evidence == {'source_path': 'operator-notes/decision.md'}

# ---------------------------------------------------------------------------
# Identity collapse
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('line_endings_only', [False, True])
def test_native_conversion_distinguishes_text_but_normalizes_line_endings(homes, line_endings_only) -> None:
    """Case and spacing stay distinct; newline encodings share an identity."""
    from daecore.memory.records.continuity_provenance import CONTINUITY_PROVENANCE_KEY
    from daecore.memory.records.schema import ALTERNATE_PHRASINGS_KEY, memory_id

    seeded = homes.seed_source()
    body = DECIMAL_NOTE + '\nKeep the fractional digits.'
    wordings = ([body, body.replace('\n', '\r\n'), body.replace('\n', '\r')]
                if line_endings_only else [DECIMAL_NOTE, DECIMAL_REWORDED, DECIMAL_THIRD])
    homes.add_native_records(wordings, seeded=seeded)
    homes.prepare_destination()
    target = memory_id(wordings[0])
    assert len({memory_id(text) for text in wordings}) == (1 if line_endings_only else 3)

    outcome, sent = homes.receive()

    assert outcome.ok is True, outcome.to_dict()
    assert sent['ok'] is True
    assert outcome.offered_counts['converted_native_records'] == 4
    assert outcome.offered_counts['combined_native_duplicates'] == (2 if line_endings_only else 0)
    assert (
        outcome.offered_counts['records']
        == outcome.offered_counts['preserved_records'] + (2 if line_endings_only else 4)
    )

    records = _destination_records(homes)
    combined = records[target]
    assert combined.content == wordings[0]
    if line_endings_only:
        assert combined.metadata[ALTERNATE_PHRASINGS_KEY] == wordings[1:]
    else:
        for text in wordings:
            record = records[memory_id(text)]
            assert record.content == text
            assert not record.metadata.get(ALTERNATE_PHRASINGS_KEY)
    provenance = combined.metadata[CONTINUITY_PROVENANCE_KEY]
    assert provenance['combined'] == (3 if line_endings_only else 1)
    assert provenance['kinds'] == ['codex']
    # One creation event for the combined identity, not one per source record.
    events = [
        event for event in homes.read_store(homes.destination, DESTINATION_USER)['event_list']
        if event.record_id == target
    ]
    assert [event.event_type.value for event in events] == ['created', 'arrived']
    assert combined.dormancy_basis_event_id == events[1].event_id


def test_a_native_duplicate_of_an_owned_memory_keeps_the_owned_record(homes) -> None:
    """The source already owned this statement, so its history is untouched."""
    from daecore.memory.records.continuity_provenance import (
        CONTINUITY_PROVENANCE_KEY,
        CONTINUITY_TRANSFER_SUBTYPE,
    )
    from daecore.memory.records.schema import memory_id
    from daecore.transfer.convert import absorbed_native_event_id

    seeded = homes.seed_source()
    owned_body = OWNED_CONTENTS[0]
    target = memory_id(owned_body)
    assert target in seeded['owned_ids']
    source_before = homes.read_store(homes.source, SOURCE_USER)['records'][target]
    homes.add_native_records([owned_body], seeded=seeded)
    homes.prepare_destination()

    outcome, sent = homes.receive()

    assert outcome.ok is True, outcome.to_dict()
    assert sent['ok'] is True
    assert outcome.offered_counts['converted_native_records'] == 2
    assert outcome.offered_counts['combined_native_duplicates'] == 1

    records = _destination_records(homes)
    kept = records[target]
    # Identity, body, producer, and an explicit tier pin survive. Arrival
    # starts the destination's attention clock without rewriting creation.
    assert kept.content == owned_body
    assert kept.origin_subtype != CONTINUITY_TRANSFER_SUBTYPE
    assert kept.origin_subtype == source_before.origin_subtype
    assert kept.tier_mode == source_before.tier_mode
    assert kept.created_at == source_before.created_at
    assert kept.incarnation_id == source_before.incarnation_id
    assert kept.dormancy_basis_event_type == 'arrived'
    assert kept.dormancy_basis_event_id != source_before.dormancy_basis_event_id
    assert kept.metadata[CONTINUITY_PROVENANCE_KEY]['combined'] == 1

    events = [
        event for event in homes.read_store(homes.destination, DESTINATION_USER)['event_list']
        if event.record_id == target
    ]
    kinds = [event.event_type.value for event in events]
    assert 'created' in kinds
    # The absorbed native duplicate is recorded once, under an identity bound
    # to this exact transfer request, and explicitly earns nothing.
    absorbed = [
        event for event in events
        if event.event_id == absorbed_native_event_id(
            str(outcome.request_id),
            target,
            1,
        )
    ]
    assert len(absorbed) == 1
    assert absorbed[0].event_type.value == 'reinforced'
    assert absorbed[0].metadata['lifecycle_credit'] is False


def test_a_native_refresh_history_never_becomes_lifecycle_credit(homes) -> None:
    """Repeated source imports are provenance, not reaffirmation."""
    from daecore.memory.records.lifecycle import SHORT_DORMANCY
    from daecore.memory.records.schema import memory_id

    seeded = homes.seed_source()
    (record_id,) = homes.add_native_records([DECIMAL_NOTE], seeded=seeded)
    # A native record that re-synced many times carries many CREATED events.
    # Every one of them is condensed into provenance rather than published.
    homes.append_source_refresh_events(record_id, count=4)
    homes.prepare_destination()

    outcome, sent = homes.receive()
    assert outcome.ok is True, outcome.to_dict()
    assert sent['ok'] is True

    target = memory_id(DECIMAL_NOTE)
    converted = _destination_records(homes)[target]
    events = [
        event for event in homes.read_store(homes.destination, DESTINATION_USER)['event_list']
        if event.record_id == target
    ]
    assert [event.event_type.value for event in events] == ['created', 'arrived']
    # Native refreshes grant no credit; the destination's arrival anchors attention.
    assert converted.dormancy_basis_event_at == events[-1].created_at
    assert converted.dormant_at == events[-1].created_at + SHORT_DORMANCY

# ---------------------------------------------------------------------------
# Notes, authorship, and the reference graph
# ---------------------------------------------------------------------------


def test_notes_on_native_memory_survive_conversion_with_their_events(homes) -> None:
    from contextlib import closing

    from daecore.memory.as_of import resolve_selected_as_of
    from daecore.memory.records.schema import (
        ANNOTATIONS_KEY,
        ANNOTATIONS_STALE_KEY,
        memory_id,
    )
    from daecore.memory.store import MemoryStore

    seeded = homes.seed_source()
    first, second = homes.add_native_records(
        [DECIMAL_NOTE, '\ufeff' + DECIMAL_NOTE], seeded=seeded,
    )
    homes.annotate_source_record(first, 'Checked against the ledger spec.')
    homes.annotate_source_record(second, 'The reworded copy came from an old export.')
    homes.prepare_destination()

    outcome, sent = homes.receive()
    assert outcome.ok is True, outcome.to_dict()
    assert sent['ok'] is True

    target = memory_id(DECIMAL_NOTE)
    destination = homes.read_store(homes.destination, DESTINATION_USER)
    combined = destination['records'][target]
    live = combined.metadata[ANNOTATIONS_KEY]
    stale = combined.metadata[ANNOTATIONS_STALE_KEY]
    # The winner's own note still describes the canonical body; the loser's
    # note described different words, so it is archived rather than dropped.
    assert [item['content'] for item in live] == ['Checked against the ledger spec.']
    assert [item['content'] for item in stale] == [
        'The reworded copy came from an old export.',
    ]
    assert all(item['client'] == 'test-runtime' and item['model'] is None for item in (*live, *stale))

    # Every note still resolves to its authoritative event, now on the
    # converted record. Deep assurance checks exactly this linkage.
    by_id = {event.event_id: event for event in destination['event_list']}
    for item in (*live, *stale):
        event = by_id[item['event_id']]
        assert event.record_id == target
        assert event.event_type.value == 'annotated'
        assert event.metadata['content'] == item['content']

    # Receipt supplies the exact active membership. An archived source note
    # needs no invented past withdrawal date and cannot poison the snapshot.
    arrival = next(event for event in destination['event_list']
                   if event.record_id == target and event.event_type.value == 'arrived')
    with homes.receiving() as config, closing(MemoryStore(config)) as store:
        items, gaps = resolve_selected_as_of(
            ({'memory_id': target, 'channel': 'generated_memory', 'text': combined.content},),
            arrival.created_at, lambda: store,
        )
        assert not gaps and len(items) == 1
        assert [note['content'] for note in items[0]['annotations_summary']] == [live[0]['content']]


def test_references_to_native_memory_are_rewritten_and_bodies_are_not(homes) -> None:
    """Structural links move to the new identity; quoted text stays text; a
    citation of an unchanged note, quoted or not, follows it into its owned copy."""
    from daecore.memory.records.citations import CitationTarget, note_edge_identity
    from daecore.memory.records.schema import memory_id

    seeded = homes.seed_source()
    (native_id,) = homes.add_native_records([DECIMAL_NOTE], seeded=seeded)
    quoting = f'The old note {native_id} is quoted inside this body verbatim.'
    linker_id = homes.link_owned_record_to(quoting, native_id, seeded=seeded)
    note = f'This annotation quotes {native_id} as text.'
    homes.annotate_source_record(linker_id, note, cites=[native_id])
    homes.prepare_destination()

    outcome, sent = homes.receive()
    assert outcome.ok is True, outcome.to_dict()
    assert sent['ok'] is True

    target = memory_id(DECIMAL_NOTE)
    records = _destination_records(homes)
    linker = records[memory_id(quoting)]
    assert linker.linked_memory_ids == [target]
    # The body is exact user evidence and keeps the identity the user typed.
    assert native_id in linker.content
    assert target not in linker.content
    annotation = linker.metadata['annotations'][0]
    assert annotation['content'] == note
    (cited,) = annotation['citations']
    converted = records[target]
    binding = {'incarnation_id': converted.incarnation_id, 'content_revision': converted.correction_revision_identity}
    assert (cited['target_id'], cited['target_binding'], cited['target_span']) == (target, binding, None)
    assert cited['edge_id'] == note_edge_identity(
        annotation_event_id=annotation['event_id'], revision=annotation['revision'],
        target=CitationTarget(id=target, content='', binding=binding),
        source_quote=None, target_quote=None,
    )

# ---------------------------------------------------------------------------
# The destination's own sources stay independent
# ---------------------------------------------------------------------------


def test_the_destination_keeps_its_own_native_sources_and_consent(homes, capsys) -> None:
    from daecore.memory.consent import consent_state
    from daecore.memory.records.schema import memory_id

    seeded = homes.seed_source()
    claude = homes.add_claude_family()
    seeded['native_contents'] = sorted(
        seeded['native_contents'] + [
            homes.read_store(homes.source, SOURCE_USER)['records'][record_id].content
            for record_id in claude['imported_ids']
        ]
    )
    seeded['imported_ids'] = sorted(seeded['imported_ids'] + claude['imported_ids'])
    seeded['record_ids'] = sorted(seeded['record_ids'] + claude['imported_ids'])
    homes.prepare_destination()

    outcome, sent = homes.receive()
    assert outcome.ok is True, outcome.to_dict()
    assert sent['ok'] is True

    # No old-device family reached the destination's consent at all.
    with homes.as_destination():
        ledger = consent_state()
    assert ledger == {}
    status = _sync_status_json(homes, capsys)
    # Only this machine's own discovered sources are listed, none consented and
    # none carrying old-device history.
    assert all(row['consent'] != 'transferred' for row in status['sources'])
    assert all('-history@' not in row['source_ref'] for row in status['sources'])
    assert 'transferred' not in json.dumps(status)

    converted_claude = next(
        record for record in _destination_records(homes).values()
        if CLAUDE_CONTENT in record.content
    )
    assert converted_claude.workspace_id is None
    assert str(homes.source_claude_root) not in json.dumps(converted_claude.to_dict())

    before = set(_destination_records(homes))
    connected = homes.connect_local_codex_on_destination()
    assert connected.reconciled is True and connected.lifecycle == 'current'
    connected_claude = homes.connect_local_claude_on_destination()
    assert connected_claude.reconciled is True

    after = _destination_records(homes)
    # The local sources add their own imported records and overwrite none of
    # the converted memory.
    assert before.issubset(after)
    local = {record.id for record in after.values() if record.id.startswith('imp_')}
    assert local and local.isdisjoint(before)
    with homes.as_destination():
        ledger = consent_state()
    assert set(ledger) == {
        CODEX_CONSENT_KEY, 'imported:claude-code:C--destination-workspace',
    }
    assert all(entry['lifecycle'] == 'current' for entry in ledger.values())
    assert memory_id(seeded['native_contents'][0]) in after


def test_disconnecting_a_local_source_cannot_remove_converted_memory(homes) -> None:
    from daecore.sync.consent import apply_disconnect, plan_disconnect
    from tests.transfer._harness import canonical_mutation

    seeded = homes.seed_source()
    homes.prepare_destination()
    outcome, sent = homes.receive()
    assert outcome.ok is True and sent['ok'] is True
    converted = homes.destination_record_ids(seeded)

    homes.connect_local_codex_on_destination()
    with homes.as_destination():
        plan = plan_disconnect('codex')
        with canonical_mutation():
            result = apply_disconnect(plan)
    assert result.lifecycle == 'disconnected'

    remaining = set(_destination_records(homes))
    assert set(converted).issubset(remaining)
    assert not [record_id for record_id in remaining if record_id.startswith('imp_')]

# ---------------------------------------------------------------------------
# Determinism, corpus, and structural integrity
# ---------------------------------------------------------------------------


def test_the_same_source_state_always_produces_the_same_manifest(homes) -> None:
    """Conversion is a pure function of the snapshot, so a retry resumes."""
    from daecore.transfer.contracts import Endpoint
    from daecore.transfer.request import (
        new_receive_request,
        parse_receive_request,
        receive_file_bytes,
    )
    from tests.transfer._harness import free_port

    seeded = homes.seed_source()
    homes.add_native_records(
        [DECIMAL_NOTE, DECIMAL_REWORDED, OWNED_CONTENTS[1]], seeded=seeded,
    )
    request, _key = new_receive_request(endpoint=Endpoint('127.0.0.1', free_port()))

    first_manifest, first_bodies = homes.capture_snapshot(request)
    reread = parse_receive_request(receive_file_bytes(request))
    assert reread.created_at == request.created_at
    second_manifest, second_bodies = homes.capture_snapshot(reread)

    assert first_manifest.digest() == second_manifest.digest()
    assert first_manifest.as_dict() == second_manifest.as_dict()
    assert first_bodies == second_bodies
    # A retry of one request is byte-stable. A new request is a different
    # transfer occurrence, so its synthesized event identities differ even
    # though the population and accounting stay the same.
    other, _other_key = new_receive_request(endpoint=Endpoint('127.0.0.1', free_port()))
    third_manifest, third_bodies = homes.capture_snapshot(other)
    assert third_bodies != first_bodies
    assert third_manifest.counts == first_manifest.counts


def test_corpus_is_absent_and_its_citations_render_as_unavailable(homes) -> None:
    """Source files do not move; a citation to one stays a typed dead reference."""
    from daecore.memory.assurance_provider import inspect_memory_lifecycle_deep
    from daecore.memory.citation_resolution import resolve_citation_target
    from daecore.memory.records.citations import CitationError
    from daecore.memory.records.schema import ANNOTATIONS_KEY, memory_id

    corpus_ref = 'corp_' + 'ab' * 32
    seeded = homes.seed_source()
    (native_id,) = homes.add_native_records([DECIMAL_NOTE], seeded=seeded)
    homes.annotate_source_record(
        native_id,
        'The absorbed design document says the same thing.',
        cites=[corpus_ref],
    )
    homes.prepare_destination()

    outcome, sent = homes.receive()
    assert outcome.ok is True, outcome.to_dict()
    assert sent['ok'] is True

    target = memory_id(DECIMAL_NOTE)
    records = _destination_records(homes)
    annotation = records[target].metadata[ANNOTATIONS_KEY][0]
    # The citation crosses as typed historical evidence, not as a corpus row.
    assert [entry['target_id'] for entry in annotation['citations']] == [corpus_ref]
    assert not [
        record_id for record_id in records if record_id.startswith('corp_')
    ]

    # With no corpus behind it the reference resolves to nothing: it can never
    # satisfy a citation resolution.
    with pytest.raises(CitationError) as unavailable:
        resolve_citation_target(corpus_ref, store=None, corpus_resolver=None)
    assert unavailable.value.code == 'citation_target_unavailable'

    # And an intentionally excluded corpus is not an integrity fault.
    inspection = inspect_memory_lifecycle_deep(
        homes.destination, homes.destination_master(),
    )
    assert inspection.present is True
    assert inspection.consistency_faults == 0
    assert inspection.payload_faults == 0
    assert inspection.event_faults == 0
    assert inspection.correction_faults == 0
    assert inspection.reference_index_faults == 0
    assert inspection.projection_faults == 0
    assert inspection.hold_faults == 0


def test_citations_into_the_source_workspaces_travel_unchanged_and_stay_unresolved(homes, tmp_path) -> None:
    """A new device starts its workspaces over: a citation into one of the
    source's workspaces travels exactly as written, on later moves too, and
    resolves against no workspace of the destination, even one holding the
    very same file."""
    from contextlib import closing

    from daecore.memory.records.citations import CitationInput
    from daecore.security.key_material import derive_index_key, resolve_master
    from daecore.storage.citation_reading import NOT_AVAILABLE, IndexCitationView
    from daecore.storage.connections import open_db_readonly
    from daecore.storage.index_generations import resolve_index_path
    from tests._helpers.document_targets import document_target
    from tests._helpers.evidence_ids import corp_ref
    from tests.transfer._harness import DESTINATION_USER as SECOND_USER
    from tests.transfer._harness import TransferHomes

    deploy = '# Deploys\n\nRebuild the index before every deploy.\n'
    passage = corp_ref('deploy notes')
    homes.seed_source(imported=False, owned=1)
    citing_id = homes.remember_on_source(
        'Deploys rebuild the index first.',
        citations=(CitationInput(passage, target_quote='before every deploy'),),
        corpus_resolver={passage: document_target(passage, deploy, scope='ws-notes', path='docs/deploy.md')}.get,
    )
    (cited,) = homes.read_store(homes.source, SOURCE_USER)['records'][citing_id].citations
    homes.prepare_destination()
    (homes.workspace / 'docs' / 'deploy.md').write_text(deploy, encoding='utf-8')

    outcome, sent = homes.receive()
    assert outcome.ok is True, outcome.to_dict()
    assert sent['ok'] is True
    (arrived,) = _destination_records(homes)[citing_id].citations
    assert arrived == cited
    with homes.receiving() as config:
        master = resolve_master(config=config, home=homes.destination)
        index = resolve_index_path(pathlib.Path(config.index_path))
        key = derive_index_key(bytes(master.key))
        with closing(open_db_readonly(index, encryption_key=key, allow_wal=True)) as conn:
            view = IndexCitationView(conn, ('ws-destination',))
            assert view.read(arrived['target_binding'], quote=arrived['target_quote']) is NOT_AVAILABLE

    onward = TransferHomes(tmp_path / 'second-move', source_user=SECOND_USER)
    onward.source = homes.destination
    onward.source_codex_root = homes.destination_codex_root
    onward.prepare_destination()
    second, forwarded = onward.receive()
    assert second.ok is True, second.to_dict()
    assert forwarded['ok'] is True
    (again,) = onward.read_store(onward.destination, SECOND_USER)['records'][citing_id].citations
    assert again == cited


@pytest.mark.parametrize('retired', [False, True])
def test_a_second_move_carries_converted_memory_as_ordinary_owned_memory(homes, tmp_path, retired) -> None:
    """Converted memory is owned here, so the next device receives it as owned.

    Nothing re-converts it and nothing re-counts it: on the second hop it is
    preserved memory whose provenance still records where the wording began.
    """
    from contextlib import closing
    from datetime import timedelta

    from daecore.config import load_config
    from daecore.memory.canonical.errors import MemoryStoreIntegrityError
    from daecore.memory.records.continuity_provenance import (
        CONTINUITY_PROVENANCE_KEY,
        CONTINUITY_TRANSFER_SUBTYPE,
    )
    from daecore.memory.records.schema import MemoryEvent, MemoryEventType, memory_id
    from daecore.memory.store import MemoryStore
    from tests.transfer._harness import DESTINATION_USER as SECOND_USER
    from tests.transfer._harness import TransferHomes, canonical_mutation

    seeded = homes.seed_source()
    (native_id,) = homes.add_native_records([DECIMAL_NOTE], seeded=seeded)
    local_types = ('hold_created', 'hold_revalidation_failed', 'hold_released', 'restamped', 'classified')
    with homes.as_source(), closing(MemoryStore(load_config())) as store, canonical_mutation():
        native = store.get(native_id)
        store.backend.commit_record_events([native], [
            MemoryEvent(record_id=native.id, event_type=MemoryEventType(kind), created_at=native.updated_at)
            for kind in local_types
        ])
    if retired:
        homes.withdraw_source_native_record(native_id)
    homes.prepare_destination()
    first, sent = homes.receive()
    assert first.ok is True, first.to_dict()
    assert sent['ok'] is True

    target = memory_id(DECIMAL_NOTE)
    first_store = homes.read_store(homes.destination, SECOND_USER)
    converted = first_store['records'][target]
    assert not set(local_types) & {event.event_type.value for event in first_store['event_list']}
    first_arrival = next(event for event in first_store['event_list']
                         if event.record_id == target and event.event_type.value == 'arrived')
    assert first_arrival.metadata['lifecycle_credit'] is (not retired)
    assert converted.origin_subtype == CONTINUITY_TRANSFER_SUBTYPE

    # The first destination becomes the second transfer's source, under the
    # operator name whose machine key opens it.
    onward = TransferHomes(tmp_path / 'second-move', source_user=SECOND_USER)
    onward.source = homes.destination
    onward.source_codex_root = homes.destination_codex_root
    onward.prepare_destination()

    second, forwarded = onward.receive()

    assert second.ok is True, second.to_dict()
    assert forwarded['ok'] is True
    assert second.offered_counts['converted_native_records'] == 0
    assert second.offered_counts['combined_native_duplicates'] == 0
    assert second.offered_counts['preserved_records'] == second.offered_counts['records']
    assert second.counts['converted_records'] == len(seeded['native_contents'])
    assert second.counts['records'] == first.counts['records']

    moved = onward.read_store(onward.destination, SECOND_USER)['records'][target]
    assert moved.content == converted.content
    assert moved.origin_subtype == CONTINUITY_TRANSFER_SUBTYPE
    assert moved.metadata[CONTINUITY_PROVENANCE_KEY] == (
        converted.metadata[CONTINUITY_PROVENANCE_KEY]
    )
    arrivals = [event for event in onward.read_store(onward.destination, SECOND_USER)['event_list']
                if event.record_id == target and event.event_type.value == 'arrived']
    assert not set(local_types) & {
        event.event_type.value for event in onward.read_store(onward.destination, SECOND_USER)['event_list']
    }
    assert len(arrivals) == 2
    carried = next(event for event in arrivals if event.event_id == first_arrival.event_id)
    assert carried.created_at == first_arrival.created_at
    assert carried.metadata['lifecycle_credit'] is False
    assert moved.dormancy_basis_event_id != first_arrival.event_id
    assert moved.is_current is (not retired)
    new_arrival = next(event for event in arrivals if event.event_id != first_arrival.event_id)
    assert new_arrival.metadata['lifecycle_credit'] is (not retired)
    if retired:
        withdrawn = [event for event in onward.read_store(onward.destination, SECOND_USER)['event_list']
                     if event.record_id == target and event.event_type.value == 'source_withdrawn']
        assert len(withdrawn) == 1, 'withdrawal remains state history on later moves'

    # Source first-seen provenance cannot date the current body. Its first
    # recorded owned arrival stays the history boundary across later moves.
    with onward.receiving() as config:
        with closing(MemoryStore(config)) as store:
            assert list(store.backend.historical_versions_at(target, first_arrival.created_at - timedelta(microseconds=1))) == []
            expected = [] if retired else [target]
            assert [record.id for record in store.backend.historical_versions_at(target, first_arrival.created_at)] == expected
            connection = store.backend._connection()
            connection.execute("DELETE FROM events WHERE record_id = ? AND event_type = 'arrived'", (target,))
            connection.commit()
            with pytest.raises(MemoryStoreIntegrityError, match='no recorded arrival'):
                list(store.backend.historical_versions_at(target, first_arrival.created_at))


def test_a_second_move_cannot_reintroduce_forgotten_converted_memory(homes, tmp_path) -> None:
    """Continuity-derived text stays fenced on later hops, not only conversion."""

    from daecore.memory.records.schema import memory_id
    from tests.transfer._harness import DESTINATION_USER as SECOND_USER
    from tests.transfer._harness import TransferHomes

    seeded = homes.seed_source()
    homes.add_native_records([DECIMAL_NOTE], seeded=seeded)
    homes.prepare_destination()
    first, sent = homes.receive()
    assert first.ok is True, first.to_dict()
    assert sent['ok'] is True

    target = memory_id(DECIMAL_NOTE)
    onward = TransferHomes(tmp_path / 'second-move-erasure', source_user=SECOND_USER)
    onward.source = homes.destination
    onward.source_codex_root = homes.destination_codex_root
    onward.prepare_destination()
    assert onward.seal_destination_erasure(target, 'f' * 64) >= 1

    second, forwarded = onward.receive()

    assert second.ok is True, second.to_dict()
    assert forwarded['ok'] is True, forwarded
    assert second.erasure_withheld == 1
    assert target not in onward.read_store(onward.destination, SECOND_USER)['records']


def test_the_old_machines_own_state_never_reaches_the_destination(homes) -> None:
    """A withdrawal event carries the old device's paths; conversion drops them."""
    from daecore.memory.records.schema import memory_id
    from daecore.transfer.members import host_fields_in

    seeded = homes.seed_source()
    source_records = homes.read_store(homes.source, homes.source_user)['records']
    assert any(record.metadata.get('_daecore_header_length', 0) > 0 for record in source_records.values())
    (native_id,) = homes.add_native_records([DECIMAL_NOTE], seeded=seeded)
    homes.withdraw_source_native_record(native_id)
    homes.prepare_destination()

    outcome, sent = homes.receive()
    assert outcome.ok is True, outcome.to_dict()
    assert sent['ok'] is True

    destination = homes.read_store(homes.destination, DESTINATION_USER)
    target = memory_id(DECIMAL_NOTE)
    withdrawn = [
        event for event in destination['event_list']
        if event.record_id == target and event.event_type.value == 'source_withdrawn'
    ]
    assert len(withdrawn) == 1
    assert withdrawn[0].metadata == {}
    # The record is honestly not current: the old source had removed it.
    assert destination['records'][target].is_current is False

    for payload in (
        [record.to_dict() for record in destination['records'].values()],
        [event.to_dict() for event in destination['event_list']],
    ):
        assert host_fields_in(payload) == set()
    blob = json.dumps([
        [record.to_dict() for record in destination['records'].values()],
        [event.to_dict() for event in destination['event_list']],
    ])
    assert 'old-device' not in blob
    assert CODEX_CONSENT_KEY not in blob
    assert '_daecore_header_length' not in blob


def test_a_withheld_native_does_not_validate_events_that_cannot_travel(homes) -> None:
    """Permanent erasure decides withholding before native-event interpretation."""

    from daecore.memory.records.schema import MemoryEventType, memory_id

    seeded = homes.seed_source()
    (native_id,) = homes.add_native_records([DECIMAL_NOTE], seeded=seeded)
    homes.append_source_lifecycle_event(
        native_id,
        event_type=MemoryEventType.RETURNED.value,
    )
    target = memory_id(DECIMAL_NOTE)
    assert homes.seal_source_erasure(target, 'e' * 64) >= 1
    homes.converge_source_erasure()
    homes.prepare_destination()

    outcome, sent = homes.receive()

    assert outcome.ok is True, outcome.to_dict()
    assert sent['ok'] is True, sent
    assert sent['withheld_native_records'] == 1
    assert target not in _destination_records(homes)

# ---------------------------------------------------------------------------
# Forgotten memory is never re-owned by a move
# ---------------------------------------------------------------------------


def test_a_native_mirror_of_forgotten_memory_is_withheld_not_re_owned(homes) -> None:
    """Permanent erasure keys the identity as well as the incarnation.

    Forgetting an owned memory leaves any native mirror of the same words on
    the source, because that mirror is source-owned. Converting it would
    re-create the erased identity as editable owned memory with no operator
    action, so the source keeps the mirror back, scrubs every reference to
    it, and reports the count. A citation of the mirror goes too: it names the
    forgotten words and quotes them.
    """
    from daecore.memory.records.citations import CitationInput
    from daecore.memory.records.schema import memory_id

    seeded = homes.seed_source()
    forgotten_body = OWNED_CONTENTS[0]
    target = memory_id(forgotten_body)
    assert target in seeded['owned_ids']
    # The seeded source already carries its own native memory, which converts
    # normally; only the mirror of the forgotten statement is held back.
    unrelated_natives = len(seeded['imported_ids'])
    native_ids = homes.add_native_records([forgotten_body], seeded=seeded)
    linker = homes.link_owned_record_to(
        'An owned memory that links to the mirror.', native_ids[0], seeded=seeded,
    )
    citing = homes.remember_on_source(
        'An owned memory that quotes the mirror.',
        citations=(CitationInput(native_ids[0], target_quote='startup readiness'),),
    )
    seeded['owned_ids'] = sorted(seeded['owned_ids'] + [citing])
    request_id = homes.schedule_source_forget(target)
    assert homes.sweep_source_forgets() == [request_id]
    homes.converge_source_erasure()
    source = homes.read_store(homes.source, SOURCE_USER)['records']
    assert target not in source
    assert native_ids[0] in source
    homes.prepare_destination()

    outcome, sent = homes.receive()

    assert outcome.ok is True, outcome.to_dict()
    assert sent['ok'] is True, sent
    assert sent['withheld_native_records'] == 1
    assert outcome.withheld_native_records == 0
    assert sent['offered_counts']['converted_native_records'] == unrelated_natives
    assert sent['offered_counts']['combined_native_duplicates'] == 0
    assert sent['offered_counts']['records'] == (
        len(seeded['owned_ids']) - 1 + unrelated_natives
    )
    assert sent['counts'] == outcome.counts
    destination = homes.read_store(homes.destination, DESTINATION_USER)
    assert target not in destination['records']
    assert destination['records'][linker].linked_memory_ids == []
    assert destination['records'][citing].citations == []
    blob = json.dumps([
        [record.to_dict() for record in destination['records'].values()],
        [event.to_dict() for event in destination['event_list']],
    ], default=str)
    for forgotten in (target, native_ids[0], 'startup readiness'):
        assert forgotten not in blob
    assert native_ids[0] in homes.read_store(homes.source, SOURCE_USER)['records']


def test_deliberately_remembering_forgotten_text_lets_its_mirror_fold_in_again(homes) -> None:
    """The identity marker blocks automatic re-derivation and nothing else.

    A ``remember`` of the same words mints a new admissible incarnation, and
    from then on a native mirror folds onto that deliberate record exactly as
    it would onto any owned memory.
    """
    from daecore.memory.records.continuity_provenance import (
        CONTINUITY_PROVENANCE_KEY,
        CONTINUITY_TRANSFER_SUBTYPE,
    )
    from daecore.memory.records.schema import memory_id

    seeded = homes.seed_source()
    body = OWNED_CONTENTS[0]
    target = memory_id(body)
    homes.add_native_records([body], seeded=seeded)
    request_id = homes.schedule_source_forget(target)
    assert homes.sweep_source_forgets() == [request_id]
    homes.converge_source_erasure()
    assert homes.remember_on_source(body) == target
    homes.prepare_destination()

    outcome, sent = homes.receive()

    assert outcome.ok is True, outcome.to_dict()
    assert sent['withheld_native_records'] == 0
    assert sent['offered_counts']['combined_native_duplicates'] == 1
    moved = _destination_records(homes)[target]
    assert moved.origin_subtype != CONTINUITY_TRANSFER_SUBTYPE
    assert moved.metadata[CONTINUITY_PROVENANCE_KEY]['combined'] == 1

# ---------------------------------------------------------------------------
# Absorption on later moves
# ---------------------------------------------------------------------------


def test_a_later_move_absorbs_onto_memory_that_already_absorbed(homes, tmp_path) -> None:
    """Each absorption is its own event, and provenance folds instead of resetting.

    An operator's Claude and Codex files follow them from machine to machine,
    so the same statement folds onto the same owned memory on every hop --
    under the same native identity, because that identity is derived from the
    source path rather than the device. The second absorption must still mint
    its own event, and the record must keep saying where and when the wording
    first appeared.
    """
    from daecore.memory.records.continuity_provenance import CONTINUITY_PROVENANCE_KEY
    from daecore.memory.records.schema import memory_id
    from tests.transfer._harness import DESTINATION_USER as SECOND_USER
    from tests.transfer._harness import TransferHomes

    seeded = homes.seed_source()
    body = OWNED_CONTENTS[0]
    target = memory_id(body)
    first_natives = homes.add_native_records([body, '\ufeff' + body], seeded=seeded)
    homes.prepare_destination()
    first, sent = homes.receive()
    assert first.ok is True, first.to_dict()
    assert sent['ok'] is True
    arrived = _destination_records(homes)[target]
    first_provenance = arrived.metadata[CONTINUITY_PROVENANCE_KEY]
    assert first_provenance['kinds'] == ['codex']
    assert first_provenance['combined'] == 2

    # The operator's Codex files follow them, so the new device consents the
    # same source and re-imports the same statement from the same relative
    # path -- which mints the *same* native identity it had on the old device.
    homes.connect_local_codex_on_destination()
    onward = TransferHomes(tmp_path / 'second-move', source_user=SECOND_USER)
    onward.source = homes.destination
    onward.source_codex_root = homes.destination_codex_root
    later = datetime(2026, 8, 1, 9, 0, tzinfo=UTC)
    repeated = onward.add_native_records(
        [body],
        seeded={'native_contents': [], 'imported_ids': [], 'record_ids': []},
        base=later,
    )
    assert repeated[0] in first_natives, 'the collision this test exists for did not occur'
    onward.prepare_destination()

    second, forwarded = onward.receive()

    assert second.ok is True, second.to_dict()
    assert forwarded['ok'] is True
    assert second.offered_counts['combined_native_duplicates'] == 1
    final = onward.read_store(onward.destination, SECOND_USER)
    moved = final['records'][target]
    provenance = moved.metadata[CONTINUITY_PROVENANCE_KEY]
    assert provenance['kinds'] == ['codex']
    assert provenance['combined'] == 3
    assert provenance['first_seen_at'] == first_provenance['first_seen_at']
    assert provenance['last_seen_at'] >= first_provenance['last_seen_at']
    # Identity-collapse provenance survives each move; ordinary reinforcement
    # usage stays on its original installation.
    absorbed = [
        event for event in final['event_list']
        if event.record_id == target and event.event_type.value == 'reinforced'
        and event.metadata.get('lifecycle_credit') is False
    ]
    assert len(absorbed) == 2
    assert len({event.event_id for event in absorbed}) == 2
    assert all(event.event_type.value == 'reinforced' for event in absorbed)


def test_a_superseded_owned_memory_absorbs_its_native_duplicate_without_revival(homes) -> None:
    """A corrected statement's old revision still absorbs its mirror, frozen."""
    from daecore.memory.records.continuity_provenance import CONTINUITY_PROVENANCE_KEY
    from daecore.memory.records.schema import memory_id

    seeded = homes.seed_source()
    old_body = OWNED_CONTENTS[0]
    target = memory_id(old_body)
    winner = homes.supersede_on_source(target, 'A corrected statement replacing the old one.')
    homes.add_native_records([old_body], seeded=seeded)
    before = homes.read_store(homes.source, SOURCE_USER)['records'][target]
    assert before.superseded_by == winner
    homes.prepare_destination()

    outcome, sent = homes.receive()

    assert outcome.ok is True, outcome.to_dict()
    assert sent['offered_counts']['combined_native_duplicates'] == 1
    destination = homes.read_store(homes.destination, DESTINATION_USER)
    moved = destination['records'][target]
    assert moved.superseded_by == winner
    assert moved.is_current is False
    assert moved.dormant_at == before.dormant_at
    assert moved.metadata[CONTINUITY_PROVENANCE_KEY]['combined'] == 1
    absorbed = [
        event for event in destination['event_list']
        if event.record_id == target and event.event_type.value == 'reinforced'
        and event.metadata.get('lifecycle_credit') is False
    ]
    assert len(absorbed) == 1
    assert absorbed[0].event_type.value == 'reinforced'

# ---------------------------------------------------------------------------
# Refusals name something the operator can open
# ---------------------------------------------------------------------------


def test_a_native_collapse_larger_than_the_phrasing_fifo_still_transfers(homes) -> None:
    from daecore.memory.records.schema import (
        ALTERNATE_PHRASINGS_CAP,
        ALTERNATE_PHRASINGS_KEY,
        memory_id,
    )

    seeded = homes.seed_source()
    # Six newline positions provide distinct byte representations of one
    # body; whitespace within lines is deliberately not equivalent anymore.
    wordings = [''.join(f'Line {line}' + ('\r\n' if index & (1 << line) else '\n')
                        for line in range(6))
                for index in range(ALTERNATE_PHRASINGS_CAP + 2)]
    assert len(set(wordings)) == ALTERNATE_PHRASINGS_CAP + 2
    assert len({memory_id(text) for text in wordings}) == 1
    homes.add_native_records(wordings, seeded=seeded)
    homes.prepare_destination()

    outcome, sent = homes.receive()

    assert outcome.ok is True, outcome.to_dict()
    assert sent['ok'] is True
    record = _destination_records(homes)[memory_id(wordings[0])]
    phrasings = record.metadata[ALTERNATE_PHRASINGS_KEY]
    assert len(phrasings) == ALTERNATE_PHRASINGS_CAP
    assert record.content not in phrasings
    assert set(phrasings).issubset(wordings)


def test_every_event_type_has_an_explicit_conversion_ruling() -> None:
    """A new event type must be classified before it can appear on a mirror."""
    from daecore.memory.records.schema import MemoryEventType
    from daecore.transfer.contracts import TransferRefusal
    from daecore.transfer.convert import (
        classify_native_event,
        transferable_native_event_types,
    )

    owned_only = {
        MemoryEventType.RETURNED.value,
        MemoryEventType.REAFFIRMED.value,
        MemoryEventType.ARRIVED.value,
        MemoryEventType.REINFORCED.value,
        MemoryEventType.TIER_MODE_CHANGED.value,
        MemoryEventType.SUPERSEDED.value,
        MemoryEventType.CORRECTION_REVERTED.value,
        # Mirrored memory cannot assert citations, so a citation change on a
        # native record is a source the destination cannot interpret.
        MemoryEventType.CITATIONS_CHANGED.value,
    }
    kept = transferable_native_event_types()
    local = {
        MemoryEventType.HOLD_CREATED.value, MemoryEventType.HOLD_RELEASED.value,
        MemoryEventType.HOLD_REVALIDATION_FAILED.value,
        MemoryEventType.RESTAMPED.value, MemoryEventType.CLASSIFIED.value,
    }
    assert not kept & local
    assert {member.value for member in MemoryEventType} == (
        kept | owned_only | local | {MemoryEventType.CREATED.value}
    )
    assert classify_native_event(MemoryEventType.CREATED.value, 'imp_x') == 'drop'
    for event_type in sorted(local):
        assert classify_native_event(event_type, 'imp_x') == 'drop'
    for event_type in sorted(kept):
        assert classify_native_event(event_type, 'imp_x') == 'keep'
    for event_type in sorted(owned_only):
        with pytest.raises(TransferRefusal) as refused:
            classify_native_event(event_type, 'imp_x')
        assert refused.value.code == 'source_state_inconsistent'


def test_destination_identity_marker_blocks_conversion_not_explicit_owned_move(homes) -> None:
    """Identity-only erasure fences automatic native conversion, not owned memory."""
    from daecore.memory.records.schema import memory_id

    seeded = homes.seed_source()
    native_body = 'A statement the destination already decided to forget.'
    homes.add_native_records([native_body], seeded=seeded)
    preserved_body = OWNED_CONTENTS[0]
    homes.prepare_destination()

    converted_target = memory_id(native_body)
    preserved_target = memory_id(preserved_body)
    # Neither exact-incarnation marker can match the arriving row. The
    # identity-only marker still blocks the native row this request would
    # automatically convert, while the explicitly transferred owned record is
    # admitted under its foreign incarnation.
    assert homes.seal_destination_erasure(converted_target, 'a' * 64) >= 1
    assert homes.seal_destination_erasure(preserved_target, 'b' * 64) >= 1

    outcome, sent = homes.receive()

    assert outcome.ok is True, outcome.to_dict()
    assert sent['ok'] is True, sent
    assert outcome.erasure_withheld == 1
    assert outcome.counts['records'] == sent['offered_counts']['records'] - 1
    destination = homes.read_store(homes.destination, DESTINATION_USER)
    assert converted_target not in destination['records']
    assert preserved_target in destination['records']
    assert not any(
        event.record_id == converted_target for event in destination['event_list']
    )
    assert not any(
        converted_target in json.dumps(record.to_dict(), default=str)
        for record in destination['records'].values()
    )


def test_absorbing_natives_keeps_the_owned_records_authorship_chain(homes) -> None:
    """An authorship chain records who corrected a memory, and a merge is not that.

    Only supersession and merge write the chain, and mirrored memory cannot
    take either action, so a native record never brings one. The record it
    folds onto keeps its own exactly, alongside the notes that arrive.
    """
    from daecore.memory.records.authorship import AUTHORS_KEY
    from daecore.memory.records.schema import ANNOTATIONS_KEY, memory_id

    seeded = homes.seed_source()
    owned_body = OWNED_CONTENTS[1]
    target = memory_id(owned_body)
    homes.supersede_on_source(target, 'A sharper statement of the same point.')
    native_ids = homes.add_native_records([owned_body], seeded=seeded)
    homes.annotate_source_record(
        native_ids[0], 'Written against the mirror on the old device.',
    )
    before = homes.read_store(homes.source, SOURCE_USER)['records']
    owned_authors = before[target].metadata.get(AUTHORS_KEY) or []
    assert [entry['action'] for entry in owned_authors] == ['superseded']
    assert not (before[native_ids[0]].metadata.get(AUTHORS_KEY) or []), (
        'mirrored memory cannot take a correction action, so it has no chain'
    )
    homes.prepare_destination()

    outcome, _sent = homes.receive()

    assert outcome.ok is True, outcome.to_dict()
    moved = _destination_records(homes)[target]
    assert moved.metadata[AUTHORS_KEY] == owned_authors
    assert [item['content'] for item in moved.metadata[ANNOTATIONS_KEY]] == [
        'Written against the mirror on the old device.'
    ]


def test_every_host_field_the_importer_writes_is_named_by_the_guard(homes) -> None:
    """Guard the metadata real imports produce, including keys held in constants."""
    from daecore.transfer.members import HOST_FIELDS

    homes.seed_source()
    homes.add_claude_family()
    records = homes.read_store(homes.source, homes.source_user)['records'].values()
    written = {
        key for record in records if record.origin.value == 'imported'
        for key in record.metadata if key.startswith('_daecore_')
    }
    assert {'_daecore_source_id', '_daecore_source_consent_key'} <= written
    assert written <= HOST_FIELDS


@pytest.mark.parametrize('field', ['created_at', 'id', 'at', 'event_id'])
@pytest.mark.parametrize('damage', ['missing', None, ''])
def test_conversion_refuses_missing_ordering_facts_without_fabricating_dates(field, damage):
    from copy import deepcopy

    from daecore.transfer.contracts import TransferRefusal
    from daecore.transfer.convert import NativeTarget, merge_native_into_owned
    from tests._helpers.records import make_record

    owned = make_record('An existing owned statement.').to_dict()
    native = make_record(owned['content'], origin='imported', origin_subtype='codex')
    target = NativeTarget(owned['id'])
    target.observe(record=native, kind='codex')
    payload = native.to_dict()
    if field in {'at', 'event_id'}:
        note = make_annotation('A retained note.')
        payload['metadata']['annotations'] = [note]
        damaged = note
    else:
        damaged = payload
    if damage == 'missing':
        damaged.pop(field)
    else:
        damaged[field] = damage
    before = deepcopy(payload)
    with pytest.raises(TransferRefusal) as refused:
        merge_native_into_owned(owned, target, contributors=[payload])
    assert refused.value.code == 'source_state_inconsistent'
    assert payload == before


@pytest.mark.parametrize('created_at', ['2026-09-01T00:00:00Z', '2026-09-01T00:00:00'])
def test_a_full_owned_note_set_refuses_one_more_native_note_but_takes_a_wording(created_at) -> None:
    """Active notes are a ceiling: a collision that would exceed it refuses before mutation."""
    from daecore.memory.records.schema import (
        ALTERNATE_PHRASINGS_CAP,
        ALTERNATE_PHRASINGS_KEY,
        ANNOTATIONS_KEY,
        ANNOTATIONS_STORED_CAP,
        memory_id,
    )
    from daecore.transfer.convert import NativeTarget, merge_native_into_owned
    from tests._helpers.evidence_ids import evt_ref, imp_ref
    from tests._helpers.records import make_record

    body = 'A capped owned record can still move to another installation.'
    owned = make_record(body)
    old_phrasings = [f'older wording {index}' for index in range(ALTERNATE_PHRASINGS_CAP)]
    old_notes = [
        make_annotation(
            f'older note {index}', event_id=evt_ref(f'old annotation {index}'),
            at=f'2026-08-{index + 1:02d}T00:00:00Z',
        )
        for index in range(ANNOTATIONS_STORED_CAP)
    ]
    owned.metadata = {
        ALTERNATE_PHRASINGS_KEY: old_phrasings,
        ANNOTATIONS_KEY: old_notes,
    }
    incoming_phrasing = 'newest wording from native memory'
    incoming_note = make_annotation(
        'newest note from native memory', event_id=evt_ref('new annotation'), at='2026-09-01T00:00:00Z',
    )
    note_contributor = {
        'id': imp_ref('one more native copy'),
        'created_at': created_at,
        'content': body,
        'metadata': {ANNOTATIONS_KEY: [incoming_note]},
        'linked_memory_ids': [],
    }
    phrasing_contributor = {
        'id': imp_ref('one more native wording'),
        'created_at': created_at,
        'content': incoming_phrasing,
        'metadata': {},
        'linked_memory_ids': [],
    }
    when = datetime(2026, 9, 1, tzinfo=UTC)
    target = NativeTarget(
        target_id=memory_id(body),
        kinds={'codex'},
        first_seen=when,
        last_seen=when,
        any_current=True,
        count=2,
    )

    from daecore.transfer.contracts import TransferRefusal

    with pytest.raises(TransferRefusal) as refused:
        merge_native_into_owned(
            owned.to_dict(),
            target,
            contributors=[note_contributor, phrasing_contributor],
        )
    assert refused.value.code == 'source_state_inconsistent' and 'ceiling' in str(refused.value)

    merged = merge_native_into_owned(
        owned.to_dict(),
        target,
        contributors=[phrasing_contributor],
    )
    assert merged['metadata'][ALTERNATE_PHRASINGS_KEY] == old_phrasings
    assert merged['metadata'][ANNOTATIONS_KEY] == old_notes


def test_note_edits_and_withdrawals_cross_with_their_chain(homes) -> None:
    """A converted record's note events still replay to the notes it carries."""
    from daecore.memory.records.annotations import annotations_match, reduce_annotations
    from daecore.memory.records.schema import ANNOTATIONS_KEY, memory_id

    seeded = homes.seed_source()
    (first,) = homes.add_native_records([DECIMAL_NOTE], seeded=seeded)
    kept = homes.annotate_source_record(first, 'First draft of the note.')
    edited = homes.revise_source_note(
        first, event_id=kept['annotation_event_id'], revision=kept['annotation_revision'],
        content='Second draft of the note.',
    )
    gone = homes.annotate_source_record(first, 'A note the operator withdrew.')
    homes.revise_source_note(
        first, event_id=gone['annotation_event_id'], revision=gone['annotation_revision'],
    )
    homes.prepare_destination()

    outcome, sent = homes.receive()
    assert outcome.ok is True, outcome.to_dict()
    assert sent['ok'] is True

    target = memory_id(DECIMAL_NOTE)
    destination = homes.read_store(homes.destination, DESTINATION_USER)
    live = destination['records'][target].metadata[ANNOTATIONS_KEY]
    assert [(item['content'], item['revision']) for item in live] == [
        ('Second draft of the note.', edited['annotation_revision']),
    ]
    events = [event for event in destination['event_list'] if event.record_id == target]
    assert sorted(
        event.event_type.value for event in events if event.event_type.value.startswith('annotat')
    ) == ['annotated', 'annotated', 'annotation_edited', 'annotation_withdrawn']
    # Deep assurance replays exactly this chain against the denormalized notes.
    replayed, consistent = reduce_annotations(events)
    assert consistent and annotations_match(live, replayed)


def test_citations_of_unchanged_native_memory_follow_it_and_a_duplicate_keeps_its_locator(homes) -> None:
    """A citation of a note that still holds the cited text becomes a citation
    of its owned copy -- in the body, its history and a correction reason. Two
    copies of one passage in two files become one owned memory, so of two
    citations quoting the same words the same way only one can convert; the
    other keeps its locator into the old file."""
    from daecore.memory.records.citations import (
        CitationInput,
        CitationTarget,
        edge_identity,
        reason_edge_identity,
        reduce_citations,
    )
    from daecore.memory.records.schema import memory_id

    seeded = homes.seed_source()
    first, second = homes.add_native_records([DECIMAL_NOTE, DECIMAL_NOTE], seeded=seeded)
    quote = 'never a binary float'
    citing_body = f'Money handling follows the decimal rule in {first}.'
    citing_id = homes.remember_on_source(
        citing_body,
        citations=(CitationInput(first, target_quote=quote), CitationInput(second, target_quote=quote)),
    )
    stale_id = homes.remember_on_source('Money handling may use floats.')
    winner_id = homes.supersede_on_source(
        stale_id, 'Money handling never uses floats.',
        reason_citations=(CitationInput(first, source_quote='corrected'),),
    )
    source = homes.read_store(homes.source, SOURCE_USER)['records'][citing_id]
    homes.prepare_destination()

    outcome, sent = homes.receive()
    assert outcome.ok is True, outcome.to_dict()
    assert sent['ok'] is True

    target = memory_id(DECIMAL_NOTE)
    destination = homes.read_store(homes.destination, DESTINATION_USER)
    records = destination['records']
    assert target in records and first not in records and second not in records
    converted = records[target]
    binding = {'incarnation_id': converted.incarnation_id, 'content_revision': converted.correction_revision_identity}
    owned = CitationTarget(id=target, content=converted.content, binding=binding)
    citing = records[citing_id]
    assert citing.content == citing_body
    lower, higher = sorted(source.citations, key=lambda entry: entry['edge_id'])
    (moved,) = [entry for entry in citing.citations if entry['target_id'] == target]
    assert (moved['target_binding'], moved['source_quote'], moved['target_quote']) == (binding, lower['source_quote'], quote)
    assert converted.content.encode()[moved['target_span'][0]:moved['target_span'][1]] == quote.encode()
    assert moved['edge_id'] == edge_identity(
        source_id=citing.id, source_incarnation_id=citing.incarnation_id, target=owned,
        source_quote=lower['source_quote'], target_quote=quote,
    )
    assert [entry for entry in citing.citations if entry['target_id'] != target] == [higher]
    history = [
        event for event in destination['event_list']
        if event.record_id == citing.id and event.event_type.value == 'citations_changed'
    ]
    replayed, revision, consistent = reduce_citations(history, incarnation_id=citing.incarnation_id)
    assert consistent and revision == citing.citations_revision
    assert sorted(item['edge_id'] for item in replayed) == sorted(entry['edge_id'] for entry in citing.citations)

    (superseded,) = [
        event for event in destination['event_list']
        if event.record_id == stale_id and event.event_type.value == 'superseded'
    ]
    (reason,) = superseded.metadata['reason_citations']
    assert (reason['target_id'], reason['target_binding']) == (target, binding)
    assert reason['edge_id'] == reason_edge_identity(
        correction_id=superseded.metadata['correction_id'], target=owned,
        source_quote='corrected', target_quote=None,
    )
    assert records[winner_id].is_current

    # Citations of memory the destination does not hold are evidence, not faults.
    from daecore.memory.assurance_provider import inspect_memory_lifecycle_deep

    inspection = inspect_memory_lifecycle_deep(homes.destination, homes.destination_master())
    assert inspection.present is True
    assert (
        inspection.consistency_faults, inspection.payload_faults, inspection.event_faults,
        inspection.correction_faults, inspection.reference_index_faults, inspection.projection_faults,
    ) == (0, 0, 0, 0, 0, 0)


def test_a_citation_whose_note_changed_after_it_was_cited_keeps_its_locator(homes) -> None:
    """The note file no longer holds the text as cited, so converting the citation
    would present changed support as freshly checked; it keeps its locator."""
    from daecore.memory.records.citations import CitationInput
    from daecore.memory.records.schema import memory_id

    seeded = homes.seed_source()
    (native_id,) = homes.add_native_records([DECIMAL_NOTE], seeded=seeded)
    citing_id = homes.remember_on_source(
        'Money handling follows the decimal rule.',
        citations=(CitationInput(native_id, target_quote='never a binary float'),),
    )
    written = homes.read_store(homes.source, SOURCE_USER)['records'][citing_id].citations
    edited = f'{DECIMAL_NOTE} Round half to even.'
    homes.resync_native_record(native_id, edited)
    homes.prepare_destination()

    outcome, sent = homes.receive()
    assert outcome.ok is True, outcome.to_dict()
    assert sent['ok'] is True

    records = _destination_records(homes)
    assert memory_id(edited) in records
    assert records[citing_id].citations == written

    # Citations of memory the destination does not hold are evidence, not faults.
    from daecore.memory.assurance_provider import inspect_memory_lifecycle_deep

    inspection = inspect_memory_lifecycle_deep(homes.destination, homes.destination_master())
    assert inspection.present is True
    assert (
        inspection.consistency_faults, inspection.payload_faults, inspection.event_faults,
        inspection.correction_faults, inspection.reference_index_faults, inspection.projection_faults,
    ) == (0, 0, 0, 0, 0, 0)


def test_carried_native_citation_never_binds_a_same_keyed_destination_file(homes) -> None:
    from contextlib import closing, contextmanager

    from daecore import storage
    from daecore.config import load_config
    from daecore.memory import index_projection
    from daecore.memory.consent import consent_state
    from daecore.memory.records.citations import CitationInput
    from daecore.memory.store import MemoryStore
    from daecore.server.search.link_walks import ContinuationCache, WalkRequest
    from daecore.server.search.links import explore_page, link_access, recall_support
    from daecore.storage.citation_reading import IndexCitationView
    from tests._helpers.serving_index import create_index
    from tests.transfer._harness import canonical_mutation

    native_files = {'raw_memories.md': DECIMAL_NOTE}
    seeded = homes.seed_source(native_files=native_files)
    (native_id,) = seeded['imported_ids']
    citing_id = homes.remember_on_source(
        'Money handling follows the decimal rule.',
        citations=(CitationInput(native_id, target_quote='never a binary float'),),
    )
    written = homes.read_store(homes.source, SOURCE_USER)['records'][citing_id].citations
    homes.resync_native_record(native_id, DECIMAL_NOTE + ' Round half to even.')
    homes.prepare_destination()
    outcome, sent = homes.receive()
    assert outcome.ok is True and sent['ok'] is True
    assert homes.connect_local_codex_on_destination(native_files=native_files).reconciled is True

    with homes.as_destination(), closing(MemoryStore(load_config())) as store:
        # The native record's source preimage still collides: source scopes,
        # rather than a different imp_ reference, must prevent the rebind.
        mirror = store.get(native_id)
        assert mirror is not None and mirror.content == seeded['native_contents'][0]
        assert store.get(citing_id).citations == written
        with canonical_mutation():
            local = store.remember(
                'The destination checked its own decimal rule.',
                citations=(CitationInput(native_id, target_quote='never a binary float'),),
            ).record
        consent = consent_state()
        access = link_access((), SimpleNamespace(workspaces=()), consent)
        path = homes.root / 'citation-read.db'
        create_index(path)
        with closing(storage.open_db(path)) as conn:
            for record in store.list_records():
                index_projection.project_record(
                    conn, record, [0.25] * storage.infer_embed_dim(storage.EMBED_MODEL), consent=consent,
                )
            conn.commit()

        with closing(storage.open_db_readonly(path, allow_wal=True)) as conn:
            @contextmanager
            def read_snapshot(**_options):
                with closing(storage.open_db_readonly(path, allow_wal=True)) as snapshot:
                    searcher.conn = snapshot
                    snapshot.execute('BEGIN')
                    try:
                        yield
                    finally:
                        snapshot.rollback()

            searcher = SimpleNamespace(
                conn=conn, read_snapshot=read_snapshot, resolved_db_path=str(path), generation='test',
            )
            (carried,) = written
            (checked,) = local.citations
            view = IndexCitationView(conn, access.scopes)
            assert view.read(carried['target_binding'], quote=carried['target_quote']).status is None
            assert view.read(checked['target_binding'], quote=checked['target_quote']).status == 'current'
            assert carried['target_binding']['scope'] != checked['target_binding']['scope']
            flags, connections = recall_support([citing_id], searcher=searcher, get_store=lambda: store, access=access)
            # The carried citation does not resolve here, so it is no connection to follow.
            assert flags == {} and connections == {}
            page = explore_page(
                WalkRequest(citing_id, direction='outgoing'), cursor=None, searcher=searcher,
                store=store, access=access, cache=ContinuationCache(),
            )
            assert page.status == 'complete' and page.cursor is None
            assert [item.item for item in page.items] == [citing_id]
            assert page.skipped == {'unresolved': 1}


@pytest.mark.parametrize('missing_field', ['at', 'event_id'])
def test_malformed_native_notes_refuse_before_combining(homes, missing_field):
    from daecore.transfer.contracts import Endpoint, TransferRefusal
    from daecore.transfer.request import new_receive_request
    from tests.transfer._harness import free_port

    seeded = homes.seed_source()
    target = homes.add_native_records([DECIMAL_NOTE], seeded=seeded)[0]
    homes.annotate_source_record(target, 'Source note.')
    with homes.as_source():
        store = _open_source_store()
        try:
            connection = store.backend._connection()
            payload = json.loads(connection.execute('SELECT payload FROM records WHERE id = ?', (target,)).fetchone()[0])
            del payload['metadata']['annotations'][0][missing_field]
            connection.execute('UPDATE records SET payload = ? WHERE id = ?', (json.dumps(payload), target))
            connection.commit()
        finally:
            store.close()
    request, _key = new_receive_request(endpoint=Endpoint('127.0.0.1', free_port()))
    with pytest.raises(TransferRefusal) as refused:
        homes.capture_snapshot(request)
    assert refused.value.code == 'source_state_inconsistent'


def test_a_memory_citing_the_native_note_it_absorbs_keeps_that_citation_as_written(homes) -> None:
    """The note folds into the very memory citing it, and a memory never cites
    itself, so the citation keeps its locator into the note file, in the record
    and in the history that replays to it, and the move goes through."""
    from daecore.memory.records.citations import CitationInput, reduce_citations
    from daecore.memory.records.schema import memory_id

    seeded = homes.seed_source()
    (native_id,) = homes.add_native_records([DECIMAL_NOTE], seeded=seeded)
    citing_id = homes.remember_on_source(
        DECIMAL_NOTE, citations=(CitationInput(native_id, target_quote='never a binary float'),),
    )
    assert citing_id == memory_id(DECIMAL_NOTE)
    cited = homes.read_store(homes.source, SOURCE_USER)['records'][citing_id].citations
    homes.prepare_destination()

    outcome, sent = homes.receive()
    assert outcome.ok is True, outcome.to_dict()
    assert sent['ok'] is True
    destination = homes.read_store(homes.destination, DESTINATION_USER)
    moved = destination['records'][citing_id]
    assert moved.citations == cited
    history = [
        event for event in destination['event_list']
        if event.record_id == citing_id and event.event_type.value == 'citations_changed'
    ]
    replayed, revision, consistent = reduce_citations(history, incarnation_id=moved.incarnation_id)
    assert consistent and revision == moved.citations_revision
    assert [entry['edge_id'] for entry in replayed] == [entry['edge_id'] for entry in cited]


def test_a_retracted_citation_history_follows_the_record_into_its_owned_identity(homes) -> None:
    """A record that cited an unchanged native memory and retracted it ships
    history bound to the destination's identity for that memory, edge and
    binding included, and it still replays to the empty set it holds."""
    from daecore.config import load_config
    from daecore.memory.records.citations import (
        CitationInput,
        CitationTarget,
        edge_identity,
        reduce_citations,
    )
    from daecore.memory.records.schema import memory_id
    from daecore.memory.store import MemoryStore
    from tests.transfer._harness import canonical_mutation

    seeded = homes.seed_source()
    (native_id,) = homes.add_native_records([DECIMAL_NOTE], seeded=seeded)
    citing_id = homes.remember_on_source(
        'Money handling follows the decimal rule.', citations=(CitationInput(native_id),),
    )
    with homes.as_source():
        store = MemoryStore(load_config())
        try:
            with canonical_mutation():
                record = store.get(citing_id)
                (old_entry,) = record.citations
                store.update_citations(
                    citing_id, citations_revision=record.citations_revision, remove=(old_entry['edge_id'],),
                )
        finally:
            store.close()
    homes.prepare_destination()

    outcome, sent = homes.receive()
    assert outcome.ok is True, outcome.to_dict()
    assert sent['ok'] is True

    target = memory_id(DECIMAL_NOTE)
    destination = homes.read_store(homes.destination, DESTINATION_USER)
    converted = destination['records'][target]
    citing = destination['records'][citing_id]
    assert citing.citations == []
    binding = {'incarnation_id': converted.incarnation_id, 'content_revision': converted.correction_revision_identity}
    history = [
        event for event in destination['event_list']
        if event.record_id == citing.id and event.event_type.value == 'citations_changed'
    ]
    replayed, revision, consistent = reduce_citations(history, incarnation_id=citing.incarnation_id)
    assert consistent and replayed == [] and revision == citing.citations_revision
    (added,) = [entry for event in history for entry in event.metadata.get('added') or []]
    assert (added['target_id'], added['target_binding']) == (target, binding)
    assert added['edge_id'] == edge_identity(
        source_id=citing.id, source_incarnation_id=citing.incarnation_id,
        target=CitationTarget(id=target, content=converted.content, binding=binding),
        source_quote=None, target_quote=None,
    )
    assert native_id not in json.dumps([event.to_dict() for event in history])
