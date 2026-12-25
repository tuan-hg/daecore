"""Classify real export files and apply their accepted history to populated stores."""
from contextlib import closing

import pytest

from daecore.config import load_config
from daecore.memory.canonical.retry_outcomes import MutationInvocation
from daecore.memory.correction import CorrectionDependencyError, revert_correction
from daecore.memory.correction_request import CorrectionRequest, NamedReplacement, apply_correction
from daecore.memory.correction_state import review_retirement
from daecore.memory.records.citations import CitationInput
from daecore.memory.records.contracts import memory_id
from daecore.memory.records.remember import ReadoptionIntent
from daecore.memory.store import MemoryStore
from daecore.operations.runtime import yield_operation_admission
from daecore.security.key_material import derive_memory_key, derive_transfer_key, resolve_master
from daecore.storage.database import open_encrypted_db
from daecore.time_utils import utc_now
from daecore.transfer.contracts import PUBLICATION_OPERATION_TYPE, TransferRefusal
from daecore.transfer.export_file import ExportFileReader
from daecore.transfer.members import encode_member
from daecore.transfer.publication import apply_publication, plan_publication, prepare_publication
from tests._helpers.operation_authority import offline_store_operation
from tests._helpers.records import make_created_event, make_record
from tests.transfer._harness import DESTINATION_USER, TransferHomes, cli_operation
from tests.transfer._job_inputs import stage_export, unlocked_export

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def exported_file(homes):
    exported, code = homes.export()
    assert exported.ok, exported
    return exported.path, code


def classify(homes, exported=None):
    path, code = exported or exported_file(homes)
    with path.open('rb') as stream:
        reader = ExportFileReader(stream)
        reader.unlock(code)
        return classify_reader(homes, reader)


def classify_reader(homes, reader):
    master = homes.destination_master()
    with homes.receiving() as config, cli_operation('memory import'):
        with stage_export(homes.destination, derive_transfer_key(master), reader) as job:
            return plan_publication(config, home=homes.destination, state=job, master_key=master,
                                    at=utc_now()).decisions


def statuses(decisions):
    return {r.identity: r.status for r in decisions.records}


def publish(homes, exported):
    path, code = exported
    master = homes.destination_master()
    with path.open('rb') as stream, homes.receiving() as config, cli_operation('memory import'):
        reader = ExportFileReader(stream)
        reader.unlock(code)
        with (stage_export(homes.destination, derive_transfer_key(master), reader) as job,
              offline_store_operation(PUBLICATION_OPERATION_TYPE)):
            args = dict(home=homes.destination, state=job, master_key=master)
            plan = plan_publication(config, **args, at=utc_now())
            with (prepare_publication(config, **args, plan=plan) as prepared,
                  closing(MemoryStore(config, encryption_key=derive_memory_key(master))) as store):
                return plan.decisions, apply_publication(store.database, prepared=prepared)


def test_identity_ignores_one_bom_and_line_endings_but_preserves_other_text(homes):
    homes.seed_source(imported=False, owned=0)
    homes.prepare_destination()
    local = homes.seed_destination_record('A\nB\nC')
    contents = ['\ufeffA\r\nB\rC', '\ufeff\ufeffA\nB\nC', 'a\nB\nC', 'A \nB\nC', 'A\nB\nC ']
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        records = [make_record(s) for s in contents]
        store.database.commit_record_events(records, [make_created_event(r.id) for r in records])
    assert statuses(classify(homes)) == {records[0].id: 'already_here', **{r.id: 'new' for r in records[1:]}}
    assert records[0].id == local and len({r.id for r in records}) == len(contents)


def test_retired_copy_is_already_here(homes):
    homes.seed_source(imported=False, owned=0)
    homes.prepare_destination()
    identity = homes.remember_on_source('A retired local policy.')
    with homes.as_destination(), closing(MemoryStore(load_config())) as store:
        r = store.remember('A retired local policy.').record
        correct(store, 'retire', [r.id])
    (decision,) = classify(homes).records
    assert (decision.identity, decision.status, decision.kept_incarnation) == (identity, 'already_here', r.incarnation_id)


def test_held_match_refuses_classification(homes):
    homes.seed_source(imported=False, owned=0)
    homes.prepare_destination()
    text = 'A held local policy.'
    homes.remember_on_source(text)
    homes.hold_destination_record(homes.seed_destination_record(text))
    with pytest.raises(TransferRefusal, match='holds .* for review'):
        classify(homes)


def test_unreadable_local_match_refuses_without_creating_a_hold(homes):
    homes.seed_source(imported=False, owned=0)
    homes.prepare_destination()
    text = 'Damaged local wording.'
    identity = homes.remember_on_source(text)
    homes.seed_destination_record(text)
    path = homes.destination / 'projects' / 'default' / 'store.enc'
    with closing(open_encrypted_db(path, derive_memory_key(homes.destination_master()))) as db:
        db.execute('UPDATE records SET payload=? WHERE id=?', ('{}', identity))
        db.commit()
        with pytest.raises(TransferRefusal) as failure:
            classify(homes)
        assert failure.value.code == 'destination_not_ready'
        assert db.execute('SELECT COUNT(*) FROM record_holds').fetchone()[0] == 0


def test_batches_share_a_read_snapshot_while_another_connection_writes(homes, monkeypatch):
    from daecore.memory.canonical.database import CanonicalDatabase

    homes.prepare_destination()
    first = homes.seed_destination_record('Present when the view was pinned.')
    last = make_record('Created after the view was pinned.')
    key = derive_memory_key(homes.destination_master())
    statements = []

    def traced_open(*args, **kwargs):
        db = open_encrypted_db(*args, **kwargs)
        if kwargs.get('mode') == 'recovery-ro':
            db.set_trace_callback(statements.append)
        return db

    monkeypatch.setattr('daecore.memory.canonical.connections.open_encrypted_db', traced_open)
    with homes.as_destination(), closing(MemoryStore(load_config())) as writer:
        def identities():
            yield first
            for i in range(1100):
                yield memory_id(f'Other wording {i}.')
            writer.database.commit_record_events([last], [make_created_event(last.id)])
            yield last.id

        with closing(CanonicalDatabase(writer.database.memory_dir, key, mode='recovery-ro')) as db:
            binding = dict(export_id='a' * 32, manifest_digest='b' * 64, registry=None, projects=())
            floor, found, applied, offers = db.import_read_view(identities(), **binding)
            assert not offers
            assert not applied
            assert floor == 0 and set(found) == {first}
            lookups = [s for s in statements if 'record_holds' in s and 'json_each' in s]
            assert 1 < len(lookups) < 10
            assert set(db.import_read_view([last.id], **binding)[1]) == {last.id}


def test_stale_forget_authority_cannot_classify_against_a_newer_store_view(homes):
    homes.seed_source(imported=False, owned=1)
    homes.prepare_destination()
    with homes.as_destination(), closing(MemoryStore(load_config())) as store:
        discarded = store.remember('Already forgotten here.').record
        store.database.commit_erasure({discarded.id: discarded.incarnation_id}, erasure_generation=7)
    with pytest.raises(TransferRefusal) as refused:
        classify(homes)
    assert refused.value.code == 'destination_not_ready'


def test_a_scratch_proof_cannot_seed_the_installations_store(homes):
    from daecore.memory.canonical.database import CanonicalDatabase
    from daecore.memory.canonical.location import resolve_memory_store_location
    from daecore.operation_files.work_area import WorkArea

    key = derive_memory_key(homes.destination_master())
    with homes.receiving() as config, cli_operation('memory import'):
        directory = resolve_memory_store_location(config).store_dir
        with (closing(CanonicalDatabase(directory, key)) as db,
              WorkArea(homes.destination).allocate('transfer-candidate', reason='exclusion proof') as work):
            with (pytest.raises(ValueError, match='must belong to the import work group'),
                  db.stage_import(work, ())):
                pytest.fail('a scratch writer opened the live store')
        assert not directory.exists()


def test_candidate_writer_only_converges_its_own_open_database(homes):
    from daecore.memory.canonical.database import CanonicalDatabase
    from daecore.memory.canonical.location import memory_store_location_for_home
    from daecore.memory.records.exclusions import Exclusions
    from daecore.operation_files.results import WorkError
    from daecore.operation_files.work_area import WorkArea
    from daecore.operations.errors import OperationAuthorityError

    key = derive_memory_key(homes.destination_master())
    area = WorkArea(homes.destination)
    args = (Exclusions({}, ()), None, lambda _: 0)
    with homes.receiving(), cli_operation('memory import'):
        with area.allocate('snapshot', reason='unrelated work') as other:
            with closing(CanonicalDatabase(memory_store_location_for_home(other.payload).store_dir, key)) as db:
                with pytest.raises(WorkError, match='expected transfer-candidate work'), db.stage_import(other, ()):
                    pytest.fail('an unrelated group acquired a candidate writer')
        with area.allocate('transfer-candidate', reason='exclusion proof', exclusive=True) as work:
            with closing(CanonicalDatabase(memory_store_location_for_home(work.payload).store_dir, key)) as candidate:
                with candidate.stage_import(work, ()) as write:
                    write(*args, converted_records=())
                    with closing(CanonicalDatabase(memory_store_location_for_home(homes.destination).store_dir, key)) as live:
                        with pytest.raises(OperationAuthorityError, match='canonical_store'):
                            live.converge_exclusions(*args)
                with pytest.raises(ValueError, match='writer is closed'):
                    write(*args, converted_records=())


def test_agent_mirror_alone_never_makes_an_owned_identity_a_duplicate(homes):
    homes.seed_source(imported=False, owned=0)
    homes.prepare_destination()
    homes.connect_local_codex_on_destination()
    with homes.as_destination(), closing(MemoryStore(load_config())) as store:
        (mirror,) = store.list_records()
    identity = homes.remember_on_source(mirror.content)
    assert mirror.id.startswith('imp_')
    decisions, published = publish(homes, exported_file(homes))
    assert statuses(decisions) == {identity: 'new'} and published.record_ids == [identity]
    with homes.as_destination(), closing(MemoryStore(load_config())) as store:
        assert store.get(mirror.id).to_dict() == mirror.to_dict()
        assert store.get(identity).content == mirror.content


def test_withholding_takes_precedence_and_distinguishes_authored_from_converted_instances(homes):
    seeded = homes.seed_source(owned=0, native_files={'memory_summary.md': 'Converted on another device.'})
    homes.prepare_destination()
    exact, authored = ('The sealed instance.', 'Deliberately saved again.')
    (native,) = seeded['native_contents']
    exact_id = homes.remember_on_source(exact)
    authored_id = homes.remember_on_source(authored)
    native_id = memory_id(native)
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        exact_incarnation = store.get(exact_id).incarnation_id
    for text in (exact, authored, native):
        homes.seed_destination_record(text)
    homes.seal_destination_erasure(exact_id, exact_incarnation)
    homes.seal_destination_erasure(authored_id, make_record(authored).incarnation_id)
    homes.seal_destination_erasure(native_id, make_record(native).incarnation_id)
    decisions, published = publish(homes, exported_file(homes))
    assert statuses(decisions) == {exact_id: 'withheld', authored_id: 'already_here', native_id: 'withheld'}
    assert not published.record_ids
    with homes.as_destination(), closing(MemoryStore(load_config())) as store:
        for identity in (exact_id, authored_id, native_id):
            audits = [e for e in store.subject_events_for_record(identity) if e.is_duplicate_arrival]
            assert len(audits) == int(identity == authored_id)


def correct(store, kind, targets, wording=None, *, carry=False):
    arguments = {'targets': list(targets), 'kind': kind, 'new_content': wording}
    with MutationInvocation(store, 'correct_memory', arguments) as invocation:
        revisions = {t: store.observe(t).memory_revision for t in targets}
        existing = store.get(memory_id(wording)) if wording else None
        change = apply_correction(store, kind, targets, CorrectionRequest(
            reason='The policy changed.', expected_revisions=revisions, carry_citations=carry,
            judge_documents=lambda docs: []),
            new_content=None if existing else wording,
            replacement=NamedReplacement(existing.id, store.observe(existing.id).memory_revision) if existing else None)
        invocation.complete({'tool': 'correct_memory', 'ok': True, 'outcome': change.outcome}, targets)
        return change.result['correction_id']


@pytest.mark.parametrize(('case', 'expected'), [
    ('all_new', 'carried_whole'), ('all_kept', 'wholly_already_here'),
    ('different_local_correction', 'winner_stands_alone'),
    ('created', 'winner_stands_alone'), ('reused', 'winner_stands_alone'),
    ('winner_here', 'skipped'), ('merge', 'skipped'), ('merge_targets_here', 'winner_stands_alone'),
    ('retire', 'wholly_already_here'), ('single_readopt', 'wholly_already_here'), ('readopt', 'skipped'),
    ('reopened', 'skipped'), ('chain', 'skipped'),
    ('undone_created', 'wholly_already_here'), ('undone_reused', 'winner_stands_alone'),
    ('undone_reused_cited', 'skipped'),
    ('undone_merge', 'skipped'), ('undone_retire', 'wholly_already_here'), ('undone_reopened', 'skipped'),
])
def test_connected_decisions_follow_each_new_members_own_history(homes, case, expected):
    homes.seed_source(imported=False, owned=0)
    homes.prepare_destination()
    local = homes.seed_destination_record('Keep this local-only memory exactly as saved.')
    with homes.as_destination(), closing(MemoryStore(load_config())) as store:
        observed = store.observe(local)
        local_history = store.subject_events_for_record(local)
    old, new, other, unrelated = ('Old wording.', 'Corrected wording.', 'Another wording.', 'Independent fact.')
    kind = case.removeprefix('undone_')
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        evidence = store.remember(unrelated).record
        target = store.remember(old, citations=(CitationInput(evidence.id),)).record
        if kind in {'reused', 'reused_cited', 'reopened', 'readopt'}:
            winner = store.remember(new).record
            if kind == 'reopened':
                correct(store, 'retire', [winner.id])
        if kind in {'merge', 'merge_targets_here'}:
            second = store.remember(other).record
            op = correct(store, 'merge', [target.id, second.id], new)
        elif kind in {'retire', 'single_readopt'}:
            op = correct(store, 'retire', [target.id])
        else:
            op = correct(store, 'replace', [target.id], new, carry=case in {'created', 'undone_reused_cited'})
        if kind == 'chain':
            correct(store, 'replace', [memory_id(new)], other)
        if kind in {'readopt', 'single_readopt'}:
            if kind == 'readopt':
                correct(store, 'retire', [memory_id(new)])
            review = review_retirement(store.database, target.id)
            adopted = store.remember(old, readopt=ReadoptionIntent(review.token, 'The old policy applies again.'))
            if kind == 'single_readopt':
                with pytest.raises(CorrectionDependencyError):
                    revert_correction(store, adopted.adoption_event_id)
        if case.startswith('undone_'):
            revert_correction(store, op)
    kept = []
    if case not in {'all_new', 'winner_here'}:
        kept.append(old)
    if case in {'all_kept', 'winner_here'}:
        kept.append(new)
    if case == 'merge_targets_here':
        kept.append(other)
    for text in kept:
        homes.seed_destination_record(text)
    if case == 'different_local_correction':
        with homes.as_destination(), closing(MemoryStore(load_config())) as store:
            correct(store, 'replace', [target.id], 'Local wording.')
    decisions, publication = publish(homes, exported_file(homes))
    assert len(decisions.groups) == 1
    (group,) = decisions.groups
    assert group.status == expected
    assert statuses(decisions)[evidence.id] == 'new' and evidence.id not in group.members
    members = set(group.members)
    accepted = {r.identity for r in decisions.records if r.status == 'new'} - set(group.skipped)
    assert set(publication.record_ids) == accepted
    with homes.as_destination(), closing(MemoryStore(load_config())) as store:
        assert store.observe(local) == observed and store.subject_events_for_record(local) == local_history
        assert all(store.get(identity) is None for identity in group.skipped)
        history = list(store.database.iter_transfer_snapshot())
        assert any(k == 'correction' for k, _ in history) == (
            expected == 'carried_whole' or case == 'different_local_correction')
        if expected == 'winner_stands_alone':
            from daecore.memory.records.citation_history import (
                citations_match,
                citations_revision_for,
                reduce_citations,
            )

            winner = store.get(memory_id(new))
            events = store.subject_events_for_record(winner.id)
            assert winner.is_current and winner.content == new
            assert not set(group.omitted_entries).intersection(e.event_id for e in events)
            assert events[-1].reason == dict(group.arrival_details)[winner.id]
            entries, revision, consistent = reduce_citations(events, incarnation_id=winner.incarnation_id)
            assert consistent and citations_match(entries, winner.citations) and revision == citations_revision_for(winner)
            if case == 'created':
                assert winner.citations and winner.citations_revision == revision
    if expected == 'skipped':
        assert set(group.skipped) == members - {memory_id(text) for text in kept}
        assert group.skipped and not group.arrival_details
    elif expected == 'winner_stands_alone':
        assert len(group.arrival_details) == 1
        identity, detail = group.arrival_details[0]
        assert identity == memory_id(new) and detail.endswith(', this wording replaced a memory this device still keeps.')
        assert group.omitted_entries
    if case == 'created':
        with homes.as_source(), closing(MemoryStore(load_config())) as store:
            events = store.subject_events_for_record(memory_id(new))
            retained = {e.event_type.value for e in events if e.event_id not in group.omitted_entries}
            assert {'citations_changed', 'created'} <= retained and 'correction_participant' not in retained
    if case == 'undone_reused':
        with homes.as_source(), closing(MemoryStore(load_config())) as store:
            (assertion,) = [e for e in store.subject_events_for_record(memory_id(new)) if e.event_type.value == 'reaffirmed']
            assert assertion.event_id in group.omitted_entries


@pytest.mark.parametrize('contradicts_seal', [False, True])
def test_wholly_duplicate_history_must_agree_with_this_devices_sealed_undo(homes, contradicts_seal):
    homes.seed_source(imported=False, owned=0)
    homes.prepare_destination()
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        target = store.remember('Use the old rule.').record
        store.remember('Use the new rule.')
        decision = correct(store, 'replace', [target.id], 'Use the new rule.')
    _, moved = homes.move()
    assert moved.ok, moved.detail
    for device in (homes.as_source, homes.as_destination):
        with device(), closing(MemoryStore(load_config())) as store:
            revert_correction(store, decision)
    if contradicts_seal:
        with homes.as_source():
            key = bytes(resolve_master(config=load_config(), home=homes.source).key)
            path = homes.source / 'projects' / 'default' / 'store.enc'
            with closing(open_encrypted_db(path, derive_memory_key(key))) as db:
                db.execute("UPDATE correction_participants SET preimage=json_set(preimage,'$.authors',"
                           "json_array(json_object('model','another writer'))) WHERE role='target' AND memory_id=?",
                           (target.id,))
                db.commit()
        with pytest.raises(TransferRefusal) as refused:
            classify(homes)
        assert refused.value.code == 'sealed_undo_conflict'
    else:
        (group,) = classify(homes).groups
        assert group.status == 'wholly_already_here'


@pytest.mark.parametrize('local_undo', [False, True], ids=['current', 'current-after-undo'])
def test_redirected_successions_to_a_kept_current_memory_count_once_each(homes, tmp_path, local_undo):
    from daecore.memory.records.succession import SuccessionEndpoint

    homes.seed_source(imported=False, owned=0)
    homes.prepare_destination()
    last = 'The final wording.'
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        a, b, middle, winner = [store.remember(text).record for text in ('First rule.', 'Second rule.', 'Middle.', last)]
        correct(store, 'merge', [a.id, b.id], middle.content)
        correct(store, 'replace', [middle.id], winner.content)
        route = SuccessionEndpoint('successor', winner.id, winner.incarnation_id)
        store.database.commit_erasure({middle.id: middle.incarnation_id}, erasure_generation=0,
                                      retained_successions={middle.id: route.as_proof()})
        assert all(store.get(r.id).superseded_by == winner.id for r in (a, b))
        periods = {r.id: (r.invalid_at, r.closed_by) for r in (store.get(a.id), store.get(b.id))}
        quoted = store.remember(f'The rule quotes {winner.id} here.').record
    with homes.as_destination(), closing(MemoryStore(load_config())) as store:
        kept = make_record(last, incarnation_id=winner.incarnation_id)
        store.database.commit_record_events([kept], [make_created_event(kept.id)])
    exported = exported_file(homes)
    decisions = classify(homes, exported)
    assert statuses(decisions)[quoted.id] == 'new'
    assert {(link.owner, link.relationship, link.target) for link in decisions.removed_links} == {
        (a.id, 'superseded_by', winner.id), (b.id, 'superseded_by', winner.id)}
    if local_undo:
        with homes.as_destination(), closing(MemoryStore(load_config())) as store:
            retirement = correct(store, 'retire', [kept.id])
        changed = classify(homes, exported)
        assert changed.records == decisions.records and changed.groups == decisions.groups
        assert not changed.removed_links and changed.digest != decisions.digest
        with homes.as_destination(), closing(MemoryStore(load_config())) as store:
            revert_correction(store, retirement)
    other = TransferHomes(tmp_path / 'retired')
    other.prepare_destination()
    with other.as_destination(), closing(MemoryStore(load_config())) as store:
        local = make_record(last, incarnation_id=winner.incarnation_id)
        store.database.commit_record_events([local], [make_created_event(local.id)])
        correct(store, 'retire', [local.id])
        local_before = store.observe(local.id)
    kept_plan, _ = publish(other, exported)
    assert not kept_plan.removed_links
    with other.as_destination(), closing(MemoryStore(load_config())) as store:
        assert store.observe(local.id) == local_before
        assert all(store.get(r.id).succession == route for r in (a, b))
    with yield_operation_admission():
        result = homes.import_file(*exported)
    assert result.verified and result.removed_links == 2 and result.counts['records'] == 3, result.to_dict()
    assert set(homes.read_store(homes.destination, DESTINATION_USER)['records']) == {a.id, b.id, quoted.id, kept.id}
    with homes.as_destination(), closing(MemoryStore(load_config())) as store:
        assert store.get(quoted.id).content == quoted.content
        for record in (a, b):
            saved = store.get(record.id)
            assert (saved.invalid_at, saved.closed_by) == periods[record.id] and saved.superseded_by is None
            assert saved.succession.state == 'unavailable'
            assert 'retired on the exporting device' in store.subject_events_for_record(record.id)[-1].reason


def test_approval_digest_binds_the_identity_of_each_decision(homes, tmp_path):
    homes.seed_source(imported=False, owned=0)
    a, b = [homes.remember_on_source(s) for s in ('Keep A.', 'Keep B.')]
    exported = exported_file(homes)
    homes.prepare_destination()
    homes.seed_destination_record('Keep A.')
    other = TransferHomes(tmp_path / 'other')
    other.prepare_destination()
    other.seed_destination_record('Keep B.')
    first, second = classify(homes, exported), classify(other, exported)
    assert statuses(first) == {a: 'already_here', b: 'new'}
    assert statuses(second) == {a: 'new', b: 'already_here'}
    assert first.digest != second.digest
    assert classify(homes, exported) == first and classify(homes, exported).digest == first.digest


def test_decision_order_is_independent_of_member_order(homes):
    homes.prepare_destination()
    a, b = (make_record(s) for s in ('First identity.', 'Second identity.'))
    events = [encode_member('event', make_created_event(r.id).to_dict()) for r in (a, b)]
    decisions = []
    for records in ((a, b), (b, a)):
        lines = [encode_member('record', r.to_dict()) for r in records] + events
        reader = unlocked_export(lines, records=2, preserved_records=2, events=2)
        decisions.append(classify_reader(homes, reader))
    assert decisions[0] == decisions[1]
    assert decisions[0].digest == decisions[1].digest


def test_another_devices_export_of_arrived_memory_finds_the_same_identity(homes, tmp_path):
    seeded = homes.seed_source(owned=0, native_files={'memory_summary.md': 'A note first synced on device one.'})
    (native,) = seeded['native_contents']
    identity = homes.remember_on_source('Words shared across three devices.')
    homes.prepare_destination()
    first = exported_file(homes)
    assert homes.import_file(*first).ok
    onward = TransferHomes(tmp_path / 'onward', source_user=DESTINATION_USER)
    onward.source = homes.destination
    onward.prepare_destination()
    assert onward.import_file(*first).ok
    onward.seal_destination_erasure(memory_id(native), make_record(native).incarnation_id)
    second = exported_file(onward)
    decisions, result = publish(onward, second)
    assert statuses(decisions) == {identity: 'already_here', memory_id(native): 'withheld'}
    assert result.counts['records'] == 0
    publish(onward, second)
    with onward.as_destination(), closing(MemoryStore(load_config())) as store:
        assert sum(e.is_duplicate_arrival for e in store.subject_events_for_record(identity)) == 1
        assert not any(e.is_duplicate_arrival for e in store.subject_events_for_record(memory_id(native)))


@pytest.mark.parametrize('reused', [False, True], ids=['created', 'reused'])
def test_duplicate_audit_preserves_edit_name_and_undo(homes, reused):
    from daecore.memory.code_references.targets import assertion_basis

    homes.seed_source(imported=False, owned=0)
    homes.prepare_destination()
    wording = 'Keep the rule in README.md.'
    winner = homes.remember_on_source(wording)
    with homes.as_destination(), closing(MemoryStore(load_config())) as store:
        original = store.remember('Use the old rule.').record
        if reused:
            prior = store.remember(wording).record.to_dict()
        operation = correct(store, 'replace', [original.id], wording)
        observed = store.observe(winner)
        events = store.subject_events_for_record(winner)
        basis = assertion_basis(observed.record, events, store.database.undone_effects_for_record(winner))
        pending = store.database.pending_projection()
    file = exported_file(homes)
    publish(homes, file)
    publish(homes, file)
    with homes.as_destination(), closing(MemoryStore(load_config())) as store:
        kept = store.observe(winner)
        assert kept.memory_revision == observed.memory_revision
        assert kept.record.to_dict() == observed.record.to_dict()
        history = store.subject_events_for_record(winner)
        assert history[:-1] == events
        audit = history[-1]
        assert audit.event_type.value == 'reinforced' and audit.is_duplicate_arrival
        assert audit.metadata['outcome'] == 'duplicate_refused'
        assert len(audit.metadata['import_id']) == 32 and audit.metadata['from']
        assert assertion_basis(kept.record, history, store.database.undone_effects_for_record(winner)) == basis
        assert store.database.pending_projection() == pending
        with MutationInvocation(store, 'revert_correction', {'correction_id': operation}) as invocation:
            invocation.expect_revisions({winner: observed.memory_revision})
            revert_correction(store, operation)
            invocation.complete({'tool': 'revert_correction', 'ok': True, 'outcome': 'reverted'}, [original.id])
        assert store.get(original.id).is_current
        if reused:
            assert store.get(winner).is_current and store.get(winner).to_dict()['metadata'] == prior['metadata']
        else:
            assert store.get(winner) is None


def test_first_replay_of_an_original_addition_is_silent(homes):
    homes.seed_source(imported=False, owned=0)
    added = homes.remember_on_source('Exact user text: mem_12345, two spaces  and a newline.\nNext.')
    homes.prepare_destination()
    file = exported_file(homes)
    with yield_operation_admission():
        first = homes.import_file(*file)
    assert first.verified and first.counts['records'] == 1, first.to_dict()
    with homes.as_destination(), closing(MemoryStore(load_config())) as store:
        record = store.observe(added)
        history = store.subject_events_for_record(added)
    assert statuses(classify(homes, file)) == {added: 'already_here'}
    with yield_operation_admission():
        again = homes.import_file(*file, approve=lambda _: pytest.fail('replay asked for approval'))
    assert again.verified and again.counts['records'] == 0 and again.already_here == 1, again.to_dict()
    with homes.as_destination(), closing(MemoryStore(load_config())) as store:
        assert store.observe(added) == record
        assert store.subject_events_for_record(added) == history
        assert record.record.content == 'Exact user text: mem_12345, two spaces  and a newline.\nNext.'


def test_binding_a_new_retirement_never_revisits_a_local_retirement(homes, monkeypatch):
    homes.seed_source(imported=False, owned=0)
    homes.prepare_destination()
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        arriving = store.remember('Old wording from another device.').record.id
        incoming_op = correct(store, 'retire', [arriving])
    with homes.as_destination(), closing(MemoryStore(load_config())) as store:
        kept = store.remember('Local retired wording.').record.id
        local_op = correct(store, 'retire', [kept])
        before = store.observe(kept)
    exported = exported_file(homes)
    statements = []

    def traced_open(path, *args, **kwargs):
        conn = open_encrypted_db(path, *args, **kwargs)
        if path == homes.destination / 'projects' / 'default' / 'store.enc':
            conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr('daecore.memory.canonical.connections.open_encrypted_db', traced_open)
    publish(homes, exported)
    bindings = [sql for sql in statements if sql.startswith('UPDATE records SET closing_operation_key')]
    assert any(arriving in sql for sql in bindings) and all(kept not in sql for sql in bindings)
    with homes.as_destination(), closing(MemoryStore(load_config())) as store:
        assert store.get(arriving).closed_by == incoming_op
        assert store.observe(kept) == before and store.get(kept).closed_by == local_op


def test_adding_a_previously_removed_instance_cannot_revive_its_edit_token(homes):
    homes.prepare_destination()
    with homes.as_destination(), closing(MemoryStore(load_config())) as store:
        record = make_record('This saved instance once lived here.')
        members = [('record', record), ('event', make_created_event(record.id))]
        args = dict(manifest_digest='a' * 64, erasure_generation=0)
        with offline_store_operation(PUBLICATION_OPERATION_TYPE):
            store.database.publish_transfer(members, export_id='1' * 32, **args)
        original = store.observe(record.id)
        store.database.commit_erasure({record.id: record.incarnation_id}, erasure_generation=0)
        from daecore.memory.canonical.errors import ProjectionAlreadyPending

        pending, = store.database.pending_projection()
        assert (pending.record_id, pending.op) == (record.id, 'delete')
        with offline_store_operation(PUBLICATION_OPERATION_TYPE), pytest.raises(ProjectionAlreadyPending):
            store.database.publish_transfer(members, export_id='2' * 32, **args)
        assert store.get(record.id) is None and store.database.pending_projection() == [pending]
        store.database.complete_projection(pending.seq)
        with offline_store_operation(PUBLICATION_OPERATION_TYPE):
            store.database.publish_transfer(members, export_id='2' * 32, **args)
        added = store.observe(record.id)
        assert added.record.to_dict() == original.record.to_dict() and added.memory_revision != original.memory_revision


def test_a_decision_before_the_first_incoming_event_follows_existing_history(homes):
    from daecore.memory.records.contracts import MemoryEventType
    from daecore.memory.records.schema import MemoryEvent
    from daecore.transfer.event_policy import owned_event_transfers

    homes.seed_source(imported=False, owned=0)
    homes.prepare_destination()
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        target = store.remember('A target that will be forgotten.').record
        staged = make_record('A replacement that never became current.', pending_winner_for=target.id)
        store.database.commit_record_events([staged], [MemoryEvent(staged.id, MemoryEventType.HOLD_RELEASED)])
        store.database.commit_erasure({target.id: target.incarnation_id}, erasure_generation=0)
        store.remember('A later independent entry.')
        (decision,) = [m.data for k, m in store.database.iter_transfer_snapshot(retained_event=owned_event_transfers)
                       if k == 'correction']
        assert decision['operation']['position'] == [None, 1]
    kept = homes.seed_destination_record('Local history before the addition.')
    with homes.as_destination(), closing(MemoryStore(load_config())) as store:
        last = store.subject_events_for_record(kept)[-1].event_id
    publish(homes, exported_file(homes))
    with homes.as_destination(), closing(MemoryStore(load_config())) as store:
        (decision,) = [m.data for k, m in store.database.iter_transfer_snapshot() if k == 'correction']
        assert decision['operation']['position'] == [last, 1]
        assert not store.get(staged.id).is_current


def test_third_device_recognizes_a_carried_duplicate_audit(homes, tmp_path, monkeypatch):
    homes.seed_source(imported=False, owned=0)
    homes.prepare_destination()
    words = 'Shared wording from the first device.'
    identity = homes.remember_on_source(words)
    homes.seed_destination_record(words)
    with monkeypatch.context() as names:
        names.setattr('platform.node', lambda: memory_id('A device label that looks like an unrelated reference.'))
        original = exported_file(homes)
    publish(homes, original)
    onward = TransferHomes(tmp_path / 'third', source_user=DESTINATION_USER)
    onward.source = homes.destination
    onward.prepare_destination()
    publish(onward, exported_file(onward))
    with onward.as_destination(), closing(MemoryStore(load_config())) as store:
        carried = store.subject_events_for_record(identity)
        assert sum(e.is_duplicate_arrival for e in carried) == 1
    decisions, _ = publish(onward, original)
    assert statuses(decisions) == {identity: 'already_here'}
    with onward.as_destination(), closing(MemoryStore(load_config())) as store:
        assert store.subject_events_for_record(identity) == carried


@pytest.mark.parametrize(('collision', 'column'), [
    ('identity', 'records.id'), ('incarnation', 'records.incarnation_id'),
    ('event', 'events.event_id'), ('correction', 'correction_operations.public_id'),
])
def test_late_collision_rolls_back_insertions_obligations_floor_and_binding(homes, collision, column):
    from daecore.storage.database import DB_DATABASE_ERRORS

    homes.prepare_destination()
    with homes.as_destination(), closing(MemoryStore(load_config())) as store:
        kept = store.remember('Keep these exact words.').record
        correct(store, 'retire', [kept.id])
        before = list(store.database.iter_transfer_snapshot())
        prior_revision = store.observe(kept.id).memory_revision
        pending = store.database.pending_projection()
        added = make_record('Add this independent record.')
        entrants = [('record', added), ('event', make_created_event(added.id))]
        if collision == 'identity':
            clash = 'record', make_record(kept.content)
        elif collision == 'incarnation':
            clash = 'record', make_record('Different text.', incarnation_id=kept.incarnation_id)
        else:
            clash = next(row for row in before if row[0] == collision)
        args = dict(export_id='a' * 32, manifest_digest='b' * 64, erasure_generation=5)
        with offline_store_operation(PUBLICATION_OPERATION_TYPE):
            with pytest.raises(DB_DATABASE_ERRORS, match='UNIQUE constraint failed') as refused:
                store.database.publish_transfer([*entrants, clash], **args)
            assert column in str(refused.value)
            assert list(store.database.iter_transfer_snapshot()) == before
            assert store.observe(kept.id).memory_revision == prior_revision
            assert store.database.pending_projection() == pending and store.database.erasure_generation_floor() == 0
            counts = store.database.publish_transfer(entrants, **args)
            assert counts.counts == {'records': 1, 'events': 1, 'corrections': 0}
            args['manifest_digest'] = 'c' * 64
            from daecore.memory.canonical.errors import MemoryStoreIntegrityError

            with pytest.raises(MemoryStoreIntegrityError, match='different manifest'):
                store.database.publish_transfer([], **args)


def test_preparing_without_a_workspace_registry_accepts_saved_memory(homes, monkeypatch):
    homes.seed_source(imported=False, owned=1)
    homes.prepare_destination()
    path, code = exported_file(homes)
    master = homes.destination_master()
    with path.open('rb') as stream, homes.receiving() as config, cli_operation('memory import'):
        reader = ExportFileReader(stream)
        reader.unlock(code)
        with stage_export(homes.destination, derive_transfer_key(master), reader) as job:
            args = dict(home=homes.destination, state=job, master_key=master)
            plan = plan_publication(config, **args, at=utc_now())
            monkeypatch.setattr('daecore.workspace.registry.load_registry', lambda: None)
            with prepare_publication(config, **args, plan=plan) as prepared:
                assert len(prepared.accepted) == 1


@pytest.mark.parametrize('last_change', ['remove', 'reassert'])
def test_citation_of_a_skipped_memory_keeps_its_revision_and_onward_undo(homes, tmp_path, last_change):
    import json

    from daecore.memory.correction import revert_correction
    from daecore.memory.records.citation_history import citations_revision_for, reduce_citations
    from daecore.memory.records.citations import CitationInput
    from tests.transfer._harness import DESTINATION_USER, TransferHomes

    homes.seed_source(imported=False, owned=0)
    homes.prepare_destination()
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        kept = store.remember('Kept here.').record
        skipped = store.remember('Other retired target.').record
        separate = store.remember('Other surviving support.').record
        withheld = store.remember('A saved memory this device forgot.').record
        note = store.remember('Independent note.', citations=(CitationInput(skipped.id),)).record
        retained_loser = store.remember('Before a separate correction.', citations=(CitationInput(separate.id),)).record
        operation = correct(store, 'replace', [retained_loser.id], note.content, carry=True)
        edge = note.citations[0]['edge_id']
        if last_change == 'reassert':
            result = store.update_citations(note.id, memory_revision=store.observe(note.id).memory_revision,
                                            add=(CitationInput(skipped.id),))
            assert result['reasserted'] == [edge]
        else:
            result = store.update_citations(note.id, memory_revision=store.observe(note.id).memory_revision,
                                            remove=(edge,))
            assert result['removed'] == [edge]
        revision = citations_revision_for(store.get(note.id))
        correct(store, 'merge', [kept.id, skipped.id], 'Merged wording.')
    homes.seed_destination_record(kept.content)
    generation = homes.seal_destination_erasure(withheld.id, withheld.incarnation_id)
    # Complete the local forget before asking the checkpoint owner to snapshot its store.
    with homes.as_destination(), closing(MemoryStore(load_config())) as store:
        assert store.database.erasure_generation_floor() == generation
    file = exported_file(homes)
    decisions = classify(homes, file)
    assert any(skipped.id in group.skipped for group in decisions.groups)
    previews = []
    with yield_operation_admission():
        outcome = homes.import_file(*file, approve=lambda p: previews.append(p) or True)
    assert outcome.verified, outcome.to_dict()
    assert outcome.removed_links == 1
    preview, = previews
    assert (preview.new_records, preview.already_here, preview.skipped_records,
            preview.withheld_records, preview.removed_links) == (3, 1, 2, 1, 1)
    receipt = json.loads(outcome.path.read_bytes())
    assert (receipt['publication_identity']['counts']['records'], receipt['already_here'], receipt['skipped_records'],
            receipt['erasure_withheld'], receipt['removed_links']) == (3, 1, 2, 1, 1)
    with homes.as_destination(), closing(MemoryStore(load_config())) as store:
        out = store.get(note.id)
        assert out.content == note.content
        events = [e for e in store.subject_events_for_record(note.id) if e.event_type.value == 'citations_changed']
        for event in events:
            assert edge not in event.metadata['removed'] + event.metadata['reasserted']
            assert all(entry['edge_id'] != edge for entry in event.metadata['added'])
        assert any('citation was left out' in (event.reason or '') for event in store.subject_events_for_record(note.id)
                   if event.event_type.value == 'arrived')
        entries, replayed, consistent = reduce_citations(events, incarnation_id=out.incarnation_id)
        assert consistent and replayed == revision == citations_revision_for(out)
        assert entries == out.citations and [e['target_id'] for e in entries] == [separate.id]
    onward = TransferHomes(tmp_path / 'onward', source_user=DESTINATION_USER)
    onward.source = homes.destination
    onward.prepare_destination()
    publish(onward, exported_file(onward))
    with onward.as_destination(), closing(MemoryStore(load_config())) as store:
        revert_correction(store, operation)
        assert store.get(note.id).citations == []
