"""Admission of an authenticated export file on the destination."""
import pytest

from tests.transfer._harness import DESTINATION_USER


def test_corpus_only_history_is_admitted(homes) -> None:
    seeded = homes.seed_source()
    homes.prepare_destination()
    homes.seed_destination_corpus_delivery()

    exported, outcome = homes.move()

    assert exported.ok, exported.detail
    assert outcome.ok is True, outcome.to_dict()
    assert sorted(homes.read_store(homes.destination, DESTINATION_USER)['records']) == homes.destination_record_ids(seeded)


def test_document_labels_stay_local_when_adding_saved_memories(homes) -> None:
    from contextlib import closing

    from daecore.classifier.inputs import input_digest, memory_input
    from daecore.config import load_config
    from daecore.memory.store import MemoryStore
    from tests._helpers.labels import CONTRACT, label, put_label
    from tests.transfer._harness import canonical_mutation

    def labeled(digests, role):
        with closing(MemoryStore(load_config())) as store, canonical_mutation():
            for digest in digests:
                put_label(store, digest, label(role))

    seeded = homes.seed_source(imported=False)
    sent = [input_digest(memory_input(record.content)) for record in seeded['records']]
    with homes.as_source():
        labeled(sent, 'decision')
    homes.prepare_destination()
    with homes.as_destination():
        # Labels of the destination's own document sections hold no memory.
        labeled([input_digest(memory_input('A destination corpus section.'))], 'procedure')

    exported, outcome = homes.move()

    assert exported.ok, exported.detail
    assert outcome.ok is True, outcome.to_dict()
    assert sorted(homes.read_store(homes.destination, DESTINATION_USER)['records']) == homes.destination_record_ids(seeded)
    with homes.as_destination(), closing(MemoryStore(load_config(), create=False, recovery_ro=True)) as store:
        # The received text is owed and labeled again here.
        assert store.facet_labels(sent, contract=CONTRACT) == {}


def test_populated_device_keeps_its_connected_agent_memory_and_approves_exact_counts(homes):
    from tests.transfer._harness import OWNED_CONTENTS, TransferHomes

    seeded = homes.seed_source(imported=False, owned=2)
    # Connect through the same sync path an exporting installation uses.
    active = TransferHomes(homes.root / 'connected', source_user=DESTINATION_USER)
    active.source, active.source_codex_root = homes.destination, homes.destination_codex_root
    homes.prepare_destination()
    active.seed_source(imported=True, owned=0)
    kept = homes.seed_destination_record(OWNED_CONTENTS[0])
    before = homes.read_store(homes.destination, DESTINATION_USER)
    consent = homes.ledger_bytes(homes.destination)
    assert consent is not None and any(r.startswith('imp_') for r in before['records'])
    previews = []
    exported, code = homes.export()
    added = homes.import_file(exported.path, code, approve=lambda p: previews.append(p) or True)
    assert added.verified, added.to_dict()
    preview, = previews
    assert (preview.new_records, preview.already_here, preview.skipped_records, preview.withheld_records) == (1, 1, 0, 0)
    import json
    receipt = json.loads(added.path.read_bytes())
    assert receipt['already_here'] == 1 and receipt['skipped_records'] == receipt['removed_links'] == 0
    assert preview.space and added.counts['records'] == 1
    after = homes.read_store(homes.destination, DESTINATION_USER)
    assert set(after['records']) == set(before['records']) | set(seeded['owned_ids'])
    assert all(after['records'][r].to_dict() == record.to_dict() for r, record in before['records'].items())
    assert sum(e.is_duplicate_arrival and e.record_id == kept for e in after['event_list']) == 1
    assert homes.ledger_bytes(homes.destination) == consent and not homes.pending_imports()


def test_decline_releases_staging_and_a_later_import_starts_over(homes):
    homes.seed_source()
    homes.prepare_destination()
    homes.seed_destination_disconnected_consent()
    consent = homes.ledger_bytes(homes.destination)
    assert consent is not None
    exported, code = homes.export()
    assert exported.ok
    assert homes.import_file(exported.path, code, approve=lambda _: False).refusal_code == 'declined'
    assert not homes.pending_imports()
    assert not list((homes.destination / 'imports').glob('*.json'))
    assert homes.read_store(homes.destination, DESTINATION_USER)['records'] == {}
    assert homes.ledger_bytes(homes.destination) == consent
    assert homes.import_file(exported.path, code).verified
    assert homes.ledger_bytes(homes.destination) == consent


@pytest.mark.parametrize('choice', ['decline', 'delete', 'same-size-edit', 'replacement', 'unlink-failed'])
def test_delete_offer_only_removes_the_authenticated_export(homes, choice, monkeypatch):
    import os
    from pathlib import Path

    from daecore.operation_files import WorkArea

    homes.seed_source(owned=1, imported=False)
    homes.prepare_destination()
    exported, code = homes.export()
    path = exported.path
    before = path.stat()
    expected = path.read_bytes()

    def offer(outcome, offered):
        nonlocal expected
        assert offered == path and outcome.verified and outcome.path.is_file()
        if choice == 'same-size-edit':
            expected = bytes([expected[0] ^ 1]) + expected[1:]
            path.write_bytes(expected)
            os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        if choice == 'replacement':
            other = path.with_suffix('.other')
            other.write_bytes(expected)
            os.replace(other, path)
        if choice == 'unlink-failed':
            unlink = Path.unlink
            def refuse_once(file, *args, **kwargs):
                if file.parent.name == '.withdrawn':
                    monkeypatch.setattr(Path, 'unlink', unlink)
                    raise PermissionError('the file could not be removed')
                return unlink(file, *args, **kwargs)
            monkeypatch.setattr(Path, 'unlink', refuse_once)
        return choice != 'decline'

    added = homes.import_file(path, code, offer_delete=offer)
    assert added.verified, added.to_dict()
    assert added.file_disposition == {'decline': 'kept', 'delete': 'deleted', 'unlink-failed': 'unavailable'}.get(choice, 'changed')
    if choice == 'delete':
        assert not path.exists()
    else:
        assert path.read_bytes() == expected
    assert set(path.parent.iterdir()) == (set() if choice == 'delete' else {path})
    assert not WorkArea(homes.destination).publication_areas()


@pytest.mark.parametrize('damage', ['binding_only', 'unverified', 'missing_digest', 'invalid_count',
                                    'wrong_total', 'wrong_index_count', 'invalid_version', 'changed_digest'])
def test_replay_requires_the_complete_historical_result(homes, damage):
    import json

    homes.seed_source(owned=1, imported=False)
    homes.prepare_destination()
    exported, code = homes.export()
    added = homes.import_file(exported.path, code)
    assert added.verified and not homes.pending_imports()
    original = added.path.read_bytes()
    receipt = json.loads(original)
    identity = receipt['publication_identity']
    mutations = {
        'binding_only': lambda: receipt.pop('publication_identity'),
        'unverified': lambda: receipt.update(verified=False),
        'missing_digest': lambda: identity.pop('record_payloads_sha256'),
        'invalid_count': lambda: receipt.update(already_here=False),
        'changed_digest': lambda: identity.update(event_payloads_sha256='a' * 64),
        'wrong_total': lambda: receipt.update(already_here=receipt['already_here'] + 1),
        'invalid_version': lambda: identity.update(schema_version=float(identity['schema_version'])),
        'wrong_index_count': lambda: receipt.update(index_chunk_count=receipt['index_chunk_count'] + 1),
    }
    mutations[damage]()
    if damage == 'binding_only':
        receipt = {key: receipt[key] for key in ('export_id', 'manifest_digest')}
    damaged = json.dumps(receipt).encode()
    added.path.write_bytes(damaged)
    before = homes.store_sha256(homes.destination)
    replay = homes.import_file(exported.path, code)
    assert replay.ok and replay.verified and replay.report == 'repaired'
    assert replay.application == 'already_applied' and replay.counts['records'] == 0
    assert added.path.read_bytes() == original and exported.path.is_file()
    assert homes.store_sha256(homes.destination) == before
    retried = homes.import_file(exported.path, code)
    assert retried.verified and retried.counts['records'] == 0
    assert homes.store_sha256(homes.destination) == before


def test_reopening_a_completed_export_never_repeats_publication(homes):
    homes.seed_source()
    homes.prepare_destination()
    exported, code = homes.export()
    assert homes.import_file(exported.path, code).verified
    from daecore.transfer.completion import result_path
    receipt = result_path(homes.destination, exported.export_id)
    previous = receipt.read_bytes(), receipt.stat().st_mtime_ns
    before = homes.store_sha256(homes.destination)
    second = homes.import_file(exported.path, code)
    assert second.verified and second.counts['records'] == 0, second.to_dict()
    assert homes.store_sha256(homes.destination) == before
    assert (receipt.read_bytes(), receipt.stat().st_mtime_ns) == previous


@pytest.mark.parametrize('unavailable', [False, True])
def test_disk_refusal_precedes_approval(homes, monkeypatch, unavailable):
    from types import SimpleNamespace

    homes.seed_source()
    homes.prepare_destination()
    exported, code = homes.export()

    def disk_usage(path):
        if unavailable:
            raise OSError('disk usage unavailable')
        return SimpleNamespace(total=1, used=1, free=0)
    monkeypatch.setattr('daecore.disk_capacity.shutil.disk_usage', disk_usage)
    outcome = homes.import_file(exported.path, code, approve=lambda _: pytest.fail('unexpected approval'))
    assert outcome.refusal_code == ('destination_not_ready' if unavailable else 'insufficient_space')
    if unavailable:
        assert outcome.recovery_command == 'daecore doctor -v'
    assert str(homes.destination) in outcome.detail
    assert not homes.pending_imports()


@pytest.mark.parametrize('kind', ['directory', 'short-header'])
def test_intake_requires_a_regular_file_and_a_bounded_header(homes, tmp_path, kind):
    path = tmp_path / 'entry'
    if kind == 'directory':
        path.mkdir()
    else:
        path.write_bytes(b'not an export file')
    outcome = homes.import_file(path, None, enter_code=lambda *_: pytest.fail('prompted before validating header'))
    assert not outcome.ok and not homes.pending_imports()


@pytest.mark.parametrize('recover', [False, True])
def test_code_entry_stops_after_three_attempts(homes, recover):
    from daecore.transfer.export_file import ExportCode

    homes.seed_source()
    homes.prepare_destination()
    exported, code = homes.export()
    wrong = ExportCode.generate()
    attempts = []

    def enter(attempt, reason):
        attempts.append((attempt, reason))
        return (code if recover and attempt == 3 else wrong).reveal()

    outcome = homes.import_file(exported.path, None, enter_code=enter)
    assert [n for n, _ in attempts] == [1, 2, 3]
    assert attempts[0][1] is None and all(reason for _, reason in attempts[1:])
    assert outcome.verified == recover
    if not recover:
        assert outcome.refusal_code == 'export_code_wrong'
    assert not homes.pending_imports()


def test_job_open_failures_return_a_typed_outcome(homes, monkeypatch):
    from daecore.storage import database

    homes.seed_source()
    homes.prepare_destination()
    exported, code = homes.export()
    original = database.open_encrypted_db

    def open_db(path, *args, **kwargs):
        if path.name == 'state.enc':
            raise database.EncryptedDbUnavailable('storage unavailable')
        return original(path, *args, **kwargs)

    monkeypatch.setattr(database, 'open_encrypted_db', open_db)
    outcome = homes.import_file(exported.path, code, approve=lambda _: pytest.fail('unvalidated preview'))
    assert outcome.refusal_code == 'import_job_unavailable'
    assert not homes.pending_imports()


def test_import_requires_setup_before_code_entry_or_key_creation(homes):
    from daecore.security.key_material import encrypted_artifacts_present

    homes.seed_source(owned=1, imported=False)
    exported, code = homes.export()
    outcome = homes.import_file(exported.path, code, enter_code=lambda *_: pytest.fail('prompted before setup'))
    assert outcome.refusal_code == 'destination_not_ready' and outcome.recovery_command == 'daecore setup'
    assert not encrypted_artifacts_present(homes.destination)
