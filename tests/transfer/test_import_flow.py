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


def test_labels_stay_local_and_do_not_make_the_store_nonempty(homes) -> None:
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


@pytest.mark.parametrize('populated', [True, False], ids=['nonempty', 'workspace-required'])
def test_import_checks_admission_before_approval(homes, populated):
    homes.seed_source()
    if populated:
        homes.prepare_destination()
        homes.seed_destination_record()
    exported, code = homes.export()
    assert exported.ok
    added = homes.import_file(exported.path, code, enter_code=lambda *_: pytest.fail('ineligible device prompted for code'),
                             approve=lambda _: pytest.fail('ineligible file offered for approval'))
    assert added.refusal_code == ('destination_not_empty' if populated else 'workspace_required')
    if not populated:
        assert added.recovery_command == 'daecore add <repository>'
    assert not homes.pending_imports()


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


def test_reopening_a_completed_export_never_repeats_publication(homes):
    homes.seed_source()
    homes.prepare_destination()
    exported, code = homes.export()
    assert homes.import_file(exported.path, code).verified
    before = homes.store_sha256(homes.destination)
    second = homes.import_file(exported.path, code)
    assert second.refusal_code == 'destination_not_empty'
    assert homes.store_sha256(homes.destination) == before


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
