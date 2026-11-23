"""The managed classifier choice and its worker generation are explicit state."""
import json

import pytest

from daecore.classifier.installation import (
    ClassifierInstallation,
    ClassifierInstallationError,
    installed,
    publish_installation,
    read_installation,
    visible,
)
from daecore.operations.contract import Initiator
from daecore.operations.runtime import operation_scope


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    return tmp_path


def test_absent_record_is_not_installed(home):
    assert read_installation() == ClassifierInstallation(False, 0)
    assert not installed()
    assert not (home / 'classifier-installation.json').exists()


def test_remove_and_reinstall_advance_the_generation_and_retain_the_choice(home):
    with operation_scope('daecore.cli.update', initiator=Initiator.CLI):
        assert publish_installation(True) == ClassifierInstallation(True, 1)
        assert publish_installation(False) == ClassifierInstallation(False, 2)
        assert publish_installation(False) == ClassifierInstallation(False, 2)
        assert not installed()
        assert publish_installation(True) == ClassifierInstallation(True, 3)
    assert read_installation() == ClassifierInstallation(True, 3)


@pytest.mark.parametrize('value', [None, {}, {'schema': 1, 'installed': 'false', 'generation': 1},
                                 {'schema': 1, 'installed': False, 'generation': True},
                                 {'schema': 1, 'installed': False, 'generation': 0},
                                 {'schema': 2, 'installed': False, 'generation': 1}])
def test_malformed_record_never_becomes_a_default_choice(home, value):
    if isinstance(value, dict) and 'schema' in value:
        value = {**value, 'cleanup_pending': False}
    (home / 'classifier-installation.json').write_text(json.dumps(value), encoding='utf-8')
    with pytest.raises(ClassifierInstallationError):
        installed()


def test_pending_removal_cannot_be_cleared_by_preparation_or_overwritten_by_install(home):
    from daecore.classifier.installation import complete_cleanup

    with operation_scope('daecore.cli.update', initiator=Initiator.CLI):
        publish_installation(True)
        pending = publish_installation(False, cleanup_pending=True)
        assert publish_installation(False) == pending
        with pytest.raises(ClassifierInstallationError, match='finish classifier removal'):
            publish_installation(True)
        with pytest.raises(ClassifierInstallationError, match='changed during cleanup'):
            complete_cleanup(pending.generation - 1)
        assert read_installation() == pending
        complete_cleanup(pending.generation)
        assert not read_installation().cleanup_pending
        assert publish_installation(True).generation == pending.generation + 1


@pytest.mark.usefixtures('canonical_store_authority')
@pytest.mark.parametrize('reinstall', [False, True])
def test_a_batch_from_before_removal_cannot_publish_after_it(home, monkeypatch, reinstall):
    from daecore.daemon.labeler import Labeler
    from daecore.memory.store import MemoryStore
    from tests._helpers.classification import FakeClassifier
    from tests._helpers.memory_store import store_config

    with operation_scope('daecore.cli.update', initiator=Initiator.CLI):
        publish_installation(True)
    classifier = FakeClassifier()
    monkeypatch.setattr('daecore.inference.roles.classifier.current_contract', lambda: classifier.contract_digest)
    store = MemoryStore(store_config(home), encryption_key=b'i' * 32)
    store.remember('This batch was planned under an earlier installation.')
    original = classifier.classify_batch

    def change_during_inference(texts, **kwargs):
        stamps = original(texts, **kwargs)
        with operation_scope('daecore.cli.update', initiator=Initiator.CLI):
            publish_installation(False)
            store.purge_facet_labels()
            if reinstall:
                publish_installation(True)
        return stamps

    monkeypatch.setattr(classifier, 'classify_batch', change_during_inference)
    from types import SimpleNamespace

    worker = Labeler(SimpleNamespace(index_path=home / 'no-index.db'), store,
                     store.database.projection_worker_database(), load_classifier=lambda: classifier)
    try:
        result = worker.label_batch()
        assert result.planned == 1 and result.dropped and result.labeled == 0
        assert store.database.facet_label_count() == 0
        assert store.database.facet_label_retries(contract=classifier.contract_digest) == {}
    finally:
        worker.close()
        store.close()



def test_staged_bytes_cannot_activate_an_absent_classifier(home, monkeypatch):
    from daecore.inference.roles import classifier

    monkeypatch.setattr(classifier, 'available', lambda: True)
    monkeypatch.setattr(classifier, 'load_for_preparation', lambda **_kw: pytest.fail('absent classifier loaded'))
    assert classifier.load_default() is None
    assert classifier.current_contract() is None
    assert read_installation() == ClassifierInstallation()



def test_absent_choice_omits_model_placement_and_classifier_incident_state(home, monkeypatch, configuration_authority):
    from daecore.inference import profile
    from daecore.inference.accelerator import model_runtime_notice

    publish_installation(False)
    monkeypatch.setattr(profile.ProviderCircuits, 'snapshot_all', lambda _self: pytest.fail('absent feature read its incident ledger'))
    shown = profile.status_snapshot()
    assert 'bulk_classification' not in shown['roles']
    assert shown['provider_circuits'] == {}
    assert 'Classification:' not in model_runtime_notice('cpu')
    assert 'Embedding:' in model_runtime_notice('cpu') and 'Reranking:' in model_runtime_notice('cpu')


def test_nothing_shows_the_classifier_until_it_is_installed(home):
    assert not visible()
    with operation_scope('daecore.cli.update', initiator=Initiator.CLI):
        publish_installation(True)
        assert visible()
        publish_installation(False)
    assert not visible()


def test_a_damaged_record_keeps_the_classifier_visible_so_its_checks_report(home):
    (home / 'classifier-installation.json').write_text('{not json', encoding='utf-8')
    assert visible()


def test_a_home_that_refuses_reading_reads_as_never_installed(home, monkeypatch):
    def refused(*_args, **_kwargs):
        raise PermissionError('the home folder cannot be listed')

    # Reading would fail before learning whether a record exists; with none on disk, nothing shows.
    monkeypatch.setattr('daecore.classifier.installation.read_control_bytes', refused)
    assert not visible()
