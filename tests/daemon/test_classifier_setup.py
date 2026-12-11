"""Classifier changes cross real managed state and the canonical store in isolated homes."""
from contextlib import ExitStack, closing
from types import SimpleNamespace

import pytest

from daecore import exit_codes
from daecore.classifier import installation as choice
from daecore.daemon import classifier_setup as setup
from daecore.inference.model.cache import CacheCollectionReport
from daecore.memory.store import MemoryStore
from daecore.storage.index.generations import generation_lease, pointer_path
from tests._helpers.labels import CONTRACT, label, put_label
from tests._helpers.memory_store import store_config
from tests._helpers.serving_index import publish_index

_observe_labels = setup.wait_for_labels

pytestmark = pytest.mark.usefixtures('runtime_replacement_authority')


@pytest.fixture
def transition(tmp_path, monkeypatch):
    config = store_config(tmp_path)
    config.index_path = tmp_path / 'no-index.db'
    monkeypatch.setattr('daecore.config.load_daemon_config', lambda: config)
    events = []
    monkeypatch.setattr('daecore.daemon.status.build_snapshot', lambda: {'alive': True})
    monkeypatch.setattr('daecore.daemon.activation.request_daemon_stop', lambda: events.append('stop') or True)
    monkeypatch.setattr('daecore.daemon.runtime_switch.restart_runtime_daemon', lambda _exe: events.append('restart') or True)
    monkeypatch.setattr('daecore.daemon.runtime.current_target', lambda: tmp_path / 'runtime')
    monkeypatch.setattr('daecore.enablement.is_disabled', lambda **_kw: False)
    # Keep the real lifecycle gate and state/store operations. Model transfer,
    # cache collection and OS process control are isolated at their I/O edges.
    monkeypatch.setattr('daecore.inference.model_preparation.prepare_classifier', lambda: events.append('probe'))
    monkeypatch.setattr('daecore.inference.model.cache.release_runtime_bundle_family', lambda _family: True)
    monkeypatch.setattr('daecore.inference.model.cache.collect_model_cache', lambda **_kw: CacheCollectionReport())
    monkeypatch.setattr(setup, 'wait_for_labels', lambda _config: events.append('observe') or exit_codes.OK)
    return config, events


def test_install_publishes_only_after_probe_and_restarts_before_observing(transition, monkeypatch):
    config, events = transition
    def probe():
        assert not choice.installed()
        events.append('probe')
    monkeypatch.setattr('daecore.inference.model_preparation.prepare_classifier', probe)
    assert setup.configure_classifier('install') == exit_codes.OK
    assert choice.installed()
    assert events == ['stop', 'probe', 'restart', 'observe']


@pytest.mark.parametrize('initially_installed', [False, True])
def test_failed_install_preserves_choice_and_restarts_previous_daemon(transition, monkeypatch, initially_installed):
    if initially_installed:
        choice.publish_installation(True)
    previous = choice.read_installation()
    def fail():
        raise RuntimeError('functional probe failed')
    monkeypatch.setattr('daecore.inference.model_preparation.prepare_classifier', fail)
    assert setup.configure_classifier('install') == exit_codes.FAILED
    assert choice.read_installation() == previous
    assert transition[1] == ['stop', 'restart']


def test_declined_removal_never_stops_or_changes_state(transition, monkeypatch):
    choice.publish_installation(True)
    previous = choice.read_installation()
    monkeypatch.setattr('daecore.approval.approve_binary', lambda **_kw: SimpleNamespace(approved=False))
    assert setup.configure_classifier('remove') == exit_codes.USAGE
    assert choice.read_installation() == previous
    assert transition[1] == []


def test_failed_stop_cannot_publish_removal(transition, monkeypatch):
    choice.publish_installation(True)
    previous = choice.read_installation()
    def fail():
        raise RuntimeError('daemon did not stop')
    monkeypatch.setattr('daecore.daemon.activation.request_daemon_stop', fail)
    assert setup.configure_classifier('remove', assume_yes=True) == exit_codes.FAILED
    assert choice.read_installation() == previous
    assert transition[1] == ['restart']


def _labeled_store(config):
    store = MemoryStore(config)
    record = store.remember('Keep this exact canonical text.').record
    put_label(store, record, label('decision'))
    from daecore.time_utils import utc_now
    store.commit_facet_labels({}, {b'x' * 32: 'temporary failure'}, contract=CONTRACT,
                              erasure_generation=store.database.erasure_generation_floor(),
                              installation_generation=choice.read_installation().generation, now=utc_now())
    return store, record


def test_remove_purges_labels_and_retries_but_preserves_records_history_and_backup(transition, tmp_path):
    config, events = transition
    store, record = _labeled_store(config)
    with closing(store):
        before_record = store.get(record.id).to_dict()
        before_events = [e.to_dict() for e in store.subject_events_for_record(record.id)]
    backup = tmp_path / 'preserved-backup.enc'
    backup.write_bytes(b'pre-existing encrypted backup bytes')
    assert setup.label_count(config) == 1
    assert setup.configure_classifier('remove', assume_yes=True) == exit_codes.OK
    assert not choice.installed() and not choice.read_installation().cleanup_pending
    with closing(MemoryStore(config, create=False)) as store:
        assert store.database.facet_label_count() == 0
        assert store.database.facet_label_retries(contract=CONTRACT) == {}
        assert store.get(record.id).to_dict() == before_record
        assert [e.to_dict() for e in store.subject_events_for_record(record.id)] == before_events
    assert backup.read_bytes() == b'pre-existing encrypted backup bytes'
    assert events == ['stop', 'restart']


def test_interrupted_remove_is_durably_absent_and_startup_recovery_converges(transition, monkeypatch):
    config, _ = transition
    store, record = _labeled_store(config)
    store.close()
    real_purge = MemoryStore.purge_facet_labels
    def fail(_store):
        assert not choice.installed() and choice.read_installation().cleanup_pending
        raise OSError('interrupted purge')
    monkeypatch.setattr(MemoryStore, 'purge_facet_labels', fail)
    monkeypatch.setattr('daecore.enablement.is_disabled', lambda **_kw: True)
    assert setup.configure_classifier('remove', assume_yes=True) == exit_codes.FAILED
    assert not choice.installed() and choice.read_installation().cleanup_pending
    monkeypatch.setattr(MemoryStore, 'purge_facet_labels', real_purge)
    removed, _ = setup.reconcile_absence(config)
    assert removed == 1
    assert not choice.read_installation().cleanup_pending
    assert setup.reconcile_absence(config)[0] == 0
    with closing(MemoryStore(config, create=False)) as store:
        assert store.get(record.id).content == record.content
        assert store.database.facet_label_retries(contract=CONTRACT) == {}


def test_model_cleanup_that_fails_stays_pending_and_reports_instead_of_raising(transition, monkeypatch, capsys):
    config, events = transition
    _labeled_store(config)[0].close()

    def refuse(_family):
        raise RuntimeError('could not publish model runtime lease')

    monkeypatch.setattr('daecore.inference.model.cache.release_runtime_bundle_family', refuse)
    assert setup.configure_classifier('remove', assume_yes=True) == exit_codes.PARTIAL
    state = choice.read_installation()
    assert not state.installed and state.cleanup_pending
    assert setup.label_count(config) == 0
    assert 'could not publish model runtime lease' in capsys.readouterr().out
    assert events == ['stop', 'restart']


def test_a_disabled_install_defers_the_daemon_restart(transition, monkeypatch):
    monkeypatch.setattr('daecore.enablement.is_disabled', lambda **_kw: True)
    assert setup.configure_classifier('install') == exit_codes.OK
    assert transition[1] == ['stop', 'probe']
    assert choice.installed()


def _observing(monkeypatch, config, alive):
    """The real observer over one owed memory, with each status probe answered from `alive`."""
    with closing(MemoryStore(config)) as store:
        record = store.remember('Waiting for the installed worker.').record
    choice.publish_installation(True)
    monkeypatch.setattr('daecore.inference.roles.classifier.current_contract', lambda: CONTRACT)
    probes = iter(alive)
    monkeypatch.setattr('daecore.daemon.status.build_snapshot', lambda: {'alive': next(probes)})
    clock = [0.0]
    def advance(seconds):
        clock[0] += seconds
    monkeypatch.setattr(setup, 'time', SimpleNamespace(monotonic=lambda: clock[0], sleep=advance))
    return record


def test_daecore_stopping_ends_the_observer_with_a_partial_result(transition, monkeypatch, capsys):
    config, _ = transition
    _observing(monkeypatch, config, [True, False])
    assert _observe_labels(config) == exit_codes.PARTIAL
    assert 'Labeling paused' in capsys.readouterr().err


def test_final_labels_committed_during_the_health_probe_count_as_complete(transition, monkeypatch, capsys):
    config, _ = transition
    with closing(MemoryStore(config)) as writer:
        record = writer.remember('The worker finishes while its health is being checked.').record
        choice.publish_installation(True)
        monkeypatch.setattr('daecore.inference.roles.classifier.current_contract', lambda: CONTRACT)

        def finish():
            put_label(writer, record, label())
            return {'alive': False}

        monkeypatch.setattr('daecore.daemon.status.build_snapshot', finish)
        assert _observe_labels(config) == exit_codes.OK

    assert 'all current text is labeled' in capsys.readouterr().out


@pytest.mark.parametrize(('snapshot', 'expected', 'retry'), [
    ({'pid': 123, 'health_error': 'daemon_credential_unproven'}, 'daemon_credential_unproven', True),
    ({'starting': True}, 'Daecore is starting', True),
    ({'starting': True, 'health_error': 'daemon_identity_mismatch'}, 'daemon_identity_mismatch', False),
])
def test_an_unverified_daemon_is_reported_as_unverified(transition, monkeypatch, capsys, snapshot, expected, retry):
    config, _ = transition
    _observing(monkeypatch, config, [])
    monkeypatch.setenv('DAECORE_SPAWN_TIMEOUT', '8')
    attempts = []
    def unavailable():
        attempts.append(setup.time.monotonic())
        assert len(attempts) == 1 or attempts[-2] < 8
        return {'alive': False, **snapshot}
    monkeypatch.setattr('daecore.daemon.status.build_snapshot', unavailable)
    assert _observe_labels(config) == exit_codes.PARTIAL
    assert attempts[-1] == (8 if retry else 0)
    message = capsys.readouterr().err
    assert expected in message and 'not running' not in message


def test_committed_progress_keeps_the_install_waiting_through_missed_health_checks(transition, monkeypatch, capsys):
    config, _ = transition
    first = _observing(monkeypatch, config, [])
    monkeypatch.setenv('DAECORE_SPAWN_TIMEOUT', '8')
    with closing(MemoryStore(config, create=False)) as writer:
        second = writer.remember('The next batch finishes later.').record
        pending = {6: first, 12: second}

        def unavailable():
            assert pending, 'the observer must notice the final commit before probing again'
            record = pending.pop(setup.time.monotonic(), None)
            if record is not None:
                put_label(writer, record, label())
            return {'alive': False, 'health_error': 'daemon_credential_unproven'}

        monkeypatch.setattr('daecore.daemon.status.build_snapshot', unavailable)
        assert _observe_labels(config) == exit_codes.OK
        assert not pending
    out = capsys.readouterr().out
    assert '2 texts remain' in out and 'all current text is labeled' in out


def test_labeling_can_finish_after_an_inconclusive_health_probe(transition, monkeypatch, capsys):
    config, _ = transition
    record = _observing(monkeypatch, config, [])
    with closing(MemoryStore(config, create=False)) as writer:
        probes = iter([False, True])

        def probe():
            if next(probes):
                put_label(writer, record, label())
                return {'alive': True}
            return {'alive': False, 'health_error': 'daemon_credential_unproven'}

        monkeypatch.setattr('daecore.daemon.status.build_snapshot', probe)
        assert _observe_labels(config) == exit_codes.OK
    assert 'all current text is labeled' in capsys.readouterr().out


@pytest.mark.parametrize('readable_after_wait', [True, False])
def test_install_observer_retries_a_busy_generation_before_judging_it(
    transition, monkeypatch, capsys, readable_after_wait,
):
    config, _ = transition
    with closing(MemoryStore(config)) as store:
        saved = store.remember('The observer must count the current index before reporting completion.').record
        choice.publish_installation(True)
        put_label(store, saved, label())
    publish_index(config.index_path)
    monkeypatch.setattr('daecore.inference.roles.classifier.current_contract', lambda: CONTRACT)

    waits = []
    with ExitStack() as held:
        held.enter_context(generation_lease(config.index_path))

        def finish_writer(seconds):
            assert not waits, 'an unreadable index must finish with a partial result'
            waits.append(seconds)
            held.close()
            if not readable_after_wait:
                pointer_path(config.index_path).unlink()

        monkeypatch.setattr(setup.time, 'sleep', finish_writer)
        assert _observe_labels(config) == (exit_codes.OK if readable_after_wait else exit_codes.PARTIAL)

    assert len(waits) == 1
    output = capsys.readouterr().out
    assert ('Classifier installed; all current text is labeled' in output) is readable_after_wait
    assert ('documents could not be counted' in output) is not readable_after_wait


def test_observer_interrupt_does_not_stop_daemon(transition, monkeypatch):
    # Restore the actual observer; the interrupt happens after a real owed count.
    config, events = transition
    with closing(MemoryStore(config)) as store:
        store.remember('Waiting for the installed worker.')
    choice.publish_installation(True)
    monkeypatch.setattr('daecore.inference.roles.classifier.current_contract', lambda: CONTRACT)
    monkeypatch.setattr('daecore.daemon.status.build_snapshot', lambda: {'alive': True})
    def interrupt(_seconds):
        raise KeyboardInterrupt
    monkeypatch.setattr(setup.time, 'sleep', interrupt)
    assert _observe_labels(config) == exit_codes.INTERRUPTED
    assert events == []
