"""A device transfer leaves machine-local name observations at the source."""
from contextlib import closing

from daecore.config import load_config
from daecore.memory.name_state import ABSENCE_SECONDS, NameObservation
from daecore.memory.store import MemoryStore
from daecore.operations.contract import Initiator
from daecore.operations.registry import INTERNAL_OPERATION_TYPES
from daecore.operations.runtime import operation_scope


def test_transfer_moves_memory_but_leaves_name_history_behind(homes):
    homes.seed_source(imported=False, owned=0)
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        with operation_scope(INTERNAL_OPERATION_TYPES['canonical-store-mutation'], initiator=Initiator.INTERNAL):
            record = store.remember('Use `old.py`.').record
            at = record.created_at.timestamp()
            for offset, present in ((1, True), (100, False), (101 + ABSENCE_SECONDS, False)):
                capture = store.capture_name_targets()
                observed = NameObservation('source-workspace', f'scan-{offset}', 'source-process',
                                           at + offset, at + offset + 1, 'a' * 64, present)
                store.commit_name_observations(capture, {target: (observed,) for target in capture.targets})
            named = store.remember('Read `config.py`.').record
            capture = store.capture_name_targets()
            named_at = named.created_at.timestamp() + 1
            observed = NameObservation('source-workspace', 'candidate-scan', 'source-process', named_at, named_at + 1,
                                       'a' * 64, True, file_paths=('/workspace/alpha/config.py', '/workspace/beta/config.py'))
            store.commit_name_observations(capture, {target: (observed,) for target in capture.targets
                                                     if target.record_id == named.id})
        before = store.name_histories((record.id,))
        assert before
        files_before = store.database.name_file_matches((named.id,))
        assert list(files_before.values()) == [('/workspace/alpha/config.py', '/workspace/beta/config.py')]
    homes.prepare_destination()
    outcome, sent = homes.receive()
    assert sent is not None and sent['ok'] and outcome.ok, (sent, outcome.to_dict())
    with homes.as_destination(), closing(MemoryStore(load_config())) as store:
        assert store.get(record.id).content == record.content
        assert store.database.name_targets() == () and store.name_histories((record.id,)) == {}
        assert store.get(named.id).content == named.content
        assert store.database.name_file_matches((named.id,)) == {}
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        assert store.name_histories((record.id,)) == before
        assert store.database.name_file_matches((named.id,)) == files_before


def test_transfer_preserves_the_latest_authored_assertion_for_name_history(homes):
    from datetime import timedelta

    from daecore.config import load_config
    from daecore.memory.name_state import assertion_basis
    from tests.memory.test_name_history import NOW
    from tests.transfer._harness import canonical_mutation

    homes.seed_source(imported=False, owned=0)
    with homes.as_source(), closing(MemoryStore(load_config())) as store, canonical_mutation():
        record = store.remember('Use `old_name`.', now=NOW).record
        store.remember(record.content, now=NOW + timedelta(days=1))
        original = assertion_basis(store.get(record.id), store.subject_events_for_record(record.id),
                                   store.database.undone_effects_for_record(record.id))
        assert original.asserted_at == (NOW + timedelta(days=1)).timestamp()
    homes.prepare_destination()
    outcome, sent = homes.receive()
    assert sent is not None and sent['ok'] and outcome.ok
    with homes.as_destination(), closing(MemoryStore(load_config())) as store:
        received = assertion_basis(store.get(record.id), store.subject_events_for_record(record.id),
                                   store.database.undone_effects_for_record(record.id))
        assert received.asserted_at == original.asserted_at
        assert received.recheck_after > original.recheck_after
        assert received.identity != original.identity
