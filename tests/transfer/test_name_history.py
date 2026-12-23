"""An export file leaves local code reference checks on the exporting device."""
from contextlib import closing

from daecore.config import load_config
from daecore.memory.code_references.decisions import ABSENCE_SECONDS
from daecore.memory.store import MemoryStore
from daecore.operations.contract import Initiator
from daecore.operations.registry import INTERNAL_OPERATION_TYPES
from daecore.operations.runtime import operation_scope
from tests._helpers.name_rounds import flags, histories, matched_files, publish_round

FILES = ('/workspace/alpha/config.py', '/workspace/beta/config.py')


def test_export_moves_memory_but_leaves_name_history_behind(homes):
    homes.seed_source(imported=False, owned=0)
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        with operation_scope(INTERNAL_OPERATION_TYPES['canonical-store-mutation'], initiator=Initiator.INTERNAL):
            record = store.remember('Use `old.py`.').record
            named = store.remember('Read `config.py`.').record
            at = max(record.created_at, named.created_at).timestamp()
            for offset, present in ((1, True), (100, False), (101 + ABSENCE_SECONDS, False)):
                assert publish_round(
                    store, at + offset, lambda target, _workspace, present=present: present or target.record_id == named.id,
                    workspaces=('source-workspace',),
                    files=lambda target, _workspace: FILES if target.record_id == named.id else ()).published
        before = (histories(store, (record.id, named.id)), matched_files(store, named.id))
        assert flags(store, record.id) == ('old.py',) and before[1] == [FILES]
    homes.prepare_destination()
    exported, outcome = homes.move()
    assert exported.ok and outcome.ok, (exported, outcome)
    with homes.as_destination(), closing(MemoryStore(load_config())) as store:
        assert store.get(record.id).content == record.content
        assert store.get(named.id).content == named.content
        # No check has run on this device: nothing is published, so nothing is flagged.
        assert store.database.name_published_round() is None and flags(store, record.id) == ()
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        assert (histories(store, (record.id, named.id)), matched_files(store, named.id)) == before


def test_export_preserves_the_latest_authored_assertion_for_name_history(homes):
    from datetime import timedelta

    from daecore.config import load_config
    from daecore.memory.code_references.targets import assertion_basis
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
    exported, outcome = homes.move()
    assert exported.ok and outcome.ok
    with homes.as_destination(), closing(MemoryStore(load_config())) as store:
        received = assertion_basis(store.get(record.id), store.subject_events_for_record(record.id),
                                   store.database.undone_effects_for_record(record.id))
        assert received.asserted_at == original.asserted_at
        # The arrival is a release: only a check that captured the text after it counts for it.
        assert received.release is not None and received.release != original.release
        assert received.identity != original.identity
