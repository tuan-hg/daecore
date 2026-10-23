"""Checkpoint identities retain ledger ordering and one coherent read snapshot."""
import pytest

from daecore.assurance.events import AssuranceEventType
from daecore.backup.checkpoint import inspection
from daecore.storage.meta_store import open_meta_store
from tests.backup.checkpoint.test_engine import MASTER_KEY

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def _decision(ledger, label):
    ledger.append(
        AssuranceEventType.DECISION_COMMITTED,
        {'decision_kind': label, 'outcome': 'accepted'},
        correlation_id='checkpoint-fixture', event_id='AE-' + label,
        timestamp='2026-10-17T00:00:00Z',
    )


@pytest.mark.parametrize('interleave_checkpoint', [False, True])
def test_change_identity_matches_the_existing_digest_recipe(tmp_path, interleave_checkpoint):
    store = open_meta_store(tmp_path, MASTER_KEY)
    try:
        ledger = store.assurance_ledger()
        _decision(ledger, 'first')
        if interleave_checkpoint:
            # Bookkeeping adds a sequence gap without changing governed content.
            ledger.append(
                AssuranceEventType.CHECKPOINT_CREATED,
                {'checkpoint_id': 'fixture', 'state': 'created'},
                correlation_id='checkpoint-fixture', event_id='AE-checkpoint',
                timestamp='2026-10-17T00:00:00Z',
            )
        _decision(ledger, 'second')
        identity = inspection.inspect_meta(store.store_path, MASTER_KEY)
        assert identity.governed_row_count == 2
        # Frozen from the buffered implementation, through the same encrypted store.
        assert identity.change_sha256 == '74ea5bbbe80b381f678b9bd691719fbf3d4f10ccb65d5c15ea40017ae9376269'

        reverse = open_meta_store(tmp_path / 'reverse', MASTER_KEY)
        try:
            _decision(reverse.assurance_ledger(), 'second')
            _decision(reverse.assurance_ledger(), 'first')
            assert inspection.inspect_meta(reverse.store_path, MASTER_KEY).change_sha256 != identity.change_sha256
        finally:
            reverse.close()
    finally:
        store.close()


def test_ledger_count_and_rows_share_the_inspection_snapshot(tmp_path, monkeypatch):
    store = open_meta_store(tmp_path, MASTER_KEY)
    try:
        _decision(store.assurance_ledger(), 'first')
        expected = inspection.inspect_meta(store.store_path, MASTER_KEY)
        digest = inspection.semantic_database_digest

        def concurrent_commit(conn):
            _decision(store.assurance_ledger(), 'second')
            return digest(conn)

        with monkeypatch.context() as patch:
            patch.setattr(inspection, 'semantic_database_digest', concurrent_commit)
            during = inspection.inspect_meta(store.store_path, MASTER_KEY)
        assert during == expected
        after = inspection.inspect_meta(store.store_path, MASTER_KEY)
        assert after.governed_row_count == 2
        assert after.ledger_sequence == during.ledger_sequence + 1
        assert after.change_sha256 != during.change_sha256
    finally:
        store.close()


def test_labeling_never_makes_a_project_look_changed(tmp_path):
    from daecore.classifier_inputs import input_digest, memory_input
    from daecore.classifier_installation import read_installation
    from daecore.time_utils import utc_now
    from tests._helpers.labels import CONTRACT, label, put_label
    from tests.backup.checkpoint.test_engine import _seed_project

    writer = _seed_project(tmp_path)
    try:
        before = inspection.inspect_project(writer.store_path, 'ws-checkpoint', MASTER_KEY)
        labeled, failed = (input_digest(memory_input(text)) for text in ('labeled text', 'failed text'))
        put_label(writer, labeled, label('decision'))
        writer.commit_facet_labels({}, {failed: 'the classifier failed'}, contract=CONTRACT,
                                   erasure_generation=writer.erasure_generation_floor(), now=utc_now(),
                                   installation_generation=read_installation().generation)
        assert writer.facet_labels([labeled], contract=CONTRACT)
        assert failed in writer.facet_label_retries(contract=CONTRACT)
        after = inspection.inspect_project(writer.store_path, 'ws-checkpoint', MASTER_KEY)
        # Labels are derived data: they never call for a new checkpoint.
        assert after.change_sha256 == before.change_sha256
        assert after.canonical_row_count == before.canonical_row_count
    finally:
        writer.close()
