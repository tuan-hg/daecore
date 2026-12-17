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
        connection = store._connection()
        connection.execute("UPDATE daecore_meta SET value='5' WHERE key='encrypted_meta_schema_version'")
        connection.commit()
        identity = inspection.inspect_meta(store.store_path, MASTER_KEY)
        assert identity.governed_row_count == 2
        # Frozen from the buffered implementation, through the same encrypted store in the format it had then.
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


def test_one_read_of_a_project_gives_each_digest_its_own_read_would(tmp_path):
    from hashlib import sha256

    from daecore.memory.canonical.query_projection import QUERY_TABLES
    from daecore.memory.canonical.store_schema import NON_RESTORABLE_TABLES, open_store_snapshot
    from daecore.security.key_material import derive_project_key
    from daecore.sqlite_identity import framed, update_with_rowset
    from tests.backup.checkpoint.test_engine import _seed_project

    writer = _seed_project(tmp_path)
    try:
        identity = inspection.inspect_project(writer.store_path, 'ws-checkpoint', MASTER_KEY)
        key = derive_project_key(MASTER_KEY, 'ws-checkpoint')
        with open_store_snapshot(writer.store_path, key) as conn:
            populated = {name: conn.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
                         for name in ('records', 'record_queries', 'daecore_meta')}
            assert all(populated.values()), populated
            change = sha256()
            for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table' "
                                        "AND name NOT LIKE 'sqlite_%' ORDER BY name").fetchall():
                if name not in NON_RESTORABLE_TABLES | QUERY_TABLES:
                    change.update(framed(name.encode()))
                    update_with_rowset(change, conn.execute(f'SELECT * FROM "{name}"'))
            assert identity.whole_sha256 == inspection.semantic_database_digest(conn)
            assert identity.semantic_sha256 == inspection.semantic_database_digest(
                conn, exclude_tables=QUERY_TABLES)
            assert identity.change_sha256 == change.hexdigest()
    finally:
        writer.close()


def test_labeling_never_makes_a_project_look_changed(tmp_path):
    from daecore.classifier.inputs import input_digest, memory_input
    from daecore.classifier.installation import read_installation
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
