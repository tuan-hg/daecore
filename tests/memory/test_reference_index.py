"""The reference index holds only what stored rows support, and refuses a revision it cannot trust."""
import pytest

from daecore.memory.canonical.errors import MemoryStoreIntegrityError
from daecore.memory.canonical.reference_index import (
    DURABLE_REFERENCE_INDEX_REVISION,
    rebuild_reference_index,
    reference_index_revision,
)
from daecore.memory.records.citations import CitationInput
from tests._helpers.evidence_ids import mem_ref

pytestmark = pytest.mark.usefixtures('canonical_store_authority')

_REVISION_KEY = 'durable_reference_index_revision'
_REFERENCES = 'SELECT owner_kind, owner_id, owner, target_id, target_incarnation_id FROM durable_reference_index'
_CITATIONS = 'SELECT owner_kind, owner_id, edge_id, target_id FROM canonical_citations'


def _set_revision(conn, value: str) -> None:
    conn.execute(
        'INSERT INTO runtime_state(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value',
        (_REVISION_KEY, value),
    )


@pytest.mark.parametrize(('stored', 'refusal'), [
    ('one', 'malformed'),
    ('-1', 'cannot be negative'),
    (str(DURABLE_REFERENCE_INDEX_REVISION + 1), 'newer runtime'),
])
def test_a_revision_the_store_cannot_trust_is_refused(store, stored, refusal):
    conn = store.database._connection()
    with store._locked():
        _set_revision(conn, stored)
        conn.commit()
    with pytest.raises(MemoryStoreIntegrityError, match=refusal):
        reference_index_revision(conn)


def test_a_rebuild_keeps_only_what_the_stored_rows_support(store):
    """A rebuild replaces each stored owner's rows, so only its first delete reaches an owner that is gone."""
    target = store.remember('Evidence.').record
    store.remember('A claim resting on the evidence.', citations=(CitationInput(target.id),))
    conn = store.database._connection()
    written = sorted(map(tuple, conn.execute(_REFERENCES))), sorted(map(tuple, conn.execute(_CITATIONS)))
    assert all(written)
    gone = mem_ref('no-longer-stored')
    with store._locked():
        conn.execute(
            'INSERT INTO durable_reference_index(owner_kind, owner_id, owner, target_id, target_incarnation_id) '
            'SELECT owner_kind, ?, owner, target_id, target_incarnation_id FROM durable_reference_index LIMIT 1',
            (gone,),
        )
        conn.execute(
            'INSERT INTO canonical_citations(owner_kind, owner_id, holder_id, subject_id, owner, edge_id, target_id) '
            'SELECT owner_kind, ?, ?, ?, owner, edge_id, target_id FROM canonical_citations LIMIT 1',
            (gone, gone, gone),
        )
        _set_revision(conn, '0')
        rebuild_reference_index(conn)
        conn.commit()
    assert (sorted(map(tuple, conn.execute(_REFERENCES))), sorted(map(tuple, conn.execute(_CITATIONS)))) == written
