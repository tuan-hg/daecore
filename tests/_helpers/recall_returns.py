"""Record complete first-page or cursor deliveries through the real store writer."""
from tests._helpers.evidence_ids import stored


def deliver(store, ids, *, name, at, client=None, rank=1, confident=True):
    links = []
    for position, identity in enumerate(ids, rank):
        record = store.get(stored(store, identity))
        # As recall records them: imported memory travels as a source result.
        kind = 'owned_memory' if record.is_owned else 'source_projection'
        links.append({'memory_id': record.id, 'kind': kind, 'final_rank': position,
                      'revision_identity': record.correction_revision_identity, 'incarnation_id': record.incarnation_id,
                      'selection_confident': confident})
    result = store.record_return(response_id=f'resp_{name}', links=links,
                                 occurrence={'schema_version': 1, 'occurrence_id': f'occ_{name}',
                                             'created_at': at, 'requester': client})
    assert result['outcome'] == 'committed'
