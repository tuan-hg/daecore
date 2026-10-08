"""A released hold invalidates only classifier evidence it cannot prove."""
from __future__ import annotations

import hashlib

from daecore.memory.canonical.backend import SqlcipherBackend
from daecore.memory.canonical.record_holds import payload_sha256
from daecore.memory.records.contracts import memory_id
from daecore.memory.records.coordinates import Origin
from daecore.memory.records.schema import (
    MemoryRecord,
    TierMode,
)
from daecore.operations.contract import Initiator
from daecore.operations.registry import INTERNAL_OPERATION_TYPES
from daecore.operations.runtime import operation_scope
from tests._helpers.records import make_created_event


def test_releasing_a_currently_stamped_record_preserves_the_store_anchor(tmp_path):
    key = hashlib.sha256(b'current-record-hold-key').digest()
    content = 'This record already has the current classifier evidence.'
    record = MemoryRecord(
        id=memory_id(content),
        content=content,
        tier_mode=TierMode.PINNED_LONG,
        origin=Origin.AUTHORED,
        origin_subtype='pytest',
        content_types=['constraint'],
        facet_posteriors={'constraint': 0.91},
        classifier_version='classifier-current',
        tau_version='thresholds-current',
    )
    scope = operation_scope(
        INTERNAL_OPERATION_TYPES['canonical-store-mutation'],
        initiator=Initiator.INTERNAL,
    )
    with scope:
        backend = SqlcipherBackend(tmp_path, key)
        backend.commit_remember(record, make_created_event(record.id, at=record.created_at))
        conn = backend._connection()
        raw = conn.execute(
            'SELECT payload FROM records WHERE id = ?', (record.id,),
        ).fetchone()[0]
        conn.execute(
            'INSERT INTO record_holds ('
            'record_id, payload_sha256, hold_type, reason_code, '
            'validator_identity, runtime_identity, record_schema_version, '
            'created_at, last_checked_at'
            ") VALUES (?, ?, 'quarantined', 'prior_validator', "
            "'memory-record-v4', 'prior-runtime', 5, "
            "'2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')",
            (record.id, payload_sha256(raw)),
        )
        conn.commit()
        backend.set_meta('classifier_version', record.classifier_version)
        backend.close()

        reopened = SqlcipherBackend(tmp_path, key)
        try:
            assert reopened.get_record(record.id) is not None
            assert reopened.get_meta('classifier_version') == record.classifier_version
        finally:
            reopened.close()
