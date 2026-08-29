"""Permanent receipt failures are not retried as transient store outages."""
from __future__ import annotations

from types import SimpleNamespace

from daecore.server import delivery
from tests._helpers.evidence_ids import mem_ref


def test_invalid_store_state_releases_the_receipt(tmp_path, monkeypatch) -> None:
    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(home))
    delivery.configure_receipt_key(b'r' * 32)
    delivery.reset_epoch_cache()
    delivery.reset_outstanding()
    try:
        body = 'delivered body'
        issued = delivery.issue_receipt(
            bundle={
                'query': 'q',
                'items': [{
                    'memory_id': mem_ref('x'),
                    'kind': 'owned_memory',
                    'revision_identity': 'r' * 64,
                    'score_kind': 'hybrid_fused',
                }],
            },
            body=body,
            episode='episode',
            epoch=1,
        )
        assert issued is not None
        store = SimpleNamespace(
            settle_delivery=lambda **_kwargs: (_ for _ in ()).throw(
                ValueError('invalid current-schema event')
            ),
        )

        result = delivery.acknowledge(
            issued['token'],
            response_digest_claim=delivery.response_digest(body),
            store=store,
            index_path=tmp_path / 'unused-index.db',
            epoch=1,
        )

        assert result['outcome'] == delivery.OUTCOME_INVALID
        assert delivery.outstanding_count() == 0
    finally:
        delivery.reset_outstanding()
        delivery.reset_epoch_cache()
        delivery.reset_receipt_key()
