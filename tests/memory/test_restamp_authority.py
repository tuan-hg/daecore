"""Classifier re-stamping is valid only inside the offline store fence."""

from __future__ import annotations

import pytest

from daecore.memory.facet_restamp import FacetRestamp
from daecore.memory.store import MemoryStore
from daecore.operations.errors import OperationAuthorityError
from daecore.time_utils import utc_now
from tests._helpers.memory_store import store_config


def test_restamp_refuses_a_direct_live_mutation(tmp_path) -> None:
    store = MemoryStore(store_config(tmp_path))
    try:
        record = store.remember('The classifier input must stay stable.').record
        change = FacetRestamp(
            record_id=record.id, classified_content_sha256='0' * 64,
            content_types=('constraint',),
            posteriors={'constraint': 0.9},
            classifier_version='classifier-test',
            tau_version='threshold-test',
        )

        with pytest.raises(OperationAuthorityError, match='canonical_store:replace'):
            store.apply_facet_restamps([change], now=utc_now())
    finally:
        store.close()
